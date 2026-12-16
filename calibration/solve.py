"""Offline eye-to-hand calibration. T_A_B maps B into A. All translations are metres."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

BOARD_FILE = Path(__file__).resolve().parent / "charuco_a1/charuco_7x5.json"
SCHEMA = "piper-eye-to-hand-v1"


def save_json(path: Path, value: dict) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


def make_board(spec: dict) -> cv2.aruco.CharucoBoard:
    if spec["units"] != "m":
        raise ValueError("标定板尺寸必须以米记录")
    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, spec["dictionary"])
    )
    board = cv2.aruco.CharucoBoard(
        (spec["squaresX"], spec["squaresY"]),
        spec["squareLength"],
        spec["markerLength"],
        dictionary,
    )
    board.setLegacyPattern(spec["legacyPattern"])
    if board.getIds().ravel().tolist() != spec["ids"]:
        raise ValueError("标定板 ID 与模型不符")
    return board


def camera_model(color: dict) -> tuple[np.ndarray, np.ndarray]:
    k = np.array(
        [[color["fx"], 0, color["cx"]], [0, color["fy"], color["cy"]], [0, 0, 1.0]]
    )
    d = np.asarray(color["coeffs"], dtype=float)
    if (
        not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or d.shape != (5,)
        or not np.isfinite(d).all()
    ):
        raise ValueError("无效彩色内参")
    # The tested D435i advertises inverse Brown-Conrady with five zero coefficients.
    if np.any(d) and color["model"] != "distortion.brown_conrady":
        raise ValueError("当前非零畸变模型不能直接传给 OpenCV，请先验证去畸变方法")
    return k, d


def rigid(value) -> np.ndarray:
    m = np.asarray(value, dtype=float)
    if (
        m.shape != (4, 4)
        or not np.isfinite(m).all()
        or not np.allclose(m[3], [0, 0, 0, 1])
        or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(m[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("无效刚体变换，请检查位姿和旋转轴覆盖")
    return m


def transform(rotation, xyz) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = np.asarray(xyz).reshape(3)
    return rigid(m)


def distance(a, b) -> tuple[float, float]:
    """Euclidean displacement in mm and geodesic angle in degrees."""
    cosine = (np.sum(a[:3, :3] * b[:3, :3]) - 1) / 2
    return float(1000 * np.linalg.norm(a[:3, 3] - b[:3, 3])), float(
        np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    )


def board_pose(board, color: dict, ids, pixels) -> tuple[np.ndarray, float]:
    ids = np.asarray(ids)
    uv = np.asarray(pixels, dtype=float)
    model = board.getChessboardCorners().astype(float)
    if (
        ids.ndim != 1
        or ids.size < 12
        or ids.dtype.kind not in "iu"
        or np.unique(ids).size != ids.size
        or ids.min() < 0
        or ids.max() >= len(model)
    ):
        raise ValueError("需要至少 12 个有效、不重复的 ChArUco 内角点")
    if (
        uv.shape != (len(ids), 2)
        or not np.isfinite(uv).all()
        or (uv < 0).any()
        or (uv >= [color["width"], color["height"]]).any()
    ):
        raise ValueError("角点像素越界")
    obj = model[ids]
    if np.any(np.ptp(obj[:, :2], axis=0) < np.ptp(model[:, :2], axis=0) * 0.49):
        raise ValueError("角点过于集中，请让标定板更多区域进入画面")
    k, d = camera_model(color)
    ok, rv, tv = cv2.solvePnP(obj, uv, k, d, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("PnP 求解失败")
    cm = transform(cv2.Rodrigues(rv)[0], tv)
    if cm[2, 2] <= 0 or np.min(model @ cm[2, :3] + cm[2, 3]) <= 0:
        raise ValueError("板朝向或深度错误")
    projected = cv2.projectPoints(obj, rv, tv, k, d)[0].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((projected - uv) ** 2, axis=1))))
    if not rms < 1.0:
        raise ValueError(f"重投影 RMS {rms:.3f} px，要求小于 1 px")
    return cm, rms


def load_session(root: Path) -> tuple[dict, list[dict]]:
    meta = json.loads((root / "session.json").read_text())
    end = json.loads((root / "closed.json").read_text())
    if (
        meta["schema"] != SCHEMA
        or meta["arm"] != "P02"
        or end["session"] != meta["session"]
        or end["tx_delta"] != 0
        or end["tx_before"] != end["tx_after"]
        or not end["complete"]
    ):
        raise ValueError("采集版本、P02 标识或只读监听结束记录不合格")
    records = []
    for path in sorted(root.glob("[0-9]*/sample.json")):
        row = json.loads(path.read_text())
        if (
            row["session"] != meta["session"]
            or row["id"] != path.parent.name
            or row["split"] not in ("fit", "holdout")
            or row["tx_delta"] != 0
        ):
            raise ValueError(f"样本元数据不匹配 {path}")
        for filename in ("rgb.png", "depth.png", "silent.log.gz"):
            if not (path.parent / filename).stat().st_size:
                raise ValueError(f"原始记录为空 {path.parent / filename}")
        records.append(row)
    if len(records) != end["accepted"]:
        raise ValueError("完整样本数与关闭记录不符")
    return meta, records


def fit_id(meta: dict, records: list[dict]) -> str:
    inputs = [meta, [r for r in records if r["split"] == "fit"]]
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def observations(meta: dict, records: list[dict], split: str) -> list[tuple]:
    board = make_board(meta["board"])
    result = []
    for r in records:
        if r["split"] == split:
            cm, rms = board_pose(board, meta["color"], r["ids"], r["pixels"])
            result.append((r["id"], rigid(r["T_B_E"]), cm, rms))
    return result


def residuals(samples, bc, em) -> list[dict]:
    result = []
    for name, be, cm, rms in samples:
        # The board must stay rigidly attached to E throughout the whole run.
        observed_em = np.linalg.inv(be) @ bc @ cm
        mm, deg = distance(em, observed_em)
        result.append(
            {
                "id": name,
                "pnp_rms_px": rms,
                "mount_error_mm": mm,
                "mount_error_deg": deg,
            }
        )
    return result


def summary(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("没有可统计的位姿")
    result = {}
    for key in ("pnp_rms_px", "mount_error_mm", "mount_error_deg"):
        values = np.array([r[key] for r in rows])
        result[key] = {
            "rms": float(np.sqrt(np.mean(values**2))),
            "maximum": float(values.max()),
            "worst_id": rows[int(values.argmax())]["id"],
        }
    return result


def is_duplicate(be, previous) -> bool:
    return any(
        mm < 5 and deg < 1 for mm, deg in (distance(be, old) for old in previous)
    )


def solve(meta: dict, records: list[dict], pilot: bool = False) -> dict:
    samples = observations(meta, records, "fit")
    minimum = 5 if pilot else 20
    if len(samples) < minimum:
        raise ValueError(f"需要至少 {minimum} 组拟合位姿，当前 {len(samples)} 组")
    be = np.stack([s[1] for s in samples])
    for i, pose in enumerate(be):
        if is_duplicate(pose, be[:i]):
            raise ValueError(f"拟合位姿重复 {samples[i][0]}")
    relative = be[0, :3, :3].T @ be[:, :3, :3]
    vectors = np.stack([cv2.Rodrigues(r)[0].ravel() for r in relative])
    spread_deg = np.degrees(np.linalg.svd(vectors, compute_uv=False))
    if spread_deg[1] < 8:
        raise ValueError("旋转变化不足，需要至少两个不平行旋转轴，不能仅平移或绕单轴")
    # T_B_E @ T_E_M = T_B_C @ T_C_M. Eye-to-hand uses inverse robot poses only.
    eb = np.linalg.inv(be)
    cm = np.stack([s[2] for s in samples])
    r, t = cv2.calibrateHandEye(
        eb[:, :3, :3],
        eb[:, :3, 3],
        cm[:, :3, :3],
        cm[:, :3, 3],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    bc = transform(r, t)
    mounts = eb @ bc @ cm
    u, _, vh = np.linalg.svd(mounts[:, :3, :3].mean(axis=0))
    em = transform(
        u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh, mounts[:, :3, 3].mean(axis=0)
    )
    errors = residuals(samples, bc, em)
    return {
        "status": "pilot_only" if pilot else "candidate",
        "session": meta["session"],
        "fit_sha256": fit_id(meta, records),
        "units": "m",
        "method": "PARK",
        "rotation_singular_values_deg": spread_deg.tolist(),
        "T_B_C": bc.tolist(),
        "T_B_D": (bc @ rigid(meta["T_C_D"])).tolist(),
        "T_E_M": em.tolist(),
        "fit": errors,
        "fit_summary": summary(errors),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="离线求解 P02 相机外参，结果仅为候选，不估算 TCP。"
    )
    parser.add_argument("session", type=Path, help="正常结束的采集目录")
    parser.add_argument(
        "--pilot", action="store_true", help="至少 5 组拟合，仅供检查装夹与流程"
    )
    args = parser.parse_args()
    try:
        meta, records = load_session(args.session)
        result = solve(meta, records, args.pilot)
        path = args.session / ("pilot.json" if args.pilot else "candidate.json")
        save_json(path, result)
        print(path, result["status"], len(result["fit"]), "组拟合")
        print(json.dumps(result["fit_summary"], indent=2))
        print("请用 verify.py 核对留出位姿。T_E_M 是标定板安装变换，不能用作抓取中心。")
    except (ValueError, KeyError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"求解失败：{exc}\n")


if __name__ == "__main__":
    main()
