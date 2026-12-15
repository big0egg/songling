# Songling 运行说明 · PiPER × LeRobot × FlowDP3

先按 [README.md](README.md) 完成环境配置。[实施手册](PIPER_FLOWDP3_PLAN.md)记录已完成的实验、标定方案和后续日程。

**V0.1 只支持离线模拟。** 先生成 RGB-D、从臂状态和主臂目标，计算逐帧点云，写入并回读 LeRobot Dataset v3，再分别验证关节和末端动作视图。整个过程不打开 CAN、不连接相机、不发送运动指令。后续真机任务是单臂抓取方块并放入盒中。

## 1. 运行一次完整检查

在笔记本上打开终端，进入仓库根目录。若仓库放在其他位置，替换第一行路径。

```bash
cd ~/songling
conda activate lerobot-cuda
export HF_HUB_OFFLINE=1
python -m lerobot.scripts.piper_smoke_test
```

默认在临时目录生成 16 帧，退出时自动清理。程序先逐帧核对 RGB、原始深度、状态、动作和时间戳，再用回读的深度重建点云。最后应看到三行结果。

```text
PASS  16 synthetic frames | RGB + Z16 | S4 [23] | XYZ [512,3] + vectors [512,4]
PASS  action_joint [7] | D | action (2, 16, 7) | features (2, 256)
PASS  action_ee [10] | D | action (2, 16, 10) | features (2, 256)
```

动作形状依次表示批量大小、时间步数和动作维度。每条样本有两帧观测，每帧包含 64 维点云特征和 64 维状态特征，合并后为 256 维。默认使用 CPU，GPU 的独立检查见[环境验收](README.md#check)。

## 2. 保存一段模拟数据

需要检查文件时，在同一终端运行下面的命令。用 `--output` 指定一个尚不存在的目录。重复实验可把目录名改成 `mock_v01_02`，程序会拒绝覆盖已有数据。

```bash
export DATA_ROOT="$PWD/data/mock_v01"
python -m lerobot.scripts.piper_smoke_test --config configs/task/pick_place.yaml --frames 16 --output "$DATA_ROOT"
```

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--config` | [pick_place.yaml](configs/task/pick_place.yaml) | 按任务文件所在目录解析机器人、相机、点云和策略配置 |
| `--frames` | 16 | 单条轨迹的帧数，最少 2 帧。至少 16 帧时额外验证完整的动作窗口 |
| `--output` | 临时目录 | 指定后保留数据。建议放在已被 Git 忽略的 `data/` 下 |

默认任务按 10 Hz 生成模拟时间戳，不能据此估计真机吞吐率。输出目录的 `data/` 存放 Parquet 数据，`meta/info.json` 记录字段与形状，`meta/stats.json` 记录统计量，`meta/piper.json` 记录模拟相机参数、坐标与目标来源。

## 3. 回读刚保存的数据

下面的命令只读取第 0 帧和两种训练视图，不重新录制。重新打开终端后请先恢复第 1 节的环境和第 2 节的 `DATA_ROOT`。

```bash
python - <<'PY'
import os
from pathlib import Path
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.piper import PiperTrainingView
from lerobot.datasets.piper.recorder import MockTask, REPO_ID

root = Path(os.environ["DATA_ROOT"])
if not (root / "meta/info.json").is_file():
    raise FileNotFoundError(root)
data = LeRobotDataset(REPO_ID, root=root, video_backend="pyav", depth_output_unit="mm")
frame = data[0]
print("frames", len(data))
for key in ("observation.state", "action_joint", "action_ee",
            "observation.point_cloud", "observation.pointcloud_distance"):
    print(key, tuple(frame[key].shape))
for cfg in MockTask.load(Path("configs/task/pick_place.yaml")).policies:
    sample = PiperTrainingView(root, cfg)[1]
    print(cfg.action_key, tuple(sample["action"].shape), "padding", sample["action_is_pad"].sum().item())
PY
```

对 16 帧样本，索引 1 的两个窗口应分别是 `(16, 7)`、`(16, 10)`，填充数量均为 0。索引 0 缺前一帧，出现填充属于预期行为。

## 4. 每帧保存的内容

| 字段 | 写入形状 | 定义 |
|---|---|---|
| `observation.state` | `[23]` | 固定 S4，来自模拟从臂反馈 |
| `action_joint` | `[7]` | 六个关节目标角及目标夹爪开度 |
| `action_ee` | `[10]` | 同一目标的 TCP 坐标、Rot6D 及相同的目标开度 |
| `observation.point_cloud` | `[512,3]` | 从臂基座坐标系中的 XYZ，单位 m |
| `observation.pointcloud_distance` | `[512,4]` | 逐点计算 XYZ 减去本帧反馈 TCP 位置，再拼接位移模长，单位 m |
| `observation.images.front` | `[480,640,3]` | RGB，uint8 |
| `observation.images.front_depth_z16` | `[480,640,1]` | 无损深度，uint16，模拟环境每个计数代表 1 mm |
| `aux.time_*_ns` | 各 `[1]` | RGB、深度、从臂反馈、指令的时间戳，int64 |

S4 按零基下标排列，采用 Python 左闭右开切片。关节位置 `[0:6]` 用 rad，关节速度 `[6:12]` 用 rad/s，TCP 位置 `[12:15]` 用 m，旋转 `[15:21]` 依次存放旋转矩阵的前两列。夹爪开度 `[21]` 用 m，夹爪反馈力矩 `[22]` 约定为 N·m。真实 SDK 的反馈可用性、单位和标定仍待核对。

每帧从深度反投影到基座系，裁剪工作区，体素降采样，再执行确定性最远点采样。有效候选点不足 512 个、旋转无效或时间差超过 10 ms 均拒绝写入。相机外参、点云半径及运动学映射都是模拟参数，不能用于真机。

## 5. 两种动作和四种点云配置

原始数据同时保存两种动作。[PiperTrainingView](lerobot-main/src/lerobot/datasets/piper/action_selector.py) 读取时才把所选标签、时间窗口、填充掩码和统计量映射到 LeRobot 的 `action`。模型观测只包含两帧 S4 和所选几何。点云保持米制，状态和动作使用均值与标准差归一化。观测索引为 `[-1,0]`，动作索引为 `[-1,…,14]`。轨迹边缘在同一 episode 内补帧。

| 配置 | 输入 | 编码器 |
|---|---|---|
| A | XYZ | PointNet++ |
| B | 位移与距离 | PointNet++ |
| C | XYZ | 末端关系 PointNet++ |
| D（默认） | 位移与距离 | 末端关系 PointNet++ |

[共用配置](configs/policy/flowdp3.yaml) 配合 [J7](configs/policy/flowdp3_j7.yaml) 和 [E10](configs/policy/flowdp3_e10.yaml)。模型由 LeRobot 的 `make_policy` 和视图元数据创建，使用 `encode_observation` 检查输入。编码器使用随机初始权重。完整流匹配网络、损失、求解器和实机推理尚未实现，相关接口会显式拒绝运行。

## 6. 回归测试与问题定位

```bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q tests
```

V0.1 的 [11 项项目测试](tests/test_piper.py)覆盖固定 S4、双标签、无效输入、RGB-D、三条轨迹边界、配置恢复和 A/B/C/D 四组编码器。这里的 `tests` 指仓库根目录的测试。

| 现象 | 检查位置 |
|---|---|
| 找不到 `configs/task/pick_place.yaml` | 确认当前目录是仓库根目录，或传入任务配置的绝对路径 |
| 提示 `will not overwrite` | 换一个新的输出目录，保留原数据 |
| 提示 `need 512 candidates` | 检查[模拟相机](configs/camera/d435i.yaml)的深度比例、外参和[工作区](configs/pointcloud/ee_distance.yaml) |
| 调用训练或动作接口出现 `NotImplementedError` | V0.1 的验证终点是观测编码。完整训练与推理的开发进度见[策略计划](PIPER_FLOWDP3_PLAN.md#policy) |

[模拟机器人](lerobot-main/src/lerobot/robots/piper/) · [数据录制](lerobot-main/src/lerobot/datasets/piper/) · [点云计算](lerobot-main/src/lerobot/processor/piper_geometry/) · [FlowDP3](lerobot-main/src/lerobot/policies/flowdp3/) · [标定板打印](PIPER_FLOWDP3_PLAN.md#board) · [第三方来源](THIRD_PARTY_NOTICES.md)
