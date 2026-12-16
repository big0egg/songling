# Songling 运行说明 · PiPER × LeRobot × FlowDP3

先按 [README.md](README.md) 完成环境配置。[实施手册](PIPER_FLOWDP3_PLAN.md)记录已完成的实验、标定方案和后续日程。

**V0.3 的[录制、回放和导出](#v03)已通过离线验证。** 第 1～5 节保留 V0.1 模拟流程，第 7 节用于单设备检查。首次现场联调、指尖 TCP、独立三维检查与保持规则仍待验收。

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

根目录的[模拟测试](tests/test_piper.py)覆盖固定 S4、双标签、RGB-D、轨迹边界和 A/B/C/D 编码器。[监听测试](tests/test_piper_monitor.py)、[同步测试](tests/test_piper_sync.py)和[录制测试](tests/test_piper_recording.py)使用合成数据与模拟接口。未安装可选 CAN 依赖时会跳过相关回放测试。

| 现象 | 检查位置 |
|---|---|
| 找不到 `configs/task/pick_place.yaml` | 确认当前目录是仓库根目录，或传入任务配置的绝对路径 |
| 提示 `will not overwrite` | 换一个新的输出目录，保留原数据 |
| 提示 `need 512 candidates` | 检查[模拟相机](configs/camera/d435i.yaml)的深度比例、外参和[工作区](configs/pointcloud/ee_distance.yaml) |
| 调用训练或动作接口出现 `NotImplementedError` | V0.1 的验证终点是观测编码。完整训练与推理的开发进度见[策略计划](PIPER_FLOWDP3_PLAN.md#policy) |

<a id="passive"></a>

## 7. V0.2 只读验证

在仓库根目录激活 `lerobot-cuda`，按 [README](README.md) 安装 V0.2 依赖。以下两项可以独立运行。检查结果只用于诊断，程序正常退出表示完成统计。验收还需检查报告中的缺帧、开度、目标和时间戳。

### 7.1 离线回放 PiPER 日志

本机 12 月 16 日的原始日志在被 Git 忽略的 `data/` 下，其他机器可换成自己的单接口 `candump -L` 日志。以下命令不打开 CAN，也不需要管理员权限。

```bash
python -m lerobot.scripts.piper_monitor --log data/verification/2026-12-16/silent.log.gz
```

- `feedback_groups` 为完整的状态、末端、关节、夹爪及六路高速反馈组数。以 `0x2A1` 为起点，本机 200 Hz 记录采用组内跨度小于 3 ms 的保守筛选。缺帧、重复或超时的组丢弃。多通道、时间倒退、扩展帧或标为发送的帧会中止分析。
- `s4_numeric_passes` 只检查数值约束。P01、P02 开度均按闭区间 [−1.00, 0] mm 归零，正值不变，更小的负值拒绝。保留有符号原值，力矩也保留符号。`target_width_corrections` 和 `feedback_width_corrections` 分别统计修正数。
- `target_id_counts` 列出标准目标和两组候选偏移 ID 的计数。`standard_target_candidates` 统计以 `0x155` 开始、3 ms 内齐全的有效关节与夹爪候选组，要求夹爪为行程目标且状态字为 1、无置零标志。旧报告里的负开度拒绝数沿用 V0.2 原始统计。
- [现场入口](lerobot-main/src/lerobot/scripts/piper_monitor.py) 的 `--interface` 与 `--log` 互斥。只在另行确认的现场监听窗口中使用。要求接口已开启、硬件静默、1 Mbit/s。入口只检查接口和调用 `candump`，不会启停接口、切换模式或自动重连。谁启用接口，谁负责关闭并检查 TX。当前接口保持关闭即可离线回放。

### 7.2 单独检查 D435i

```bash
python scripts/check_d435i.py --seconds 60
```

只打开唯一一台 D435i。预热后按 640 × 480、30 Hz 同组读取 RGB 和 Z16，逐帧在深度相机坐标系反投影并核对有效点数。报告包含内参、深度比例、帧号断点、时间戳、无效深度比例和首帧抽样复核结果。时间差仅比较同一时钟域的 RGB 和深度。此步骤不使用模拟外参，不保存图像或点云。

两条命令都可以添加 `--report 文件路径`，将统计写入已有目录的新 JSON 文件。本机结果见[手册的 V0.2 验收记录](PIPER_FLOWDP3_PLAN.md#v02)。

<a id="v03"></a>

## 8. V0.3 示教录制与离线导出

### 8.1 先做离线检查

在仓库根目录运行。以下命令无需设备或管理员权限。本机已生成 `data/runs/v03/diagnostic.json`，在其他机器上需要自己的标定批次。仅创建新文件，已有输出请改名。

```bash
conda activate lerobot-cuda
export HF_HUB_OFFLINE=1
python -m pytest -q tests calibration/tests
python -m lerobot.scripts.piper_replay --log data/verification/2026-12-16/listen30-p0i8oNMJ/silent.log.gz
mkdir -p data/runs/v03
export SESSION=data/calibration/session_01
export DIAG=data/runs/v03/diagnostic.json
test -f "$DIAG" || python -m calibration.workspace "$SESSION" --out "$DIAG"
python -m lerobot.scripts.piper_replay --session "$SESSION" --workspace "$DIAG"
```

第一条回放只用 CAN，以首帧为起点统计完整的 100 ms 区间。30 秒样本应有 286 个含有效目标的区间和 13 个空档。第二条回放逐组读取静态深度和同期日志。未提供工具参数时使用控制器末端 E 做诊断，结果标注 `diagnostic_E_only`，无法作为正式指尖坐标导出。

### 8.2 准备正式标定

1. 按[标定说明](calibration/README.md)复核留出结果和装夹提示。工具原点 G 为 P02 两指尖端中点。`T_E_M` 描述标定板位置，工具偏移需单独测量。
2. 在 `data/runs/v03/tool.json` 填入键 `T_E_G`，值为实测的 4×4 刚体变换矩阵，平移单位 m。也可使用键 `pivot_T_B_E`，值为至少 5 个 4×4 实测位姿，要求指尖中点对准同一固定点、朝向充分变化。枢轴求解沿用 E 的轴向，输出偏移和各姿态残差。手眼标定的 35 组自由位姿不满足固定点条件。
3. `points.json` 包含 `depth_xyz_m` 与 `base_xyz_m` 两组对应的 N×3 米制坐标，至少 9 个不同点、覆盖多个高度，基座坐标须独立实测。要求 RMS ≤5 mm、最大值 ≤10 mm。
4. 复核[工作区范围](configs/pointcloud/workspace_real.yaml)、P01 到 P02 关节顺序、方向与开度同尺度映射。初始范围仅供试验。完成实测并认可上述条件后才使用 `--reviewed`。相机、基座或工具变化后重新验证。

```bash
export WS=data/runs/v03/workspace.json
python -m calibration.workspace "$SESSION" --tool data/runs/v03/tool.json \
  --points data/runs/v03/points.json --reviewed --out "$WS"
```

### 8.3 现场采集

**以下命令会打开相机和只读监听，须另行取得当次现场授权。** 使用已开启的硬件 LISTEN-ONLY、1 Mbit/s 接口。程序检查设备序列号、相机参数和接口状态，监测 TX 与 RX 错误计数，不改变接口状态、不调用机械臂控制接口。现场由一人负责设备启停。

```bash
# 诊断试采。600 个采样时刻约 60 秒，另一次用 6000 检查 10 分钟
python -m lerobot.scripts.piper_record --live --diagnostic --workspace "$DIAG" \
  --root data/recordings/diagnostic --layout bench --slots 600

# 正式示教。完成标定及试采后单独运行
python -m lerobot.scripts.piper_record --live --workspace "$WS" --layout A01
```

只显示 RGB 和原生深度。空格开始或停止，P 暂停预览，采集仍继续。停止后按 S 标记成功，F 记录失败原因或人工干预，R 保留本次并重录，Q 退出，尚未确认的片段标为中断。保留终端打印的轨迹目录。首次试采看 `quality.json` 的采样数、缺帧原因、同步误差、处理耗时、队列、字节数和估算剩余时长。

| 每条轨迹目录中的文件 | 用途 |
|---|---|
| `rgb/`、`depth/` | 无损 PNG，保留原生 Z16 |
| `point_cloud/`、`vector_distance/` | 录制时每个有效观测生成的 XYZ 和相对位移、模长，共用 512 个点 |
| `can.log.gz`、`can_arrival_ns.i64` | 原始高频 CAN 日志及逐行对应的主机单调接收时刻，后者为小端 int64 |
| `frames.parquet` | 原始序号、时钟、插值反馈、开度原值及修正、目标或缺失原因、基线标签 |
| `calibration.json`、`recording.json` | 标定快照、配置与时钟映射 |
| `journal.jsonl`、`quality.json`、`metadata.json` | 采样日志、质量统计和完成标记。异常时检查 `aborted.json`，未完成的轨迹无法导出 |

### 8.4 检查轨迹并导出 LeRobot v3

将 `EP` 换成实际目录。检查程序从 CAN 重算状态与标签，并用 Z16 重建逐帧 XYZ。可用 `--frame` 选有效原始序号，查看 XY、XZ、YZ 投影，橙色为参考点。诊断轨迹可回读和出图，正式导出只接受同一标定版本的成功轨迹。

```bash
export EP=data/recordings/pick_place/episode_替换为实际编号
python -m lerobot.scripts.piper_replay --episodes "$EP" --frame 0 --plot data/runs/v03/frame0.png
python -m lerobot.scripts.piper_replay --episodes "$EP" --export data/pick_place_v1_observed
```

`--episodes` 可接多个目录。缺失段会切断 LeRobot episode。按 `meta/piper.json` 中的原始轨迹与布局划分训练及验证集，同一条示教切出的片段须保持同组。原始索引和时间随帧写入，`meta/alignment_*.parquet` 保存每次导出的判定，包括未解决的时刻。

**静止时的处理**　依照 [leader.md](leader.md)，采集时不等待主臂。以深度帧时间为锚，在当前区间选第一组有效目标，动作延迟上限暂为 100 ms，可在[任务配置](configs/task/pick_place_real.yaml)调整。观测同步单独检查，初始容差为 10 ms。无目标时仍保留观测，原始动作填 NaN，基线导出只用 `observed`。

保持规则须先独立验证。将证据编号 `evidence`、最大年龄 `max_age_ms`、关节波动上限 `max_joint_range_deg`、速度上限 `max_speed_rad_s` 和开度波动上限 `max_width_range_mm` 写入同一 JSON。程序检查字段和阈值，证据的适用性由实验人员复核。验证后才运行下面的可选命令。

```bash
python -m lerobot.scripts.piper_replay --episodes "$EP" \
  --hold-rule data/runs/v03/hold_rule.json --export data/pick_place_v2_repaired
```

符合条件时取同一连续片段内最近的高频目标，标为 `held` 并保存真实源时间和年龄。原始 `action_valid=false` 保持不变。启动无历史、无效目标、超时或反馈中断均不得补齐。未解决的动作不会进入训练窗口。两种导出均不修改原始文件。

[模拟机器人](lerobot-main/src/lerobot/robots/piper/) · [数据录制](lerobot-main/src/lerobot/datasets/piper/) · [点云计算](lerobot-main/src/lerobot/processor/piper_geometry/) · [FlowDP3](lerobot-main/src/lerobot/policies/flowdp3/) · [标定板打印](PIPER_FLOWDP3_PLAN.md#board) · [第三方来源](THIRD_PARTY_NOTICES.md)
