# Songling · PiPER × LeRobot × FlowDP3

用一台松灵 PiPER 示教，另一台 PiPER 执行。固定斜上方的 RealSense D435i 提供深度和 RGB。首个目标是训练单臂策略，把桌上的方块抓进盒子。

**V0.1 只支持离线验证。** 从模拟 RGB-D 和从臂反馈生成逐帧点云，写入 LeRobot Dataset v3，再用同一份数据检查两种动作视图和 FlowDP3 编码器。无需连接机械臂或相机。

> 请使用下面的离线入口。根目录的 `demo_real_robot.py` 是旧实验脚本，默认 `INIT_JOINTS=True`，可能触发真机动作。它和旧数据检查脚本都不参与 V0.1 流程。

## 运行

新环境按[环境说明](environments/README.md)安装。使用本地已有的 CPU 环境时，在仓库根目录执行

```bash
source .venv/bin/activate
HF_HUB_OFFLINE=1 python -m lerobot.scripts.piper_smoke_test
```

默认创建 16 帧临时数据，结束后自动清理。看到三行 `PASS` 表示原始数据回读、J7 视图和 E10 视图均通过。输出中的 `(2, 256)` 是两条样本的编码特征。要保留数据、运行测试或检查 CPU 后端，可分别执行

```bash
HF_HUB_OFFLINE=1 python -m lerobot.scripts.piper_smoke_test --output data/mock_v01
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m pytest -q tests
python scripts/check_backend.py --backend cpu
```

`--output` 必须是新目录。查看 `meta/info.json` 获取各列的名称和形状，查看 `meta/piper.json` 获取模拟相机参数、坐标约定和数据来源。默认[任务配置](configs/task/pick_place.yaml)使用 10 Hz 合成时间戳，尚未测量真机吞吐率。

## 每帧数据

| 字段 | 写入形状 | 定义 |
|---|---|---|
| `observation.state` | `[23]` | 固定 S4，全部为从臂反馈 |
| `action_joint` | `[7]` | 六个关节目标角及目标夹爪开度 |
| `action_ee` | `[10]` | 同一目标的 TCP 坐标、Rot6D 及相同的目标开度 |
| `observation.point_cloud` | `[512,3]` | 从臂基座坐标系中的 XYZ，单位 m |
| `observation.pointcloud_distance` | `[512,4]` | 逐点计算 XYZ 减去本帧实测 TCP 位置，再拼接位移模长，单位 m |
| `observation.images.front` | `[480,640,3]` | RGB，uint8 |
| `observation.images.front_depth_z16` | `[480,640,1]` | 无损深度，uint16，模拟环境每个计数代表 1 mm |
| `aux.time_*_ns` | 各 `[1]` | RGB、深度、从臂反馈、指令的时间戳，int64 |

S4 按零基下标排列，采用 Python 左闭右开切片。关节位置 `[0:6]` 用 rad，关节速度 `[6:12]` 用 rad/s，TCP 位置 `[12:15]` 用 m，旋转 `[15:21]` 依次存放旋转矩阵的前两列。夹爪开度 `[21]` 用 m，夹爪反馈力矩 `[22]` 约定为 N·m。真实 SDK 的反馈可用性、单位和标定仍待核对。

每帧从深度反投影到基座系，裁剪工作区，体素降采样，再执行确定性最远点采样。有效候选点不足 512 个、旋转无效或时间差超过 10 ms 均拒绝写入。相机外参、点云半径及运动学映射都是模拟参数，不能用于真机。

## 策略与视图

原始数据同时保存两种动作。[PiperTrainingView](lerobot-main/src/lerobot/datasets/piper/action_selector.py) 读取时才把所选标签、时间窗口、填充掩码和统计量映射到 LeRobot 的 `action`。输入只包含两帧 S4 和所选几何。点云保持米制，状态和动作使用均值与标准差归一化。观测索引为 `[-1,0]`，动作索引为 `[-1,…,14]`。轨迹边缘在同一 episode 内补帧。

| 配置 | 输入 | 编码器 |
|---|---|---|
| A | XYZ | PointNet++ |
| B | 位移与距离 | PointNet++ |
| C | XYZ | 末端关系 PointNet++ |
| D（默认） | 位移与距离 | 末端关系 PointNet++ |

[共用配置](configs/policy/flowdp3.yaml) 配合 [J7](configs/policy/flowdp3_j7.yaml) 和 [E10](configs/policy/flowdp3_e10.yaml)。模型由 LeRobot 的 `make_policy` 和视图元数据创建，使用 `encode_observation` 检查输入。编码器使用随机初始权重。完整流匹配网络、损失、求解器和实机推理尚未实现，相关接口会显式拒绝运行。

## 项目入口

- [机器人与只读采样接口](lerobot-main/src/lerobot/robots/piper/) · [模拟 RGB-D](lerobot-main/src/lerobot/cameras/realsense/rgbd_snapshot.py) · [点云计算](lerobot-main/src/lerobot/processor/piper_geometry/)
- [数据字段](lerobot-main/src/lerobot/common/piper.py) · [录制及读取](lerobot-main/src/lerobot/datasets/piper/) · [FlowDP3](lerobot-main/src/lerobot/policies/flowdp3/) · [测试](tests/test_piper.py)
- [实施手册与日程](PIPER_FLOWDP3_PLAN.md) · [ChArUco 打印说明](PIPER_FLOWDP3_PLAN.md#board) · [拓竹 A1 双料模型](calibration/charuco_a1/A1_AMS_flush.3mf)
- [两机环境](environments/README.md) · [第三方来源和许可](THIRD_PARTY_NOTICES.md)

下一阶段先核对 PiPER V3 被动监听能否同步得到完整的 23 维反馈和主臂目标，再验证 D435i、标定及实测时延。V0.1 不打开 CAN、不连接相机，`send_action` 始终拒绝执行。
