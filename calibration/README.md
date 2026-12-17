# PiPER P02 × D435i 手眼标定

**一个姿态采一组，多组一起求解。** 固定相机，由 P02 从臂夹持 ChArUco 板。每次换好姿态，等末端和板都停稳，轻按一次空格。看到“已保存”且计数增加后，才换下一个姿态。程序只按键采集，不会自动保存或移动机械臂。

## 单人操作速查

| 采集窗口按键 | 何时按 | 会发生什么 |
|---|---|---|
| 空格 | 一个新姿态停稳后 | 保存一组拟合样本 `fit`，包括 RGB、原生深度和对应的 P02 反馈 |
| P | 前 5 组拟合样本保存成功后，或想随时检查进度时 | 用当前拟合组试算，显示板相对末端的最大偏差。不会采新样本、写入外参或结束采集 |
| V | 另选一个未参与拟合的姿态并停稳后 | 保存一组独立验证样本 `holdout`，不参与求解 |
| Q 或 Esc | 拟合和验证样本都采完之后 | 正常结束，检查 CAN 发送计数并写入结束记录 |

**建议第一批采 25 组拟合、5 组独立验证。** 前 5 组已经算在 25 组里。按 P 后继续用同一个窗口，不必退出重来。

## 1. 准备

- 先确认相机、P02 基座的位置固定。夹持过程中板与末端的相对位置应保持不变。发现滑移、弯曲、松爪重夹或相机移动时，停止该批并使用新目录重采。
- 本项目用 [7×5 标定板](charuco_a1/charuco_7x5.json)，字典 `DICT_4X4_50`，格长 30 mm，标记边长 21 mm，共 24 个内部角点。操作者已确认实物尺寸可按标称值使用。当前姿态识别 24/24 个角点只说明这一帧的板面清晰。
- 一个人工作时，把键盘放在操作位置伸手可及、机械臂活动范围以外的地方。先确认能保持姿态并操作按键。若离开操作位置或腾手会导致夹爪松开、板或机械臂移动，先停下调整现场安排。
- 以下命令用采集机现有环境，从本目录运行。预览和采集各自独占相机。仅在获准的现场窗口启动相应设备。

~~~bash
conda activate lerobot-cuda
cd /home/mecx/songling/calibration
~~~

可选预览，只需 D435i。左侧 RGB，右侧深度对齐至 RGB 后叠加。按 C 切换角点、D 切换深度视图，按 Q 关闭后再启动采集。

~~~bash
python preview.py --charuco
~~~

## 2. 采集

### 2.1 先开启并检查 CAN

**运行 `capture.py` 前必须先开启电脑侧的 `can0`。** 脚本只检查接口并接收 P02 从臂的位姿反馈，不会自动启停接口、切换模式或发送指令。P01 的目标值不用于求解。仅预览相机或离线运行 `solve.py`、`verify.py` 时无需开启 CAN。

先查看当前状态。如果其他终端正在使用 `can0`，先协调使用时间，避免中断对方的任务。

~~~bash
ip -details -statistics link show dev can0
~~~

- 如果接口已开启且满足下方四项要求，直接进入 2.2。
- 如果接口为 `DOWN`，且已显示 `LISTEN-ONLY` 和 `bitrate 1000000`，只需执行 `sudo ip link set dev can0 up`。
- 如果接口为 `DOWN` 且配置缺失或不符，执行下面两行。只有成功设置 1 Mbit/s 和硬件只听模式后才会开启接口。

~~~bash
sudo ip link set dev can0 type can bitrate 1000000 listen-only on &&
  sudo ip link set dev can0 up
~~~

开启后再次检查。

~~~bash
ip -details -statistics link show dev can0
~~~

确认首行尖括号内包含 `UP`，CAN 控制器模式仅为 `LISTEN-ONLY`，状态为 `ERROR-ACTIVE`，速率为 `bitrate 1000000`。如果配置失败或任一项不符，先暂停采集。若需重新配置已开启的接口，确认可独占使用后按 2.3 关闭，再按本节配置并开启。

### 2.2 启动采集并手动保存样本

~~~bash
SESSION="../data/calibration/session_$(date +%Y%m%d_%H%M%S)"
python capture.py --interface can0 --out "$SESSION"
~~~

每批选一个**尚不存在**的目录。多个 D435i 可用 `--serial` 指定设备，板编号可用 `--board-id` 记录。采集窗口显示彩色画面和角点，同时保存配对的原生 Z16 深度。

1. **采第一组。** 让板正面在画面中清楚可见，确认采集窗口有键盘焦点。停稳约 1 秒后轻按空格，按下后继续保持静止，直到看到“已保存 0001 fit”。每次按键启动约 1 秒的监听窗口，按键时刻之后才取图。不要按完立即移动。
2. **采够 5 组后按 P。** 让板在不同位置呈现不同倾角，兼顾左右倾斜与前后俯仰。试算提示旋转不足时，补充不同方向的姿态。只做平移或反复绕同一轴转动会让求解不稳定。
3. **继续采到 20～30 组拟合。** 覆盖画面中心和边缘、不同高度和深度。若被拒收，按提示检查原因，修正后再按一次。成功的样本无需在原位重复采。
4. **另采至少 5 组验证。** 换到其他未用过的姿态，每个姿态停稳后按 V。两种按键都是一次一组。验证样本越能覆盖实际工作范围，越有助于发现局部误差。
5. **核对计数再按 Q。** 确认终端显示正常结束和 CAN TX 增量为 0。要继续在这一批补姿态，请在退出之前完成。现有批次不会被覆盖或追加。

### 2.3 采集结束后关闭 CAN

按 Q 或 Esc 后，等 `capture.py` 完成最后一次 CAN 检查、写入 `closed.json` 并退出，再关闭接口。若 `can0` 由你开启且没有其他任务使用，执行以下命令并确认接口为 `DOWN`。采集异常退出时也要检查接口是否仍开启。

~~~bash
sudo ip link set dev can0 down
ip -details link show dev can0
~~~

### 如何看懂提示

| 提示 | 下一步 |
|---|---|
| 需要已开启、ERROR-ACTIVE、1 Mbit/s 且处于 LISTEN-ONLY 的 CAN 接口 | 按 2.1 检查四项条件。若只看到 `DOWN` / `STOPPED`，且模式和速率正确，开启接口后再检查 |
| 角点不足或过于集中 | 检查反光、遮挡与板面朝向。每组至少 12 个分散角点，重投影 RMS 小于 1 px |
| 末端未静止 | 保持到“已保存”出现。静止窗口内相对参考反馈的位置和角度偏差分别不得超过 1 mm、0.35° |
| 与已保存位姿重复 | 换一个有明显区别的姿态。位置差小于 5 mm 且角度差小于 1° 会被视为重复 |
| 无完整反馈或时间窗不匹配 | 检查 P02 反馈、相机时钟与接收状态。不要用旧位姿填补缺失样本 |
| 试算偏差超过 5 mm 或 1° | 复核夹持、板面稳定性、位姿和时序。这个提示无法单独确定夹爪是否打滑 |

## 3. 离线求解与核验

以下命令不需要连接设备。在新终端运行时，重新激活环境、进入本目录并将 `SESSION` 指向采集目录。

~~~bash
python solve.py "$SESSION"
python verify.py "$SESSION" --out "$SESSION/verification.json"
~~~

求解只使用拟合组。输出 `candidate.json` 保存候选矩阵及每组残差。验证报告分开列出留出位姿的重投影误差、装夹位置偏差与旋转偏差。已有文件不会覆盖，省略 `--out` 可以只查看验证结果。

若提前结束试采且已有至少 5 组拟合和 1 组独立验证，可用 `python solve.py "$SESSION" --pilot` 和 `python verify.py "$SESSION" --pilot` 检查流程。试采只生成 `pilot.json`，不能作为正式外参。

矩阵 `T_A_B` 将 B 系的点变换到 A 系，平移单位为米。

| 输出 | 含义 |
|---|---|
| `T_B_C` | 彩色相机系到 P02 基座系 |
| `T_B_D` | 原生深度系到 P02 基座系，等于 `T_B_C × T_C_D` |
| `T_E_M` | 标定板系到 P02 反馈末端系，仅描述本批标定板的夹持关系 |

## 4. 生成示教工作区

当前 P02 原装夹爪使用[标称指尖偏移](../configs/robot/piper_gripper.json)。按 PiPER V1.1.0 手册第 52 页的装配尺寸，抓取中心 G 位于末端 E 局部 +Z 方向 142.5 mm，坐标轴方向保持不变。每帧用 `T_B_E(t) × T_E_G` 得到 G 在基座系的位姿。

首次生成时在项目根目录运行以下命令。已有 `workspace.json` 可以直接录制。重新标定时给新版本指定新的输出文件名。

~~~bash
cd /home/mecx/songling
mkdir -p data/runs/v03
python -m calibration.workspace data/calibration/session_01 \
  --tool configs/robot/piper_gripper.json --for-recording \
  --out data/runs/v03/workspace.json
~~~

生成程序核对拟合批次、留出位姿、相机参数、工具变换及裁剪范围。示教文件的 `status` 为 `demonstration`，原装夹爪的 `tcp.method` 为 `nominal`。不带 `--for-recording` 时只生成诊断配置。每条轨迹保存工作区快照和版本号。

## 模块与离线测试

- [preview.py](preview.py) 和 [capture.py](capture.py) 共用 [d435i.py](d435i.py) 的 640×480、30 Hz 原生彩色与深度流。[passive.py](passive.py) 负责只读接口检查和 P02 位姿解码。
- [solve.py](solve.py) 与 [verify.py](verify.py) 可独立离线运行。每批保留 `session.json`、`closed.json`，每个样本目录保留 `rgb.png`、`depth.png`、`silent.log.gz` 和 `sample.json`。拒收原因写入 `rejected.jsonl`。保留整个批次目录。
- 本模块不依赖 LeRobot 或 PyTorch。当前环境使用 Python 3.12、NumPy、OpenCV 4.11（含 ArUco）、Pillow、Tkinter、pyrealsense2。现场采集还需要 python-can、piper-sdk V3 和 Linux 的 `ip`、`timeout`、`candump`。离线求解和验证只依赖 NumPy 与 OpenCV。
- 在本目录执行 `python -m pytest -q tests`，或从仓库根目录执行 `python -m pytest -q calibration/tests`。测试使用模拟数据，不访问相机或 CAN。未安装 python-can 或 piper-sdk 时，会跳过相应的解码测试。
