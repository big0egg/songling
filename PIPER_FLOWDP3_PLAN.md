# 松灵 PiPER 真机实验手册 · LeRobot × FlowDP3

**第一项任务**　固定斜上方的 D435i 观察桌面，操作者用一台 PiPER 示教，另一台 PiPER 抓取方块并放入盒中。训练、推理都只预测执行臂。

**2026-12-17 · [V0.3 示教工作区已生成](#v03)。** 已用 `session_01` 和原装夹爪标称偏移回放 300 帧，复算指尖状态、逐帧矢量和双动作标签。首条正式示教待录制。详见[每日清单](daily.md)。

[环境配置与后端检查](README.md) · [运行、保存与回读示例](introduce.md) · [项目测试](tests/test_piper.py)

### 已完成并核验

- [x] **从臂固件与标定板尺寸（D01）**　从臂固件为 `S-V1.8-8`，使用 V3 解码。[A1 标定板](calibration/charuco_a1/)已打印，现场已确认实体尺寸。已采集 35 组实物位姿，30 组拟合、5 组留出。
- [x] **笔记本环境（D02–03）**　已在 RTX 4060 Laptop 上创建 `lerobot-cuda`。Python 3.12.16、PyTorch 2.9.1+cu128、torchvision 0.24.1+cu128、LeRobot 0.7.2 通过依赖检查。两份 YAML 的 Conda 依赖解析通过，已保存 [CUDA 依赖版本](environments/constraints-cuda.txt)。
- [x] **模拟采集（D04–06 的离线部分）**　已注册 PiPER 模拟机器人，启用只读采样并验证拒绝动作。模拟 RGB、Z16、反馈和目标有独立时间戳，超过同步阈值会拒绝写入。
- [x] **逐帧几何（D10–11 的离线部分）**　深度反投影、基座变换、裁剪、体素降采样和确定性 FPS 已接通。初版每帧保存 `[512,3]` XYZ 和 `[512,4]` 位移与模长，已验证符号、单位及深度回读重建。
- [x] **数据与视图（D12–13、D18–19 的离线部分）**　LeRobot v3 同帧写入固定 S4 `[23]`、`action_joint [7]` 和 `action_ee [10]`。16 帧模拟轨迹回读通过，索引 1 的两个窗口均无填充。另用 3 条轨迹验证了跨轨迹边界、填充掩码和各自动作统计。
- [x] **编码器（D15–17 的离线部分）**　已接入 LeRobot 策略工厂、配置和处理器。A/B/C/D 在相同 CPU 输入与权重下与原实现的编码特征和输入梯度一致。CPU 和 CUDA 都通过了编码器反向传播、AdamW 参数更新和内存权重回读。

<a id="v03"></a>

### 2026-12-16　V0.3 离线验收

按[运行说明](introduce.md#v03)使用笔记本 Conda 环境。历史日志、标定原件与 V0.2 的统计保留原样。当前离线报告在本机 `data/runs/v03/`。

| 检查 | 结果与边界 |
|---|---|
| 统一主从臂开度 | 有效行程模式下 [−1.00, 0] mm 归零，正值不变，低于 −1.00 mm 标记无效。保留原值、修正标志与有符号力矩。30 秒日志修正 P01 1,353 组、P02 1,024 组。空载约 11 mm 的正值仍需核实 |
| [主臂目标](leader.md) | 以 CAN 首帧起算，舍去不足 100 ms 的尾段。65 秒无目标，20 秒 153/199 段有目标，30 秒 286/299 段有目标。数据不含同期相机，不能用作训练 |
| 静态回放 | `session_01` 的 35 组原生深度均通过逐帧几何检查，同步残差 P95 为 2.24 ms，几何计算 P95 为 38.36 ms。诊断使用 E 和初始裁剪范围，保留本次结果作为诊断记录 |
| [同步与对齐](tests/test_piper_sync.py) | 相机帧与反馈分开计时，观测容差 10 ms，动作延迟初始上限 100 ms。已覆盖时钟回退、区间边界、跨 ±180° 的姿态插值、超时、无历史目标和运动中断流 |
| [录制与回读](tests/test_piper_recording.py) | 模拟 19 帧含一个动作空档，基线分为 2 + 16 帧，验证用规则恢复为 19 帧。两种动作均从同一目标生成。注入写盘失败、队列满和缺帧，拒绝导出未完成的记录 |
| 加速写盘 | 临时目录中写入 6,000 组模拟 RGB、Z16、状态和点云，5,999 个实收模拟目标和 1 个刻意保留的空档，抽查 6 帧通过。受控供帧，写入阶段 144.66 秒，单帧处理及写盘 P95 为 25.45 ms。真实 10 分钟联调单独验收 |

<a id="v02"></a>

### 2026-12-16　V0.2 实测记录

现场确认两台均已上电，主从线已接，电脑接同一 CAN 总线。只使用原有反馈。没有发送查询、使能、复位、切换模式、夹爪或运动命令。相机和 CAN 分时测试。

| 检查 | 实测 | 判定 |
|---|---|---|
| D04–05 硬件静默 | `can0` 1 Mbit/s，确认 `LISTEN-ONLY` 后开启，监听 65 秒后关闭。接口 RX 增加 204,267，TX 增加 0，收发错误和接口丢包计数均为 0 | 通过本次启停。结束为 DOWN / STOPPED，仍保留比特率和静默配置 |
| SDK V3 回放 | 日志 204,166 帧，首末相隔 64.999 秒。以状态帧为起点，14 个 ID 组成 13,000 组，约 200 Hz，组内跨度 P95 1.727 ms，最大 2.406 ms | 通过静态反馈解析。接口计数窗口比日志长，两数相差 101 帧。未以此宣称全程无丢帧 |
| 静态监听 65 秒 | `0x151/155/156/157/159` 各 0 帧，对应 +0x10 和 +0x20 候选 ID 也为 0 | 这段静止记录未观察到目标，未用反馈代替动作 |
| 追加动态监听 20 秒 | 现场人员移动主臂，电脑 TX 增量为 0。收到 1,440 组完整目标，3,999 组完整反馈。关节 1 目标和反馈共同变化 | 夹爪目标 −0.350 mm、反馈 −0.140 mm，全部目标被开度校验拒绝。后续补测见 [Day 5](#d05-replay) |
| 静态 S4 | 夹爪模式 0，行程原值恒为 −140，即 −0.140 mm。反馈力矩 −0.231 至 +0.081 N·m。关节角和控制器位姿未变化，六路电机转速字段齐全 | 静态 13,000 组均未通过非负开度检查，保留原始符号 |
| 末端与状态 | 首组控制器位置 [55.791, −1.520, 199.182] mm。SDK FK 的 DH 偏移开 / 关对应位置差 0.00194 / 9.949 mm。状态字节恒为 `0100010001000000` | 单一静止姿态初核。状态为 CAN 控制、关节模式、示教状态 0、运动状态 1（未到达指定点位）、错误码 0。不能单凭状态判定主从关系、故障原因或物理精度 |
| D06 RGB-D | D435i，USB 3.2，640 × 480，RGB8 + Z16。两轮各 60 秒、各 1,799 对、29.979 Hz。帧号无跳号、重复、回退，时间戳递增 | 相机独立采集通过。两路均为 global_time，第二轮帧时间差 P95 0.018 ms。未验证相机与 CAN 时间同步 |
| D06 反投影 | 深度比例约 0.001 m/计数。第二轮 1,799 帧均成功生成相机系 XYZ，最少 204,727 个有效点，全画面平均无效深度 32.92% | 有效点数逐帧与非零深度数一致，首帧抽样复核 XYZ。工作区覆盖率、基座外参、真实 TCP 矢量与 FPS 留到标定后 |
| 回归检查 | 根目录 30 项通过，16 帧模拟录制回读、J7、E10 和 `pip check` 通过 | 新监听入口的异常退出与 TX 变化使用模拟测试。实机用 `candump` 采集后离线解码，未实测重连 |

本机证据保存在 Git 忽略的 `data/verification/2026-12-16/`。其中 `silent.log.gz`、`can.json` 用于回放，`before/configured/active/end/after.json` 记录五个接口阶段，`camera.json`、`camera_clouds.json` 为两轮相机统计。没有保存图像、点云或示教 episode。[复核命令](introduce.md#passive)

<a id="d05-replay"></a>

### 2026-12-16　Day 5 · 30 秒空载动态监听

现场操作者确认两臂均有空载开合。电脑仅接收，`can0` 在 1 Mbit/s 硬件静默模式下 RX 增加 116,598，TX 增加 0，结束为 DOWN / STOPPED。日志覆盖 29.998 秒，记录 116,434 帧。接口计数与日志的起止窗口不同。未启动相机。

| 通道 | P01 目标范围 | P02 反馈范围 | 同时刻相关系数 | 速度与角度差分相关系数 |
|---|---:|---:|---:|---:|
| J1（°） | −14.06～11.91 | −13.72～11.66 | 0.9972 | 0.9978 |
| J2（°） | 0.69～119.76 | 0.31～119.13 | 0.9994 | 0.9985 |
| J3（°） | −87.59～−35.88 | −87.43～−36.16 | 0.9978 | 0.9984 |
| J4（°） | −38.70～16.64 | −38.32～16.21 | 0.9862 | 0.9970 |
| J5（°） | 23.65～64.63 | 23.98～63.82 | 0.9890 | 0.9930 |
| J6（°） | −82.68～21.52 | −80.94～21.00 | 0.9961 | 0.9975 |
| 夹爪（mm） | −0.70～74.20 | −0.14～69.86 | 0.9748 | — |

- **通道核对**　按每个目标接收时刻对反馈做线性插值，未平移时间。逐通道比较七路反馈，相关性最强的均为同名通道。相关性描述跟随趋势，不能替代独立位置测量。
- **速度与力矩**　将[速度原值](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/piper_msgs/msg_v2/feedback/arm_feedback_high_spd.py)乘 0.001 得到 rad/s。比较 100 ms 内的时间加权均速和同期关节角差分，排除缺帧窗口。六路过原点拟合比例为 0.991～1.012。[夹爪反馈力矩](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/piper_msgs/msg_v3/feedback/arm_feedback_gripper.py)按有符号整数乘 0.001 解码，本轮为 −1.546～0.290 N·m，未做外部力矩校准。
- **计数**　5,354 组完整目标中，4,001 组通过、1,353 组因负开度被拒。目标间隔中位数 5.00 ms，最长 557.16 ms，2 次超过 100 ms。6,000 个反馈周期中，5 组不完整。5,995 组完整反馈中，4,971 组通过 S4 数值检查，1,024 组因负开度被拒。两路计数独立，不能直接当作可训练帧数。
- **夹爪待核实**　25.75～28.25 秒内，P01 目标中位数 −0.35 mm，P02 反馈维持在 10.92～11.34 mm，反馈力矩中位数 −1.043 N·m。另一个空载片段（18.50～19.00 秒）反馈中位数为 −0.07 mm。缺少同期独立量距，不能把约 11 mm 当成物理间距或固定偏差。保留原值，后续分别核对 P01、P02 零点及开度映射。

本机证据位于 `data/verification/2026-12-16/listen30-p0i8oNMJ/`。用 `silent.log.gz` 回放，`can.json` 保存解码计数，`comparison.json` 保存逐通道统计及分段数据，`day5.svg` 标出待复核片段。

### 2026-12-15　V0.1 验证记录

| 检查 | 实测结果 | 覆盖范围 |
|---|---|---|
| 清理旧环境后运行根目录测试 | 11 项全部通过 | PiPER 项目测试 |
| 按运行文档分别临时录制、保留数据再回读 | 两次均为 16 帧，J7、E10 都通过 | 合成 RGB-D 与模拟运动学 |
| D 组相同输入、相同初始权重下的 CPU / CUDA 编码结果 | J7 最大绝对差 `5.96e-7`，E10 为 `3.58e-7` | 两个 `[2,256]` 观测特征张量，尚无策略动作输出 |

### 接下来优先完成

1. 补记[主臂 P01 的固件版本](#arm-inventory)，核对两台夹爪的物理开度，使用独立片段验收映射。另行获准后再补验异常退出与重连。
2. 复核候选外参的装夹提示和抓放区域的视野覆盖。示教使用 `data/runs/v03/workspace.json`，诊断轨迹保留各自原始配置。
3. 单独授权后进行 60 秒及 10 分钟联合试采，核对时间、存储、丢帧、TX 和停发时的反馈。通过后先录一条完整示教。
4. 并行核实训练机的显卡型号、系统与驱动，完成 ROCm 后端检查。

[日程](#schedule) · [两机环境](#env) · [固件与通信](#can) · [打印](#board) · [手眼标定](#calib) · [逐帧点云](#cloud) · [数据格式](#data) · [策略集成](#policy) · [动作对照](#control) · [部署验收](#deploy) · [GitHub](#repo)

<a id="schedule"></a>

## 1　按工作日推进

原估算为 **25 个工作日完成第一轮对照，另留 3～5 天排查问题**。下表按原计划编号跟踪剩余验收项，预计天数为各阶段原预算。上方已勾选的离线成果无需重做。涉及实机的阶段只在对应实测通过后完成。

| 进度 | 工作日 | 原预计 | 还需完成 | 通过条件 |
|---|---|---:|---|---|
| 部分完成 | D01 | 1 天 | 仅余主臂 P01 固件 | 两臂编号、角色、固件及核对依据齐全，标定板实体尺寸已确认 |
| 部分完成 | D02–03 | 2 天 | 在 AMD 机核实环境并导出依赖版本 | 两机能读取同一份数据，ROCm 反传与参数更新通过 |
| 部分完成 | D04–05 | 2 天 | 核实两台夹爪开度与零点，用独立片段验证，复核现场异常退出和重连 | 两臂数据可区分，S4 数值有效，电脑全程 TX 增量为 0 |
| 实测通过 | D06 | 1 天 | 已完成独立 RGB-D 采集与逐帧反投影，跨设备同步留到联调 | 两轮各 60 秒，帧率、帧号、深度有效性和时钟域均有记录 |
| 部分完成 | D07–09 | 3 天 | 复核候选外参，标定 TCP 和工作区 | 复核留出位姿，保存指尖偏移和工作区版本 |
| 静态回放通过 | D10–11 | 2 天 | 实测点云、TCP 叠加显示和速度测试 | 每帧 2,048 个配对点，位移符号、模长和时延均通过检查 |
| 离线通过 | D12–13 | 2 天 | 实机连续写入、异常中断和队列压力测试 | 10 分钟内零静默丢帧，超时片段被标记，原始深度可重建 |
| 待开始 | D14 | 1 天 | 硬件主从示教 5～10 条成功轨迹 | 可复核抓取和释放的时间、位置与夹爪标签，电脑只接收 |
| 部分完成 | D15–17 | 3 天 | 迁移时间网络、损失、采样器、EMA 和动作队列 | 完整模型的前向、反向、存取、采样和重置通过 |
| 视图已通过 | D18–19 | 2 天 | 接入训练入口，在 AMD 上分别做 J7 / E10 小样本过拟合 | 损失有限且能下降，重载后的动作维度和时间索引正确 |
| 待开始 | D20 | 1 天 | 扩到 30～50 条示教，按相同划分启动两组训练 | 训练工件、预处理和数据集散列可追踪 |
| 待开始 | D21–22 | 2 天 | 在笔记本上加载两组策略，回放并在线只预测 | 跨平台固定输入对照通过，测出从曝光到动作就绪的延迟 |
| 待开始 | D23 | 1 天 | 离线模拟断连、旧帧、越界和超时 | 故障后不再下发目标，清空队列，恢复需要人工确认 |
| 待授权与验收 | D24–25 | 2 天 | 获准后分阶段真机小试，汇总对照结果 | 报告每组尝试次数、成功数、失败原因、延迟和干预次数 |

**依赖顺序**　标定通过后才采正式距离点云。小数据集回读通过后再批量示教。跨机检查和离线安全测试通过后才进入真机阶段。表内天数用于安排工作，不构成自动使能、移动或发布的授权。

<a id="env"></a>

## 2　两台电脑，一份 LeRobot 工程

~~~text
笔记本 · RTX 4060 Laptop 8 GB
    示教时   PiPER 监听 + D435i → 逐帧几何处理 → LeRobot Dataset v3
    推理时   同一几何处理 → FlowDP3Policy → 本地动作检查 → PiPER SDK
                  │ 数据集与清单              ↑ 模型、处理器与清单
                  ▼                           │
训练机 · RX 7700 系列 12 GB
    同一提交的 LeRobot → 7D / 10D 训练 → 独立验证 → 导出推理目录
~~~

两台电脑各建一个新环境。笔记本本地完成闭环，训练机离线时也能推理。第一版没有远程推理服务、ROS、独立旧 DP3 运行时或强制 Zarr 转换步骤。

### 2.1　建议锁定的起始组合

本机 [pyproject.toml](lerobot-main/pyproject.toml) 声明 LeRobot 0.7.2、Python ≥3.12、torch ≥2.7、NumPy ≥2。旧策略 README 里的 Python 3.8、torch 2.4.1、NumPy 1.23.5 只用于保留仿真复现环境。

| 项 | 笔记本 | AMD 训练机 |
|---|---|---|
| Conda 环境 | [lerobot-cuda](environments/lerobot-cuda.yml) | [lerobot-rocm](environments/lerobot-rocm.yml) |
| 硬件依据 | 实测 8188 MiB，驱动 580.159.03 | 旧 README 记为 RX 7700 XT 12 GB、gfx1101、Ubuntu 22.04.5、ROCm 6.4.0，需在训练机复核 |
| Python / 项目 | 3.12，同一 Git 提交 | 3.12，同一 Git 提交 |
| PyTorch | 2.9.1 + cu128，torchvision 0.24.1 | 候选 2.9.1 + ROCm 7.1.1，torchvision 0.24.0 |
| 基础库 | NumPy 2.x、OpenCV 4.11 系列、PyAV | 相同数据和模型依赖，训练另加 Accelerate |
| 真机依赖 | [V0.2 采集依赖](environments/requirements-v02.txt)已安装，`pip check` 通过 | 不装机械臂驱动及相机 SDK。训练模块导入时不加载设备库 |
| 初始精度 | FP32、推理批量 1 | FP32、批量 1 起，测得峰值后试 2，再用梯度累积 |

**训练机的选择顺序**

1. 先记录 `cat /etc/os-release`、`uname -r`、`rocminfo`、`rocm-smi`、`/dev/kfd` 和渲染节点的访问情况。确认是 RX 7700、RX 7700 XT 还是其他型号，不能只凭 12 GB 判定。保留原来的 `dp3-local`、驱动和系统。
2. 如果机器仍是 Ubuntu 22.04，优先评估 AMD 发布的 **Ubuntu 24.04 / Python 3.12 / ROCm 7.1.1 / PyTorch 2.9.1** 训练容器。先按 [Radeon 支持矩阵](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.1.1/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html) 核实 GPU、宿主系统、内核和驱动，再核验镜像中的 Python、torchvision、GPU 可见性。候选镜像为 `rocm/pytorch:rocm7.1.1_ubuntu24.04_py3.12_pytorch_release_2.9.1`，见 [AMD 镜像表](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.1.1/install/3rd-party/pytorch-install.html)。容器依赖宿主驱动，不能解决任意版本不兼容。若不匹配，先走隔离试验或单独安排驱动变更。
3. 如果训练机已是受支持的 Ubuntu 24.04，可在新虚拟环境中使用 [AMD 7.1.1 的 cp312 软件包](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.1.1/docs/install/installrad/native_linux/install-pytorch.html)。该组合配套 torchvision 0.24.0，按 AMD 提供的整组版本锁定。该文档的 Ubuntu 22.04 示例是 cp310，无法直接满足本地 LeRobot。不要混装 cp310 和 cp312。
4. 若希望保留现有 6.4 系列栈，可先验证 [PyTorch 官方 ROCm 6.4 构建](https://pytorch.org/get-started/previous-versions/) 与实机的兼容性。AMD 在 [ROCm 6.4.2 发布说明](https://rocm.docs.amd.com/en/docs-6.4.2/about/release-notes.html)中列出了新增的 RX 7700 XT 支持。原 README 中的 6.4.0 与 `HSA_OVERRIDE_GFX_VERSION` 记录不能作为本轮通过证据。遇到 invalid device function 时暂停正式训练，复核硬件与构建，保留旧环境。

### 2.2　执行方式和验收

安装命令和设备检查统一见 [README.md](README.md)，两机数据回归步骤见 [introduce.md](introduce.md)。笔记本已通过独立检查。AMD 端仍需实测并导出依赖版本。

已查的 PiPER 需要 V3 接口。已确认采集环境可导入 `C_PiperInterface_V3` 和 `C_PiperParserV3`，版本选择见第 3.1 节。OpenCV 保持单一 `cv2` 来源，验证 `cv2.aruco.CharucoDetector` 存在。headless 环境用独立可视化工具，避免依赖 `cv2.imshow`。在 AMD 端装好匹配的 torch 和 torchvision 后，同样冻结后端，在环境内安装 `./lerobot-main[training]`，配套 TorchCodec 0.8.x。容器中使用容器内的环境路径，保留镜像内已有 GPU 包。若 TorchCodec 在 ROCm 或本机 FFmpeg 上加载失败，先验证本地 LeRobot 的 PyAV 路径，几何训练视图不需要解码视频。[TorchCodec 对照表](https://github.com/meta-pytorch/torchcodec#installing-torchcodec)

- 两机分别记录系统、驱动、GPU、Git SHA、`pip freeze`、torch 及 `torch.version.hip`、`torch.version.cuda`。不要把 CUDA 的整份锁文件安装到 ROCm。
- ROCm 的 PyTorch 同样使用 `torch.device("cuda:0")`。以 `torch.version.hip` 判断 AMD，禁止用 `torch.cuda.is_available()` 推断 NVIDIA。[PyTorch HIP 语义](https://docs.pytorch.org/docs/main/notes/hip.html)
- 先跑矩阵乘法、Conv1d 反传、FPS、球查询、一次完整优化器更新和 checkpoint 回读，再测显存。避免依赖仅支持 NVIDIA 的自定义算子。首轮关闭混合精度和编译优化，AdamW 可从 `foreach=False` 起步。
- 本地框架使用 `opencv-python-headless` 和 NumPy 2，远离旧版 Gym、MuJoCo、SAPIEN、ROCm 专用第三方扩展。只迁入训练所需的纯 PyTorch 几何、网络、损失和求解器。

<a id="can"></a>

## 3　区分单臂固件查询、双臂录制与策略控制

### 3.1　固件检查记录

**2026-12-15 单臂实测**　此次接在 `can0` 的 PiPER 固件为 **`S-V1.8-8`**。响应中提取出的连续版本字符串为 `S-V1.8-8260519`，按[官方 SDK 的读取规则](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/interface/piper_interface_v2.py)从 `S-V` 开始取 8 个字符。后缀另存，不据此判断型号或版本。12 月 16 日现场确认该次查询对应从臂 P02。

电脑端使用 1 Mbit/s，发送了 1 帧固件请求，收到 88 字节版本响应。收发错误均为 0。未发送使能、复位、夹爪或运动指令。完成后确认 `can0` 为 DOWN / STOPPED，接口仍保留 1 Mbit/s 比特率设置。此次查询不计入被动监听验收。

**适配决定**　该臂按[松灵 V3 接口文档](https://github.com/agilexrobotics/piper_sdk/blob/master/assets/V3/INTERFACE_V3.MD)接入。旧目录 0.6.1 保留。`lerobot-cuda` 已锁定[预发布版 0.7.0a1](https://github.com/agilexrobotics/piper_sdk/blob/master/CHANGELOG.MD)，通过协议解析和离线 FK 检查。监听路径不创建 SDK 控制接口，不调用 `ConnectPort`。

<details>
<summary>12 月 15 日单臂固件查询记录（会发帧，不适用于当前双臂或静默配置）</summary>

12 月 16 日最后一次监听结束时 `can0` 已关闭并保留 `LISTEN-ONLY`。适配器重新枚举后可能丢失该标志，后续每次监听前需重新检查。下方历史命令会发帧，不适用于双臂共线。

仅用于本机已核对的 `can0`、单台 PiPER、原接口关闭、相同适配器及 1 Mbit/s 的情形。若已连主从、接口已由别的程序使用、设备名或速率不符，跳过本段。下面的子 shell 只操作电脑接口的启停和比特率。查询与本地 `piper_sdk/interface/piper_interface_v2.py` 的 `SearchPiperFirmwareVersion` 一致，仅发一次版本请求，不调用其他 SDK 初始化。命令结束时关闭本次开启的接口，所设比特率可能保留至下次设置。密码仅在本机 sudo 提示下输入。

~~~bash
(
  set -e
  test "$(cat /sys/class/net/can0/operstate)" = down
  (( ( $(cat /sys/class/net/can0/flags) & 1 ) == 0 ))
  sudo ip link set dev can0 type can bitrate 1000000
  trap 'sudo ip link set dev can0 down' EXIT
  sudo ip link set dev can0 up
  /usr/bin/python3 -IB - <<'PY'
import re, socket, struct, time
with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as s:
    s.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack("=II", 0x4AF, 0xC00007FF))
    s.bind(("can0",))
    s.settimeout(0.2)
    s.send(struct.pack("=IB3x8s", 0x4AF, 8, bytes([1]) + bytes(7)))
    buf = bytearray()
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        try:
            can_id, n, data = struct.unpack("=IB3x8s", s.recv(16))
        except socket.timeout:
            continue
        if can_id == 0x4AF:
            buf.extend(data[:n])
    version = re.search(rb"S-V[0-9]+[.][0-9]+-[0-9]+", buf)
    print(version[0].decode() if version else "未收到可识别的固件版本")
PY
)
ip -details link show can0
~~~

确认最后一行接口状态为 DOWN。如未收到版本，保留结果并核对供电、接线和接口映射，勿自动切换控制模式。**如果已由其他终端临时开启接口，不能叠加执行本段。**

</details>

本地 `~/diffusion-policy-MecX/piper_tests/piper_test_1.py` 第 155 行会做 SDK 初始化，第 164～166 行还会查询多项参数，第 177 行才取固件。它不适合直接放到主从被动录制进程里。本地 0.6.1 的 `SearchPiperFirmwareVersion` 负责发起版本请求，`GetPiperFirmwareVersion` 只读取缓存。返回 `-0x4AF` 或空值表示没拿到版本，不能拿接口版本、DH 偏移或版本注释代替。

1. 在单臂独立接线、无人下发控制、经现场确认时读取版本。记录物理臂标签、固件原文、CAN 适配器、SDK 版本与日期。两台分别检查，避免共享总线响应混淆。
2. 查询工具只允许发送固件查询，禁用初始化参数查询、使能、复位、回零、模式切换、夹爪和运动命令。查询结束恢复电脑 CAN 接口原有启停状态。
3. [松灵双臂文档](https://github.com/agilexrobotics/piper_sdk/blob/master/assets/double_piper.MD) 对固件 1.8-8 及以后指定 `C_PiperInterface_V3`。此前版本逐台核对 SDK 兼容范围和 DH 模型。本地 `~/piper_sdk` 为 0.6.1，只看到 V2 和旧接口，不能直接假定支持 V3。

<a id="arm-inventory"></a>

#### 两臂档案

| 固定设备编号 | 本次角色 | 固件原文 | 核对依据 |
|---|---|---|---|
| `P01` | 主臂，手动示教 | 待核对 | 2026-12-16 现场确认编号与角色。现有 65 秒静态及 20 秒动态日志均无 `0x4AF` 版本响应 |
| `P02` | 从臂，跟随执行 | `S-V1.8-8260519` | 2026-12-15 单臂查询，解析为 `S-V1.8-8`。2026-12-16 操作者确认该台为从臂 |

1. 2026-12-16 操作者确认两台 PiPER 的固定项目编号为 P01、P02。以后若互换角色，保留设备编号，按采集批次另记角色。厂家序列号与项目编号分开管理。
2. 两台共用电脑端 `can0`。2026-12-16 监听记录为 USB-CAN、`gs_usb`、1 Mbit/s、硬件 `LISTEN-ONLY`，电脑端使用 `piper-sdk 0.7.0a1` 的 V3 解码器。接口名和报文 ID 均不能作为机械臂的唯一编号。
3. 本次现场确认双臂仍共线，未启用接口或发送版本请求。可用能对应 P01 的交付或升级记录补齐固件信息。若需沿用单臂查询方法，待 P01 单独接入且获准后，只查询固件并记录原文、来源和日期。

### 3.2　示教过程只监听

~~~text
操作者 → 主臂 ──硬件 CAN 主从链路──→ 从臂
                      │
                      └→ 笔记本接收主臂目标与从臂反馈
D435i ──USB 3──────────→ 笔记本采集 RGB-D
~~~

双臂相连时，主臂拥有运动控制权。把“电脑只读”实现为程序约束。共享 CAN 接线本身并不保证电脑不能发帧。

| 真机模式 | 电脑的范围 | 接口与进度 |
|---|---|---|
| 被动监视 | 接收反馈，不自动查询固件 | [V0.2 诊断入口](lerobot-main/src/lerobot/scripts/piper_monitor.py)，独立于模拟机器人 |
| 主从示教 | 仅监听，保存主臂目标与从臂实际状态 | [piper_record](lerobot-main/src/lerobot/scripts/piper_record.py) 保存原始数据，[piper_replay](lerobot-main/src/lerobot/scripts/piper_replay.py) 离线导出 LeRobotDataset |
| 影子推理 | 读采集数据并预测，仅可视化、写日志 | 同一策略，执行器断开 |
| 自主执行 | 主臂退出控制并现场确认后，明确选择一种执行器 | `Piper.send_action`，默认禁用 |

- V0.2 使用 `candump` 与 [SDK V3 协议解析器](lerobot-main/src/lerobot/robots/piper/passive.py)。硬件静默配置与接口 TX 计数分别核验。现场诊断入口不自动启用接口或重连，也不调用 SDK 的 `ConnectPort`。
- 对照 `GetArmJointCtrl / GetArmGripperCtrl` 的目标和 `GetArmJointMsgs / GetArmGripperMsgs / GetArmEndPoseMsgs` 的实测值。拆帧更新的六关节、六维末端要检查各子帧时间和完整性，禁用用默认零填补读不到的状态。关节千分之一度转 rad，位置或夹爪千分之一毫米转 m。SDK FK 若已返回 mm 和度，按其接口单独换算。
- 录制入口放进 LeRobot 的 `scripts`。本地 [标准录制循环](lerobot-main/src/lerobot/scripts/lerobot_record.py) 在没有遥操作动作时会跳过写帧，有遥操作动作时会调用 `send_action`。为被动示教单写采集循环，复用 LeRobot 的硬件接口、数据集、任务和 episode 管理。监听模式调用 `send_action` 直接报错。
- 验收时记录电脑接口的 TX/RX 计数，观察 60 秒并覆盖开始、结束、退出、重连。要求 RX 更新、电脑 TX 增量为零，单独运行固件查询的时间段排除在录制之外。旧项目的 `Piper_Arm` 是逻辑名称，当前实际检测为 `can0`，按适配器物理端口映射，避免硬编码。

<a id="board"></a>

## 4　拓竹 A1 标定板打印说明

[标定板文件](calibration/charuco_a1/)已合并为一套，附有[七个文件的 SHA-256 校验清单](calibration/charuco_a1/SHA256SUMS.txt)。

**先选一种打印路线。** 有 AMS Lite 时首选双色齐平版。只有一只喷头和手动换色能力时，用换色版验证识别。对于精度实验，优先选择经实测平整的齐平板或纸质模板贴刚性平板。

| 文件 | 使用方法 |
|---|---|
| [A1_AMS_flush.3mf](calibration/charuco_a1/A1_AMS_flush.3mf) | 含两个零件的标准 3MF。白底和黑色嵌件共面，总厚 3.2 mm。导入为模型，在 Bambu Studio 选 A1 和实际喷嘴，给两个部件分配白色和黑色耗材 |
| [白底 STL](calibration/charuco_a1/A1_AMS_1_white.stl) 与 [黑色 STL](calibration/charuco_a1/A1_AMS_2_black.stl) | 若 3MF 导入时丢失颜色或零件信息，同时选择两个 STL，作为一个对象的多个零件导入，保留相对位置。不要让黑色单独落到热床或自动排列 |
| [A1_manual_swap.stl](calibration/charuco_a1/A1_manual_swap.stl) | 一体模型，先打 3.2 mm 白底，再用黑色打 0.4 mm 图案。首层和其余层都为 0.20 mm 时，在第 16 层结束、第 17 层开始前暂停换色，最终 18 层。以切片预览首次只剩图案的层为准 |
| [A4 矢量模板](calibration/charuco_a1/charuco_A4_100pct.pdf) 与 [空白背板](calibration/charuco_a1/A1_plain_backer.stl) | A4 横向，选实际大小 100%，关闭适合页面、无边距放大和自动缩放。量下方的 100 mm 线，按四角裁切标记剪成 230 × 170 mm，平贴在平整背板上。模板上的文字和刻度都在裁切区外 |
| [相机端参数 JSON](calibration/charuco_a1/charuco_7x5.json) | 标称尺寸采用米，打印后单独保存实测参数和板编号，不要用实测值覆盖设计原件 |

| 参数 | 标称值 |
|---|---|
| 外形 | 230 × 170 mm，A1 标称打印空间 256 × 256 × 256 mm |
| 有效图案与留白 | 210 × 150 mm，四边各 10 mm 白边 |
| 棋盘格 | **横向 7 格，纵向 5 格**，每格 30 mm，内部角点 6 × 4 = 24 个 |
| 标记 | `DICT_4X4_50`，外框边长 21 mm，黑边 1 模块，ID 0～16 共 17 个，`legacyPattern=false` |
| 方向 | 正视图左上为黑格，ID 0 在首行第二格，ID 16 在末行第六格。模板顶边朝上，禁止镜像。位姿计算由 OpenCV 的角点 ID 和模型点确定 |
| 模型高程 | 齐平版黑件占 Z = 2.6～3.2 mm。手动版黑色图案占 Z = 3.2～3.6 mm |

**切片前检查**

- 选择哑光、遮光的白与黑材料，建议同类 PLA。0.4 mm 喷嘴、0.20 mm 固定层高、3～4 道墙、4～5 层顶底、约 15%～20% 填充作为试打起点。图案朝上，100% 比例，无支撑，无自适应层高。见 [A1 规格](https://cdn1.bambulab.com/documentation/quick-start-a75adcb1d5d5e/Quick%20Start%20Guide%20for%20A1.pdf#page=22)。
- 检查裙边、擦料塔和机器禁区，必要时沿短边调整摆放。禁用向白色表面冲刷黑料，逐层确认黑白互补且内孔未被填黑。3MF 是通用几何文件，不含机器预设、温度和 G-code。
- 换色版顶面有 0.4 mm 高差，斜视可能产生系统偏差。正式标定优先齐平版。纸质路线也要实测，注意覆膜反光、纸张变形和气泡。
- 冷却后用直尺检查翘曲，再测横向 7 格共 210 mm、纵向 5 格共 150 mm、多个标记的外框 21 mm。横纵格长分别为 `Lx/7`、`Ly/5`。若均匀缩放，按实测格长和标记长度换算为米。横纵缩放相差超过 0.2% 或板面最大翘曲超过 0.5 mm 时，优先重打或换平板。以上是本实验拟定的筛查值。
- 标记背面记录编号和正上方。尚未掌握夹爪安装孔距，交付的是无孔板，使用背部刚性夹具，避免遮挡图案或夹弯板面。确认装夹重量、间隙、刚度和热床摆放后再用。

**数字检查已完成**　使用 OpenCV 4.11.0 回读 PDF、双色 3MF、分件 STL 和换色 STL 的正面投影，均读到 ID 0～16 和 24 个内部角点。另对 3MF 测试了 3 个模拟斜视角度，两个 640 × 480 和一个 1280 × 720 投影也都识别完整。验证了 STL 和 3MF 网格的闭合性、尺寸和黑白体积。数模检查不包含 Bambu Studio 实际切片、实物打印或真实相机测试。[OpenCV ChArUco 说明](https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html)

**2026-12-16 现场确认**　标定板已打印，操作者已核对实体尺寸。暂未提供逐项实测值与最大翘曲，表格留空待归档。标称尺寸不代填实测值。实物角点识别和外参标定另行验收。

| 板编号 | 版本 | 横 7 格 mm | 纵 5 格 mm | 标记 mm | 最大翘曲 mm | 合格 |
|---|---|---:|---:|---:|---:|---|
| | | | | | | |

<a id="calib"></a>

## 5　固定斜上方 D435i 的眼在手外标定

**目标**　求从深度光学坐标系到执行臂基座的刚体变换，以及从臂反馈末端到实际抓取中心的偏移。标定使用从臂反馈。主臂的位置不参与点云计算。

### 5.1　定义坐标系和安装

用 `T_A_B` 表示把 B 系中的点变到 A 系，齐次列向量左乘。B 是从臂基座，E 是选定的 SDK 末端参考系，G 是两指抓取中心 TCP，C 是彩色光学系，D 是深度光学系，M 是棋盘格。

1. 将 D435i 固定在能覆盖方块、盒子和完整抓取路线的位置，锁紧支架。记录序列号、分辨率、流配置、原生内参、畸变模型、`depth_scale`、`T_C_D` 及时间戳域。建议先用 RGB 与深度各 640 × 480、30 Hz，现场检查支持的流组合。
2. 采用**固定相机＋标定板刚性固定在执行臂末端**。板相对于 E 的位置在整个采集中必须不变。相机和板都固定在桌面时，无法通过这组运动解出眼在手外关系。
3. 彩色图检测用 `CharucoBoard((7,5),0.030,0.021,DICT_4X4_50)` 的等价构造方式，格长采用实测值。用 `CharucoDetector.detectBoard`、`board.matchImagePoints`、`solvePnP` 估算 `T_C_M`。用 RGB 对应内参和畸变模型，可先去畸变再配套更新后的内参，避免重复校正。优先验证出厂内参，检测到稳定系统误差再独立重标。

### 5.2　采样与求解

- 计划获取 20～30 组静止位姿做拟合，另留至少 5 组独立位姿做验证。覆盖中心和边缘、不同深度，绕两个以上不平行轴产生姿态变化，避免只有平移或始终平行。位姿变化由现场人员单独安排，标定程序本身只采集。
- 每个姿态稳定后同步保存 RGB、所有角点与 ID、`T_B_E`、时间和质量指标。可从每幅至少 12 个分散的内部角点、重投影 RMS 小于 1 px 开始筛帧。拒绝背面、模糊、跳变、重复姿态和明显板面滑动。
- 每帧满足 `T_B_E(i) · T_E_M = T_B_C · T_C_M(i)`。用 OpenCV `calibrateHandEye` 进行 eye-to-hand 求解时，把机器人输入替换为 `T_E_B(i) = inverse(T_B_E(i))`，相机输入仍是 `T_C_M(i)`，解释返回值为 `T_B_C`。用独立位姿检查 `inverse(T_B_E) · T_B_C · T_C_M` 是否近似固定。可用两种求解方法交叉检查。[OpenCV 手眼标定](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
- 原生深度流反投影得到 D 系点，故 **`T_B_D = T_B_C · T_C_D`**。若切换成对齐到彩色像素的深度，必须按对齐流的几何模型验证，不能再套一遍 `T_C_D`。本项目建议沿用原生深度几何，仅将 RGB 用于标定、核对和可视化。
- P02 使用[原装夹爪标称尺寸](configs/robot/piper_gripper.json)。`T_E_G` 沿末端局部 +Z 平移 0.1425 m，旋转为单位阵。指尖中点 G 随 E 的姿态变化。更换工具时更新工具变换。

### 5.3　留出复核与示教工作区

1. 用留出位姿复核重投影误差和板相对 E 的一致性，装夹异常提示随标定版本保存。
2. 可视化同一场景点云与 TCP，确认抓取中心和轴向正确。保存 `T_B_C、T_C_D、T_B_D、T_E_G`、单位、内参、分辨率、原始样本、标定板尺寸、时间戳和残差。生成 `calibration_id` 绑定每个 episode。
3. 相机或基座移位后重做外参，工具改变后重做 TCP，分辨率、深度设置或流配置变化后重新确认内参与几何。标定版本不匹配时禁止自主执行。

<a id="cloud"></a>

## 6　录制时逐帧完成点云处理

**每个被写入的训练帧都要已经有点云和矢量。** 默认区分 30 Hz 相机采样与 10 Hz 数据集记录。30 Hz 先进入带时间戳的缓存，10 Hz 选取未重复的同一组 RGB-D。每个选中帧必须完整计算并保存。若实验要求保留所有 30 Hz 原始帧，开启全帧模式，矢量也按 30 Hz 生成。先通过 33.3 ms 周期压力测试，再改变数据集 FPS 和训练窗口。任何降采样都写入元数据。

~~~text
同组 RGB-D + 时间匹配的从臂实际状态
    深度原值 × 实际 depth_scale → 去无效点
    → 原生深度内参反投影 → 变到从臂基座
    → 工作区 crop → 8 mm 体素预采样
    → 最远点采样 FPS 2,048 点
    → 每个点减同帧实测 TCP，拼接欧氏模长
    → 几何校验 → 整帧提交给 LeRobotDataset
~~~

### 6.1　时间同步先于做差

- RGB 和深度从同一个 RealSense frameset 一起复制，保留各自帧号和设备时间。不要先独立取一张 RGB、稍后取一张深度再假定匹配。本地 [RealSense 驱动](lerobot-main/src/lerobot/cameras/realsense/camera_realsense.py) 的两个 latest 读取接口各自上锁，返回数组。需要在采集线程增加一次取整组的接口，同时保留源时间和主机接收时间。
- 以深度帧曝光时间为参考，把相机硬件时钟、CAN 接收时钟映射到同一主机单调时基，估计初始偏移和漂移。记录原始时间、映射时间、接收时间和同步残差。不能直接相减系统时间与单调时间。
- 在时间戳有序缓冲中匹配关节、夹爪和末端。平移线性插值，旋转用四元数 SLERP，关节先按物理范围消除表示跳变。允许有限等待直到有包围曝光时刻的反馈，在线和录制使用同一规则。无有效包围帧时不能无限外推。
- 初始建议同步残差 P95 ≤10 ms，并检查最大值、反馈间隔和时间戳回退。例如 0.2 m/s 下 10 ms 对应 2 mm 的位置误差。若超出任务预算，先排查曝光、USB 缓冲和状态时钟。
- 本地 [DatasetWriter](lerobot-main/src/lerobot/datasets/dataset_writer.py) 按 `frame_index / fps` 生成标准时间戳。源时间另存 int64 纳秒，不能由帧号反推真实时间。

### 6.2　几何约定

1. 读取实测 `depth_scale`，零深度、无穷大和无效像素剔除。使用原生深度相机模型反投影，长度只转换一次，统一为米。[RealSense 官方反投影与 Z16 说明](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)
2. 变换 `p_B = R_B_D · p_D + t_B_D`。在 B 系下定义固定工作区包围盒，初始保留桌面和盒子。将可选自遮挡过滤、体素大小、边界和采样起点版本化。过度过滤可能删掉手指附近的方块。
3. 先裁剪后 FPS。按[真机配置](configs/pointcloud/workspace_real.yaml)在 P02 基座系裁剪，用 8 mm 体素预采样，再用确定性起点和稳定的点序取 2,048 个。记录候选数、有效点数和耗时。有效点不足 2,048 个时先标记无效，不复制上一帧，不用零向量凑满。
4. 由反馈位姿和标称工具偏移 `T_B_E(t) · T_E_G` 计算抓取中心 `e_B(t)`。同一采样索引的第 i 个点满足
   - `v_i = p_B_i − e_B(t)`
   - `d_i = sqrt(vx_i² + vy_i² + vz_i²)`
   - `feature_i = [vx_i, vy_i, vz_i, d_i]`
5. 使用当前执行臂的实测 TCP，禁止将下一帧的动作、主臂位置或相机原点作为参考。举例，点在基座系为 `[0.40, 0.06, 0.20]` m，TCP 为 `[0.32, 0, 0.20]` m，期望特征为 `[0.08, 0.06, 0, 0.10]` m。位移保留长度，不能单位化。
6. 检查形状、有限值、非负距离、`max|d − norm(v)| < 1e-5 m` 和 `max|p − v − e| < 1e-5 m`。这些是浮点计算一致性指标。记录和推理调用同一个仅依赖观测和标定参数的函数。

**处理速度**　先做 6000 帧的 10 Hz 压测，分段记录同步等待、投影、裁剪、FPS、向量计算、持久化的 P50/P95/P99，观察积压和内存。使用有界队列，超过容量或发生缺帧时明确记录失败位置，暂停这段示教并切分或重录。禁止静默压缩时间轴或回填旧动作。原项目 `demo_real_robot_slave.py` 注释里记载的历史动作回跳应加成回归测试。

<a id="data"></a>

## 7　LeRobot 原生数据设计

**一份示教档案，两个训练视图。** V0.1 已用模拟数据验证[字段定义](lerobot-main/src/lerobot/datasets/piper/features.py)。下表说明真机录制时各字段的来源。当前 CAN 和 D435i 分开验过，尚未联合写入正式轨迹。

| 录制字段 | 每帧形状 / 类型 | 硬件来源与笔记本处理 |
|---|---|---|
| `observation.state` | [23] float32 | 从臂反馈。关节角 6（rad）、关节速度 6（rad/s）、TCP xyz 3（m）、Rot6D 6、实测夹爪开度 1（m）、反馈力矩 1（N·m）。速度换算与工具变换需核验 |
| `observation.point_cloud` | [2048,3] float32 | D435i 原生深度经内参反投影，按外参变换到从臂基座系，再裁剪、体素降采样和 FPS 取 2,048 点 |
| `observation.pointcloud_distance` | [2048,4] float32 | 同一组 XYZ 逐点减去同帧从臂实测 TCP 位置，拼接欧氏距离。每行是 dx、dy、dz、d |
| `observation.images.front` | [480,640,3] uint8 | D435i 的 RGB 图像，供复核。与原生深度同组采集 |
| `observation.images.front_depth_z16` | [480,640,1] uint16 | D435i 的无损 Z16 深度原值。保存实际深度比例与内参，模拟数据以 mm 存储 |
| `action_joint` | [7] float32 | 主臂发出的六个关节目标和一个夹爪开度目标，按从臂标定映射并对齐时间 |
| `action_ee` | [10] float32 | 笔记本用同一组目标、从臂正运动学和工具变换计算 TCP 目标位置 3、Rot6D 6，沿用 J7 的开度目标 1 |
| `aux.time_*_ns` | 各 [1] int64 | D435i 的 RGB、深度时间和电脑接收从臂反馈、主臂指令的时间。V0.1 使用模拟时钟，真机统一时基待验 |
| `task_id` | [1] int64 | 取自 [任务配置](configs/tasks.yaml)，跨数据集保持一致。LeRobot 按任务描述在每个数据集内另行生成 `task_index`。策略输入维度保持不变 |
| `frames.parquet` 与 `aux.*` | 逐帧明细与训练辅助量 | 原始表记录点数、同步残差、有效性和异常。导出保留时钟、原始序号、动作来源、年龄、延迟和开度修正 |
| `metadata.json` 与 `meta/piper.json` | 轨迹与数据集清单 | 项目 `task_id`、任务名称和描述、结果、标定 ID、版本、收发计数与切分来源。冻结首批数据时另做文件校验清单 |

- S4 与 [V3 监听字段](lerobot-main/src/lerobot/robots/piper/passive.py)的对应关系为关节角 `0x2A5–0x2A7`、电机速度 `0x251–0x256`、末端位姿 `0x2A2–0x2A4`、夹爪反馈 `0x2A8`。末端位姿需乘工具变换 `T_E_G` 得到实际抓取中心。两种动作使用主臂关节目标 `0x155–0x157` 和夹爪目标 `0x159`。
- V0.1 使用 LeRobot 原生二维数值特征存储点云，三条模拟轨迹覆盖写入、统计、跨 episode 索引和补帧。每帧矢量基于同帧 `state[12:15]` 的 TCP 位置。同帧两个标签共用目标关节和夹爪开度。模拟运动学只验证字段和时序。
- 已核对电机速度换算和夹爪反馈力矩单位。下一阶段确认实际开度、工具变换和跨设备同步。缺少 S4 必要字段时拒绝该帧，不填零、不退回其他状态维度。
- [深度视频实现](lerobot-main/docs/source/video_encoding_parameters.mdx) 会先量化到 12 bit。研究基准优先保留原始 16 bit 深度，可使用独立无损 PNG 序列或分块数组并绑定帧索引。编码器的无损模式只保证量化后的码值。每个 episode 关闭前核验原始帧文件齐全且可读。
- 10 Hz 时仅原始深度约 22.12 GB/小时，两个 float32 点云字段合计约 2.06 GB/小时，另加 RGB、索引及备份。先录 60 秒实测压缩率。笔记本完成归档后，转移训练子集与校验清单，训练机无需访问相机文件或 SDK。
- 采集原始主臂控制帧和高频从臂反馈可另存为只读审计日志。缺帧时不得用旧槽位内容填充。保留所有失败记录以便分析，先用成功示教训练，按完整 episode 和场景组划分训练、验证与测试。
- 保存时以独立的临时 episode 写入，全部字段与原始深度索引都通过校验后标为完整。使用 [PiperTrainingView](lerobot-main/src/lerobot/datasets/piper/action_selector.py) 分别选择一列作为标准 `action`，并映射匹配的掩码、列名和统计量。两个视图复用录制时的点云，禁止重新随机采样。没有 `LeRobot → Zarr → 旧训练程序` 这一必经流程。

<a id="policy"></a>

## 8　将 FlowDP3 迁入 LeRobot

下方目录和接口表描述完整目标。V0.1 已在 `lerobot-main/src/lerobot/` 下接入编解码前处理、配置和观测编码，训练与采样接口会显式报错。保留原始策略工程用于对照，迁入后不依赖绝对路径和运行时 `PYTHONPATH`。以 [LeRobot 自定义策略文档](https://huggingface.co/docs/lerobot/main/en/bring_your_own_policies) 与本地 [PreTrainedPolicy](lerobot-main/src/lerobot/policies/pretrained.py) 的签名为准。

~~~text
lerobot-main/src/lerobot/
  common/piper.py              固定 S4 与同源双标签
  datasets/piper/              模拟录制、数据特征、训练视图
  robots/piper/                配置、模拟采样，后续接入 SDK
  cameras/realsense/           增加同步 RGB-D 快照，保留现有接口
  processor/piper_geometry/    反投影、外参、裁剪、FPS、相对矢量
  policies/flowdp3/
    configuration_flowdp3.py   FlowDP3Config 与时间窗口
    modeling_flowdp3.py        FlowDP3Policy 与网络主体
    processor_flowdp3.py       特征筛选、归一化和动作解码
    vision/                    点云输入适配、MLP、PointNet++、末端关系编码器
    modules/                   ConditionalUnet1D、时间嵌入、几何运算、求解器
  scripts/                     监视、标定、被动录制、离线评估、真机运行
tests/test_piper.py            框架注册、模拟采样、数据回读、编码器与窗口测试
~~~

**移植范围**　从 `3D-flow-matching-master/3D-Diffusion-Policy/diffusion_policy_3d` 保留 `policy/flow_dp3.py`、`model/vision/pointcloud_encoder_factory.py`、末端关系编码器、状态 MLP、时间网络、consistency 损失及采样算法。原 `MetaworldDataset` 强制读取两路图像与显著图，真机策略不依赖它。避免导入整个仿真环境或把旧训练入口作为子进程启动。

| LeRobot 接口 | 要验证的行为 |
|---|---|
| `FlowDP3Config(PreTrainedConfig)` | 注册 `flowdp3`，验证 state、点云和 7D / 10D 动作维度，定义优化器、调度器及时间索引 |
| `FlowDP3Policy(PreTrainedPolicy)` | `forward` 返回 loss 和可日志化数值，`get_optim_params` 返回训练参数。保留原求解器参数和 EMA 更新语义 |
| `predict_action_chunk` | 使用以当前帧为终点的观测窗口产生完整的 16 步预测，Sync 与评估取 `[:, :8]`，RTC 保留 16 步并按时隙衔接 |
| `select_action / reset` | Sync 每次取一个目标，连续有效时用完 8 步再重算。RTC 由后台线程提前补充队列。开始新 episode、重连、故障及模式切换时清空历史和旧动作 |
| `processor_flowdp3` | 实现 `make_flowdp3_pre_post_processors`，显式按键选择。训练与推理用同一套状态统计及几何预处理 |
| 工厂、训练及导出 | 检查 `policies/__init__.py`、`policies/factory.py`、配置注册及 CLI 的发现路径。目标是 `lerobot-train --policy.type=flowdp3` 可构造模型，并能从本地 `pretrained_model` 目录恢复 |

### 8.1　窗口和几何规范

- 新训练默认观测索引 `[-1,0]`，保留单帧权重的 `[0]`。动作索引始终为 `[0,…,15]`。J7-REL 以当前帧的原始关节角为基准。训练窗口不能跨缺帧或轨迹边界。采样步长为 s 时，双帧观测在源数据中的偏移为 `[-s,0]`，动作偏移为 `[0,s,…,15s]`。
- 设 T 为观测帧数。状态为 `[B,T,23]`，B/D 组点云为 `[B,T,2048,4]`，A/C 组为 `[B,T,2048,3]`。两帧共用编码器，每帧点云和状态各 64 维，按时间拼接。双帧观测共 256 维，与时间嵌入组成 384 维 FiLM 条件。

- [特征转换](lerobot-main/src/lerobot/utils/feature_utils.py) 会把一般数值型 `observation.*` 归为 STATE。必须按键对几何设置恒等归一化，禁止套用常规状态归一化。只用训练集拟合关节、TCP、夹爪和动作统计。不要把目标值、质量标志和时间戳泄漏给模型。
- 真机使用 `input_frame=base`、`input_mode=physical`、`length_scale=1.0`、`geometry_backend=torch`。D 组采用 `ee_vector_distance + ee_relation_pointnetpp`、`explicit_anchor + dual`。不重复施加 MetaWorld topview 旋转。用实测点云统计两层邻域的有效邻居数，显式确定并冻结 `radius1/2`，不照搬仿真半径。
- 保留 A/B/C/D 对照。A 是 XYZ＋普通 PointNet++，B 是距离矢量＋普通 PointNet++，C 是 XYZ＋自研编码器，D 是距离矢量＋自研编码器。先固定 D 组比较控制方式，之后固定控制方式比较编码器。
- 旧 `train.py` 将验证关闭，缺少环境 runner 时将负训练损失写为 `test_mean_score`。真机按独立验证集评估和挑选模型，训练时禁止自动连接机械臂。记录普通权重和 EMA 权重，发布推理工件时标明选用哪一份。

### 8.2　回归测试

同一段小样本、同一初始化、相同预生成噪声、时间步和掩码下，先对比旧实现与移植实现的编码特征、未填充窗口的损失、梯度和预测动作。优先在 CPU 对齐模型逻辑，再在 AMD 做至少一次优化器更新、保存、恢复及继续训练。原 MetaWorld 例子使用 9 维状态和 4 维动作，不能把现有仿真 checkpoint 当成 7D 或 10D 真机策略。

### 8.3　开发完成后的训练入口示例

D18 的目标是在 AMD 主机用相同 seed 各跑 20 步。V0.1 已注册 `flowdp3`，实际字段为 `action_key`。先在训练入口接入 `PiperTrainingView`，把 `view.meta` 和 `view.stats` 交给策略工厂和处理器。待损失、优化器、求解器及导出回归通过后，再使用下面的目标命令。当前可运行的检查见 [introduce.md](introduce.md)。

~~~bash
for key in action_joint action_ee
do
  lerobot-train \
    --policy.type=flowdp3 --policy.action_key="$key" --policy.device=cuda \
    --dataset.repo_id="songling/pick_place" \
    --dataset.root="$PWD/data/pick_place" \
    --policy.push_to_hub=false --save_checkpoint_to_hub=false \
    --batch_size=1 --steps=20 --save_freq=20 --seed=42 \
    --output_dir="$PWD/outputs/smoke_${key}"
done
~~~

录制配置也显式关闭 `dataset.push_to_hub`。本地策略与录制配置中有默认开启 Hub 上传的选项，个人 GitHub 仓库与 Hugging Face Hub 是两个独立的发布目标。先检查本地训练和离线回放，未授权不上传轨迹、权重或实验日志。

<a id="control"></a>

## 9　同一批示教训练两种控制策略

**控制器只在自主执行或获准的实机回放时下发命令。** 录制阶段就要保留能生成两套监督信号的原始数据。在训练之前选定动作空间，分别训练两个策略，不能只在同一个 checkpoint 上换 SDK 函数。

| 维度 | J7 关节位置 | E10 末端绝对位姿 |
|---|---|---|
| 目标 | `q1…q6, gripper` | `x,y,z,Rot6D(6),gripper` |
| 标签 | 同一时刻的主臂关节命令，按从臂标定映射 | 对左侧同一组目标做从臂 FK，再乘 `T_E_G` |
| 夹爪 | 连续目标开度 m | 完全相同的目标开度 m |
| 推理执行 | `JointCtrl` 和 `GripperCtrl` | Rot6D 转合法旋转，反算 E 位姿，经 `EndPoseCtrl` 和 `GripperCtrl` |
| 独有检查 | 关节范围、连续性、速度、经 FK 预测的 TCP 路径 | 旋转退化、解的连续性、可达性、奇异区及关节跳变 |

1. 时间基准取第 k 帧实测状态与图像的同步时间 `t_k`。首选第 k 个控制槽位中从 `t_k` 起出现的第一组完整、有效的主臂目标，保留实际时间差并设定最大容许时延，超限剔除。两种动作标签共用该目标和时间戳，禁止额外重复提前一帧。
2. 按 [leader.md](leader.md) 保留停发时的原始观测。默认导出 `v1_observed`，未解决的空档切断训练窗口。独立验证保持条件后，才允许单独生成 `v2_repaired`。保持时使用本片段最近一组高频 P01 目标及真实时间，保留原缺失原因。P02 实测状态只作观测和复核。
3. Rot6D 沿用旧工程 `diffusion_policy/common/rotation_util.py` 的前两列依次拼接，恢复时正交化并检查右手性。TCP 目标到控制器参考系用 `T_B_E = T_B_G · inverse(T_E_G)`。用已知姿态验证欧拉角顺序、正负方向、单位及跨 ±180° 连续性。变换和 SDK 单位换算各执行一次。
4. 原始数据集同时保留 `action_joint [7]` 和 `action_ee [10]`。读取时只把选定列作为 LeRobot 标准 `action`。两个视图采用相同 episode、相同时间索引和采样点，动作统计量分别计算。

5. 两组匹配示教数量、训练更新数、随机种子、相机配置、夹爪目标、模型规模和计算预算。共同指标为成功率、干预率、任务时间、TCP 路径长度、末端位置误差和旋转测地角。把 J7 预测经 FK 转到 TCP 后再比较。两种动作空间的原始 MSE 不可直接比较。

<a id="deploy"></a>

## 10　跨机交接和真机验收

### 10.1　每次传输带一份清单

| 方向 | 内容 | 收到后验证 |
|---|---|---|
| 笔记本 → AMD | 两个 LeRobot 数值训练视图、任务、划分、标定和预处理版本、数据摘要、Git SHA、SHA-256 | 核对文件散列，随机复核 3 条轨迹的首中末帧，按索引确认相同点云和动作来源 |
| AMD → 笔记本 | 每个模型独立的 `pretrained_model` 目录，包含 safetensors、配置、预处理器、后处理器、归一化统计、动作模式、EMA 标志、代码与标定版本、固定测试输入和预期输出 | 先加载到 CPU，再移至 CUDA。严格比较键和形状，错误版本拒绝启动。优化器和训练状态留在训练机 |

- 使用相同测试 batch、**预先保存的初始噪声与每步随机输入**测试 CPU、ROCm、CUDA。只设相同随机种子无法保证不同 GPU 产生相同随机序列。排除随机 FPS 起点和并列点排序差异。先比较几何、状态、编码和单步预测，再比较完整动作序列。
- 初始 FP32 目标可用单步输出绝对误差 1e-5、相对误差 1e-4 做排查起点，记录各层实际偏差。最终用反归一化的关节、TCP 和夹爪物理误差评估，不能靠宽松数值阈值放行。
- 旧数据若只有视频、关节或末端状态，没有同步深度和标定，适合回归测试状态与动作，不能当作具有真实几何的训练集。

### 10.2　上机顺序

1. **离线回放**　不连接机械臂，对独立轨迹输出预测、FK 后的 TCP 路径、动作分量和误差。检查偏移一帧、姿态翻转、单位放大和开合颠倒。
2. **在线只预测**　执行通道保持断开。按权重要求读取最近连续有效的观测，生成 16 步候选，记录采集、等待、点云处理、网络、动作检查以及整体从曝光到就绪的 P50/P95/P99。10 Hz 首轮工程目标为 P95 <100 ms。到期结果一律丢弃，不能追发积压动作。若超时，先优化采样和数据通路，再重新评估 Hz 与窗口。
3. **执行前验证**　主臂已退出控制，确认从臂控制模式与对应固件要求匹配。不同控制模式切换单独安排，禁止启动、连接、异常重连时自动复位或回零。按现场安全要求核验物理急停、工作空间和固定夹具。人员远离执行范围，软件限制不能替代急停及现场安全措施。[松灵 PiPER 快速手册](https://new.agilex.ai/raw/upload/20241017/%EF%BC%88%E5%B7%B2%E5%8E%8B%E7%BC%A9%EF%BC%89%E6%AD%A3-PiPER%E4%BD%BF%E7%94%A8%E6%89%8B%E5%86%8C_%E4%B8%AD%E6%96%87%E7%89%880925_52071.pdf)
4. **单独获准后才做实机动作**　从接近当前位姿的低速、小范围、空载测试开始，验证两种动作解码和夹爪，再进行受控抓取。首轮每次只采纳 1 个未过期动作，确认闭环后尝试 2 步重规划。10 Hz 是策略决策频率，底层发送节奏以配套固件和驱动验证为准。
5. **故障处理**　独立检查反馈新鲜度、无效点云、NaN/Inf、初始目标偏差、关节约束、速率、路径与桌面/夹具碰撞、主臂命令重现、控制权冲突。异常时丢弃候选、清空队列、进入经过实机验证的安全保持或停机流程。停止发包不一定停止在途运动，不能自动失能造成掉落。必须人工核对后恢复。

### 10.3　记录实验结果

先用 5～10 条做全流程验证，30～50 条做初步训练，再依任务覆盖增至 100～200 条。每种控制方式先做 10 次受控试验。正式实验建议同一批至少 30 个初始布局，按布局配对、随机交错执行，记录所有尝试，包括干预和失败。建议成功定义为方块完全放入盒中，松爪后稳定保持 2 秒且无人工干预。

| 日期 / 模型 | 视图 | 布局数 | 成功 / 总次数 | 干预 | 耗时中位数 | 延迟 P95 | 主要失败原因 |
|---|---|---:|---|---:|---|---|---|
| | J7 | | | | | | |
| | E10 | | | | | | |

<a id="repo"></a>

## 11　整理成自己的 GitHub 工程

外层仓库为 `big0egg/songling`。本次只整理本地工作区，保留原仓库历史和远端设置。

- [x] 分开[环境配置](README.md)、[项目运行](introduce.md)和本计划手册。保留[第三方来源与许可](THIRD_PARTY_NOTICES.md)。
- [x] 保留整个 `lerobot-main/` 目录。沿用已有 Git 忽略规则，上游工作流与 LFS 测试样本仍在本机。
- [x] 确认 Conda 独立运行后移除旧 `.venv`、旧 CPU 约束和根目录测试缓存。核对原项目的文件散列后，移除本仓库内两份重复旧脚本。
- [x] 标定板只保留 `calibration/charuco_a1/` 一套，校验 7 个文件，打印与标定说明见第 4、5 节。
- [ ] 发布前复核本次变更和敏感信息，确认后再提交和推送。

## 12　第一轮完成的判定

- [ ] 两台电脑运行同一个 LeRobot 提交，AMD 正常训练，NVIDIA 可离线加载两种模型。
- [ ] 主从录制电脑 TX 增量为零，完整 episode 每帧都有 RGB-D、从臂状态、动作来源和 2048 × 4 末端矢量。
- [ ] 标定有独立验证点，训练与部署共用坐标、单位、采样、动作约定和归一化配置。
- [ ] 两种策略通过离线和只预测验证，启动运动需要独立确认，异常后不会自动继续。
- [ ] 结果表可追溯到轨迹、模型、软硬件和标定版本。后续用户拿到 GitHub 仓库即可按照说明复现实验。
