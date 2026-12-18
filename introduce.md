# PiPER × FlowDP3 使用说明

<a id="v03"></a>
<a id="passive"></a>

## 1. 数据集录制

在 `/home/mecx/songling` 运行。P01 由人示教，P02 跟随执行。电脑通过 `can0` 硬件静默监听，只接收数据。录制程序不会自动启停接口。

### 录制前检查并开启 can0

正式示教和诊断试采都需要先检查接口。重启电脑或重新插拔 USB-CAN 后也要重新检查。

```bash
ip -details -statistics link show dev can0
```

如果首行尖括号内有 `UP`，且下方显示 `can <LISTEN-ONLY> state ERROR-ACTIVE` 和 `bitrate 1000000`，可直接录制。仅在 `ctrlmode_supported` 中看到 `LISTEN-ONLY` 表示设备支持该模式，仍需确认实际模式。

如果显示 `DOWN` / `STOPPED`，运行以下命令。配置成功后才会开启接口，最后一行用于复查。

```bash
sudo ip link set dev can0 type can bitrate 1000000 listen-only on &&
  sudo ip link set dev can0 up &&
  ip -details -statistics link show dev can0
```

如果录制时报 `requires an already UP, error-active, 1 Mbit/s LISTEN-ONLY CAN interface`，请重新核对以上四项。若接口已开启但模式或速率不符，先确认没有其他程序使用它，再执行 `sudo ip link set dev can0 down`，然后按上面的命令重新配置。

### 按任务录制

在 [configs/tasks.yaml](configs/tasks.yaml) 中统一维护任务编号、短名称、任务描述和共用录制参数。改变物体的初始摆放时沿用同一个任务编号。新增任务时使用新编号，保留已有编号和名称。

| `task_id` | 任务 | 原始轨迹目录 |
|---:|---|---|
| 0 | 将方块放入盒中 | `data/runs/task_000_pick_place/` |
| 1 | 将一个方块堆到另一个上面 | `data/runs/task_001_stack_blocks/` |
| 2 | 打开抽屉 | `data/runs/task_002_open_drawer/` |

**正式示教**默认使用 `data/runs/v03/workspace.json`。原装夹爪的两指尖中点 G 沿末端局部 +Z 偏移 142.5 mm，取自装配图标称尺寸。录制方块放盒任务时运行以下命令。

```bash
python -m lerobot.scripts.piper_record --live --task_id 0
```

每个任务单独从 `episode_000001` 开始编号，重启后从现有最大编号继续。失败、重录和中断的目录也保留。可加 `--slots 300` 限制为约 30 秒。

**诊断试采**默认使用 `data/runs/v03/diagnostic_2048.json`，保存在对应任务的 `diagnostic/` 子目录，单独编号，仅供回读。

```bash
python -m lerobot.scripts.piper_record --live --task_id 0 --diagnostic --slots 300
```

| 时机 | 按键与操作 |
|---|---|
| 预览时 | 按空格开始，看到“录制”后再示教 |
| 录制中 | 空格停止。P 暂停或恢复画面，数据继续写入 |
| 停止后 | S 保存成功轨迹，F 记录失败原因，R 保留本次并重录 |
| 退出 | Q 退出，未确认的片段标为中断 |

D435i 以 30 Hz 采集 RGB 和深度，按 10 Hz 保存。每帧以深度时间对齐 P02 反馈，得到 23 维状态。将原生深度反投影到 P02 基座系，在 X [0.03, 0.65]、Y [−0.35, 0.30]、Z [−0.02, 0.35] m 内裁剪，做 8 mm 体素降采样，再用最远点采样（FPS）取 2,048 点。保存 `[2048,3]` XYZ，每个点减去同帧抓取中心并附上距离，生成 `[2048,4]` 矢量点云。诊断模式使用控制器末端作参考。

录制使用工作区 JSON 的 `crop` 参数，必要时用 `--workspace` 指定其他文件。回读时按各自存档核验。若出现 `queue_full`，该帧未写入，需要检查录制负载并重录。

### 录制结束后关闭 can0

连续录制多条轨迹时保持接口开启。全部录完后按 Q 退出，等程序完成写盘并返回终端，再关闭接口。离线回读和导出无需开启 CAN。

```bash
sudo ip link set dev can0 down
```

### 回读与导出

第一条命令回读任务 0 下已结束的轨迹，检查 `observations`、`sources` 和拒绝原因。第二条命令只选择成功的正式示教，导出到 `data/datasets/task_000_pick_place/`。同一批必须使用相同任务和标定版本。程序不会覆盖已有数据集，重新导出时可在 `--export` 后指定新目录。

```bash
python -m lerobot.scripts.piper_replay --task_id 0
python -m lerobot.scripts.piper_replay --task_id 0 --export
```

回读一条轨迹、诊断试采或旧版存档时，用 `--episodes` 指定实际目录。需要查看点云时，在命令末尾加 `--frame 48 --plot data/runs/frame48.png`。也可在 `--episodes` 后列出多条成功轨迹，追加 `--export 新目录` 导出选中的数据。

```bash
python -m lerobot.scripts.piper_replay --episodes data/runs/task_000_pick_place/episode_000001
```

每个采样区间取第一组有效 P01 目标。主臂停发时仍保存观测，默认在缺失处切分训练轨迹。两臂开度在 [−1.00, 0] mm 内归零，保留原始值。两种动作共用同一组目标和修正后的目标开度。

## 2. 训练

**离线训练入口为 [scripts/train_flowdp3.py](scripts/train_flowdp3.py)。** 在训练机仓库根目录操作。两个动作空间使用同一份导出数据，各自训练和保存。

| 策略 | 训练标签 | 每步预测内容 |
|---|---|---|
| J7 | `action_joint` | 6 个关节目标角度和夹爪开度 |
| E10 | `action_ee` | 抓取中心位置 3 维、旋转 6 维和夹爪开度 |

用 `PiperTrainingView.from_task_id(0, config)` 读取任务 0 的默认导出目录。项目 `task_id` 随数据保存，LeRobot 根据任务描述在每份数据集内分配 `task_index`。单独导出任务 1 时，`task_id=1`、`task_index=0`。二者都不进入策略观测。

每个任务按完整示教轨迹划分训练集、验证集。同一条示教切出的片段放在同一组。每次输入最近两帧 `observation.state` 和 `observation.pointcloud_distance`，监督窗口为 16 步。每组只选对应的动作列，归一化统计只用训练集计算。

### 训练机准备与数据导出

本机已在项目内建立独立的 Python 3.12 环境。先从仓库根目录激活并核验后端。ROCm 构建在 PyTorch 中使用 `cuda` 设备名。

```bash
source .venv-rocm/bin/activate
export HF_HOME="$PWD/outputs/hf-cache" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python scripts/check_backend.py --backend rocm
```

**同一批示教只需导出一次，J7 和 E10 共用导出结果。** 下面的命令从 `data/task_000_pick_place/` 读取任务 0 的成功示教，转换为训练入口使用的 LeRobot v3 数据集，保存在 `data/datasets/task_000_pick_place/`。这里的 `--root data` 指原始任务目录的上一级。

导出时会回放 CAN 日志，核验标定、深度图和点云，生成 `action_joint` 和 `action_ee` 两列动作标签，并在缺失动作处切分连续片段。默认版本为 `v1_observed`。原始录制保持不变。若本批数据已有 `data/datasets/task_000_pick_place/meta/piper.json`，直接跳到训练，重复导出到已有目录会报错。

```bash
python -m lerobot.scripts.piper_replay --task_id 0 --root data --export
```

追加示教后，使用新的导出目录，例如 `--export data/datasets_v2/task_000_pick_place`，训练时传 `--datasets-root data/datasets_v2`。默认留出 `episode_000002`，可用 `--val-recordings episode_000002 episode_000005` 显式选择。每侧至少需要一个连续 16 帧窗口。当前两条示教导出 755 帧，7 个片段，训练和验证分别有 436、264 个完整窗口。

### 短训练与可视化

[短测配置](configs/train/pick_place.yaml)使用 D 组、2048 点、两层半径 0.04 / 0.14 m。两次速度预测共享权重并参与反传，损失为分段终点误差加 1e-5 倍的速度一致性误差。采样沿用原配置的零随机扩散系数和 10 步求解。

**默认使用参考项目的完整网络。** FiLM U-Net 三个阶段的通道数为 `[512, 1024, 2048]`，直接运行下方命令即可。`--full-size` 仍可显式指定这一宽度。此前使用 `[64, 128, 256]` 的短测权重只适用于对应的小网络，不能在完整网络上直接续训。

训练和验证默认每批使用 **80 个窗口**。可省略 `--batch-size 80`，也可以用 `--batch-size` 指定其他大小。以下三种方式任选一种。在线模式需要先登录 W&B。

#### 单独训练 J7（关节空间）

```bash
python scripts/train_flowdp3.py --task-id 0 --action-key action_joint \
  --device cuda --steps 20 --batch-size 80 --seed 42 --wandb-mode online
```

#### 单独训练 E10（末端空间）

```bash
python scripts/train_flowdp3.py --task-id 0 --action-key action_ee \
  --device cuda --steps 20 --batch-size 80 --seed 42 --wandb-mode online
```

#### 依次训练 J7 和 E10

下面的循环先运行 J7，再运行 E10。每个模型各训练 20 步，分别保存权重并创建独立的 W&B 运行记录。

```bash
for key in action_joint action_ee
do
  python scripts/train_flowdp3.py --task-id 0 --action-key "$key" \
    --device cuda --steps 20 --batch-size 80 --seed 42 --wandb-mode online
done
```

### W&B、输出目录与断点恢复

需要代理时将 `WANDB_HTTP_PROXY`、`WANDB_HTTPS_PROXY` 分别设为训练终端使用的 HTTP、HTTPS 代理。项目名为 `songling-flowdp3`，记录配置、训练指标、验证误差和动作对照图。原始文件和模型保留在本地。省略模式时默认 `offline`，完全关闭 W&B 用 `--wandb-mode disabled`。CPU 调试可用 `--device cpu --val-windows 8`，默认评估所有验证窗口。

每次自动生成独立的 `outputs/` 子目录。`metrics.jsonl` 保存逐步指标，`validation-*.png` 显示预测与目标。`best_ema/` 按同一动作空间的验证集 8 步归一化 MSE 选择，包含权重、配置和处理器。`latest.pt` 在验证、保存间隔和结束时更新，包含普通权重、EMA、优化器、统计量和随机状态。续训时保持总步数、模型、数据划分和日志模式一致。

```bash
# 在一个尚未使用的目录测试中断和恢复
python scripts/train_flowdp3.py --steps 3 --stop-after 2 --output outputs/resume-demo --val-windows 4 --wandb-mode disabled
python scripts/train_flowdp3.py --steps 3 --resume --output outputs/resume-demo --val-windows 4 --wandb-mode disabled
python scripts/eval_flowdp3.py outputs/resume-demo/latest.pt --device cuda
```

## 3. 推理

**第一版支持 P02 实时只预测。** [运行配置](configs/inference/piper_flowdp3.yaml)使用 LeRobot 的 `lerobot-rollout`、同步引擎和 [PiPER 只预测策略](lerobot-main/src/lerobot/rollout/strategies/piper_shadow.py)。相机与 CAN 只提供观测。程序不发动作、不使能、不自动回零，退出时释放设备并核对 CAN 收发计数。当前短训权重只用于联调。

### 单臂 P02 启动

仅在电脑与 **P02 单臂** 独立相连、确认没有其它控制程序时使用。先检查接口状态。普通模式允许控制器在总线上确认接收，应用层只运行接收程序。单臂只听时现场曾只收到重复的 `0x1C1`。关于确认位的区别，见 [CAN 只听模式说明](https://onlinedocs.microchip.com/oxy/GUID-E48B4A26-F201-4F0A-BCBA-16461582816A-en-US-4/GUID-155CE676-0DE6-40B0-971E-3D49FBFF13DC.html)。

```bash
conda activate lerobot-cuda
cd /home/mecx/songling
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
ip -details -statistics link show dev can0
```

仅当接口处于 `DOWN` 时执行以下初始化。已开启的接口应为 1 Mbit/s、`ERROR-ACTIVE`、普通模式。仅出现在 `ctrlmode_supported` 里的功能表示支持能力。

```bash
sudo ip link set dev can0 type can bitrate 1000000 listen-only off &&
  sudo ip link set dev can0 up &&
  ip -details -statistics link show dev can0
```

推理启动前读取 `data/inference/p02_protection.json`。本机已保存 2026-12-18 的 P02 回读结果。该文件只记录查询时的设置，不随 Git 分发。首次使用、换臂或更改控制器参数后，确认单独接入本项目的 P02（固件 S-V1.8-8）、机械臂空闲且没有其他控制程序，再单独运行下面的查询。双臂示教时不要运行查询。

```bash
python -m lerobot.scripts.piper_read_protection --interface can0 --isolated-p02
```

查询程序只发送 6 帧 `0x472` 和 1 帧 `0x477`，核对反馈、总线计数和参数，既不使能也不写入控制器。查询报错时不要继续使用旧文件。普通推理只读取本地文件，不发送查询。快照缺失、原始回复和参数不符、速度上限无效或任一关节碰撞保护关闭时，程序拒绝启动。若指定其他文件，使用 `--robot.protection_snapshot=路径`。

启动四画面预览，运行 60 秒。省略 `--duration=60` 则持续运行，按 Q、Esc、关闭窗口或 Ctrl+C 结束。左右方向键旋转下方两幅图。

```bash
lerobot-rollout --config_path=configs/inference/piper_flowdp3.yaml \
    --robot.single_arm=true --duration=60
```

测试结束后，若本次由你开启接口且已无程序使用，执行 `sudo ip link set dev can0 down`。程序本身不更改 CAN 模式。单臂选项仅用于上述独立接线。如果收到主臂目标、TX 计数变化、链路错误或反馈中断，当前测试将中止。

### 双臂示教时旁路预测

切换接线前结束单臂测试。双臂按第 1 节开启 **硬件只听**，省略 `--robot.single_arm=true`，运行 `lerobot-rollout --config_path=configs/inference/piper_flowdp3.yaml`。使用同一个 Conda 环境、工作目录和 `PYTHONPATH`。相机被占用时先退出录制或预览程序。P01 目标不作为模型输入。

### 动作队列和四项保护

沿用 LeRobot 的同步引擎和 Diffusion 策略的动作队列机制。FlowDP3 一次生成 16 步，保留 `[1:9]`。观测每 100 ms 更新一次，每次从队列取一个目标。连续有效时，8 步用完才重新推理，动作时隙为 10 Hz，网络约为 1.25 Hz。跳帧、缺失有效观测或动作过期会清空队列。下一次预测使用最新相邻双帧。没有额外的相邻动作平滑或连续性检查。

本机 [V3 限位检查](lerobot-main/src/lerobot/robots/piper/protection.py) 使用 `piper_sdk 0.7.0a1`。只预测进程在无 CAN 连接的 SDK 实例中打开关节和夹爪限位，保留原始传感器反馈。速度和碰撞等级来自 P02 参数快照。这些设置只反映本机本次回读，其他进程有各自的 SDK 设置。

| 项目 | P02 实测或软件设置 | 触发时的处理 |
| --- | --- | --- |
| 关节角 | 控制器 J1 至 J6 的范围依次为 ±150°、0～180°、−170～0°、±100°、±70°、±180°。与 SDK 限位取交集后依次为 ±149.995°、0～179.909°、−169.997～0°、±99.981°、±69.901°、±120° | SDK 将越界值截到边界。程序记录限幅结果，拦截原动作。J5 的 70° 会限到 69.901° |
| 夹爪宽度 | SDK 宽度模式 0～70 mm | 负值限到 0，70.98 mm 限到 70 mm。越界动作被拦截。限幅不能修正反馈零偏或保证实际开口 |
| 关节速度 | 6 轴各 3.00 rad/s | 用限幅后目标与当前实测角度之差的绝对值除以 0.1 s，逐轴检查所需平均速度。同时检查实测关节速度的绝对值。任一超限即拦截该步 |
| 碰撞保护 | 6 轴均为 3 级。0 为关闭，1～8 为检测等级 | 一旦收到 `0x2A1` 的机械臂状态 `0x07`，退出只预测流程并清空队列。其他非零机械臂状态或错误码也会中止。不自动复位或清错 |

对按时返回的越界动作标记 `blocked`，继续逐步检查剩余预测以便诊断。`candidate` 保存当前原始目标，`limited_action` 保存限幅值，`required_rad_s` 和 `limit_reasons` 记录所需速度与原因。只有 `valid` 才写入非空的 `accepted_action`，所有状态的 `dispatch_allowed` 均为 `false`。程序不发制动或急停指令。控制器实际超速或碰撞时的制动方式及停止距离未经实测，不能由参数回读推断。

2026-12-18 离线对照只检查位置、夹爪和速度，不统计运行时延。

| 输入 | 检查结果 |
| --- | --- |
| `task_000_pick_place` 两段遥操作中可训练且动作和反馈有效的 755 帧 | 709 帧通过，34 帧 J5 超出 SDK 范围，12 帧夹爪超宽，0 帧触发速度检查。J5 最大为 70°，夹爪最大为 70.98 mm |
| 下方两段 GPU 加速单臂静止日志，每 8 个时隙取一组历史预测并按顺序取值 | 900 个候选动作均有至少一个关节的所需平均速度超限。机械臂未跟随目标，结果仅供排查当前短训模型与起始姿态，不能作为闭环拦截率 |

参考松灵官方 [V3 夹爪限位实现](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/interface/piper_interface_v3.py)、[关节限位实现](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/interface/piper_interface_v2.py)、[速度单位及碰撞等级](https://github.com/agilexrobotics/piper_sdk/blob/master/assets/V2/INTERFACE_V2.MD) 和 [V3 状态反馈](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/piper_msgs/msg_v3/feedback/arm_feedback_status.py)。

### 配置、可视化和日志

- `--strategy.visualize=false` 关闭窗口。四画面分别显示 RGB、原始 Z16 伪彩深度、基座系点云和 TCP 矢量点云。绿色为当前 TCP，黄色为历史，蓝色为从当前步开始的剩余预测。当前步被拦截或超时时，剩余轨迹显示为红色。界面标出当前步序号，`queued` 表示本步直接取自队列。
- `--policy.path=.../best_ema` 更换模型。保留上一级的 `run.json` 和同目录下的预处理、后处理及统计量。当前支持 FlowDP3 J7、23 维状态和 2048×4 矢量点云。启动会核对任务、标定、点数、动作顺序、权重与归一化参数。更换任务时同时设置 `--strategy.task_id`。
- 现有 `Sampler` 从 30 Hz RGB-D 中选择 10 Hz 时隙，使用原有 P02 插值和点云算法。采集线程先配对相邻的两份有效观测，再交给容量为 1 的待推理队列。慢推理会覆盖未开始的工作，断帧后需重新凑齐相邻双帧。每步为 6 个关节目标角和夹爪宽度，单位 rad、m。
- 使用 CUDA FP32、10 步采样，默认预热 5 次。该显卡上短序列卷积使用原生 CUDA 更快，`--strategy.use_cudnn=true` 可复测 cuDNN。选项只作用于本次推理，浮点运算次序可能导致细微差异。
- 每次在 `data/inference/shadow_日期_时间/` 写入配置、CAN 日志、接收时间和 `predictions.jsonl`。退出时另存 `predictions.parquet`、`summary.json`、`latency.json`、`latency.png` 和 `trajectory.png`。长时间运行需留意日志占用的磁盘空间。
- `slot_hz` 统计动作时隙处理频率，`prediction_hz` 统计网络调用频率。`total_ms` 从当前深度源时间算到该步反归一化、TCP 换算和保护检查完成，不含画面刷新和执行。达到当前帧 100 ms 时限或整组预测中该步的原始截止时间即标为 `expired`。超时优先显示，保留越界原因。
- `network_ms` 由 CUDA Event 测量，已包含在 `engine_ms` 中。复用队列时为空。看新预测的端到端延迟时使用 `summary.json` 的 `refill_total_ms`，避免队列取值稀释网络耗时。统计包括超时样本，剔除预热和无效观测。`on_time_hz` 包含按时被拦截的动作，另查 `status`、`limit_reasons`、`missing_slots` 和 `link.tx_delta`。

### GPU 点云与 FP32 CUDA Graphs

随项目提供的 YAML 默认打开两项优化。命令和单臂接线要求保持不变，仍由 LeRobot 同步引擎触发每次预测。

- `--strategy.gpu_geometry=true` 使用 PyTorch CUDA 做深度投影、裁剪和体素过滤，再由 Triton 完成最远点采样（FPS）。保留光栅顺序中的首点、体素排序和距离并列时的首索引。为了复现原始结果，质心和首点在 CPU 上计算，最终的 TCP 相对向量也沿用 NumPy。录制程序继续使用原有 CPU 实现。
- `--strategy.cuda_graphs=true` 将 FlowDP3 D 的双帧编码和 10 步动作生成捕获为一张图。每次推理复制新的输入和噪声，保留 FP32、原有归一化及有限值和距离检查。检查在图外执行。预热和图捕获不计入稳态延迟。
- 加速资源在连接硬件前初始化。Triton 缺失或内核初始化失败时可以回到 CPU，图捕获不可用时可以回到普通推理。检查启动日志和 `metadata.json` 中的 `gpu_geometry`、`cuda_graphs` 确认实际启用情况。体素候选点超过 8192 时仅 FPS 回到 CPU，日志标记为 `cuda_cpu_fps`，不会截断候选点。各路径使用次数见 `summary.json` 的 `geometry_backends`。

在同一台单臂机器复测旧路径时使用以下命令。也可以只指定其中一个开关，分别测量两项优化。

```bash
lerobot-rollout --config_path=configs/inference/piper_flowdp3.yaml \
    --robot.single_arm=true --duration=60 \
    --strategy.gpu_geometry=false --strategy.cuda_graphs=false
```

### 2026-12-18 单臂实测（接入动作队列和保护检查前）

使用 P02、D435i、RTX 4060 Laptop GPU 和 PyTorch 2.9.1+cu128，加载 `outputs/pick_place-D-J7-b80-inference/best_ema`。各组使用 FP32 和 10 步采样。表中延迟单位为 ms，最后一列对应本机 `data/inference/` 下的目录。

| 配置 | 预测数 | 预测 Hz | 缺失时隙 | 网络 P95 | 端到端 P50 | 端到端 P95 | 端到端 P99 | 本机记录 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 四画面，开启 cuDNN，22 秒 | 114 | 5.15 | 106 | 184.93 | 318.57 | 336.92 | 345.87 | `shadow_20261218_180525_997380` |
| 四画面，原版，60 秒 | 599 | 10.00 | 0 | 66.58 | 121.44 | 128.75 | 138.30 | `shadow_20261218_180947_628378` |
| 无界面，原版，30 秒 | 300 | 9.99 | 0 | 61.92 | 119.01 | 123.67 | 127.47 | `shadow_20261218_181054_906588` |
| 四画面，GPU 点云和 CUDA Graphs，60 秒 | 600 | 10.00 | 0 | 52.77 | 90.04 | 92.52 | 93.48 | `shadow_20261218_182618_681843` |
| 无界面，GPU 点云和 CUDA Graphs，30 秒 | 300 | 10.00 | 0 | 52.50 | 88.95 | 92.43 | 93.83 | `shadow_20261218_182726_387902` |

原版关闭 cuDNN 后维持了约 10 Hz 的吞吐率，899 次预测均超过 100 ms 时限。四画面下，从深度源时间到主机接收帧的中位耗时为 31.18 ms，点云处理为 25.97 ms，网络为 61.54 ms。

**启用两项优化后，900 次预测全部在 100 ms 内完成。** 四画面下，相机接收、点云和网络的中位耗时分别为 32.35、3.01 和 52.39 ms。端到端 P95 降低 28.14%，最大延迟为 95.43 ms。无界面最大延迟为 94.19 ms。两组显存分配峰值均约 1007 MiB，所有帧都使用 GPU 点云路径，相邻时隙间隔均为 100 ms。CAN 发送数据帧、接收错误和接收丢包计数增量均为 0。以上为单次短时测试结果，未计入机械臂执行时间。

离线复核使用 `task_000_pick_place` 两段录制的 836 个有效深度帧。加速路径输出的 XYZ、矢量点云与归档逐值一致，裁剪和体素点数也一致。用第二段录制的 48 组相邻双帧和相同噪声对照，FP32 图重放与原网络的 8×7 个动作值逐值一致。测试仅验证本机所用权重及样本，未验证抓取精度和执行效果。
