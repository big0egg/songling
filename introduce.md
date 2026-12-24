# PiPER × FlowDP3 使用说明

首次使用先按 [README.md](README.md) 安装并验收对应环境。日常按数据流向操作，已有示教的训练机可以直接从[第 2 节](#training)开始。

| 阶段 | 在哪台机器运行 | 操作要点 |
|---|---|---|
| [1. 录制与回读](#v03) | NVIDIA 笔记本 · Conda `lerobot-cuda` | 传输 `data/runs/<任务目录>/`，也可先导出再传输 |
| [2. 导出与训练](#training) | AMD 训练机 · uv `.venv-rocm` | 把同一次训练的 `run.json` 和完整 `best_ema/` 传回笔记本 |
| [3. 推理](#inference) | NVIDIA 笔记本 · Conda `lerobot-cuda` | 先做只预测预览，真机执行另行授权 |

两台机器使用同一版代码。下文的相对路径都以各自的仓库根目录为准。

<a id="v03"></a>
<a id="passive"></a>

## 1. 数据集录制

在 [NVIDIA 笔记本](README.md#cuda)上激活采集环境。P01 由人示教，P02 跟随执行。电脑通过 `can0` 硬件静默监听，只接收数据。录制程序不会自动启停接口。

```bash
cd /home/mecx/songling
conda activate lerobot-cuda
```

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

先回读任务 0 下已结束的轨迹，检查 `observations`、`sources` 和拒绝原因。回读完成后即可把整个 `data/runs/task_000_pick_place/` 复制到[训练机](#transfer)。

```bash
python -m lerobot.scripts.piper_replay --task_id 0
```

**可选，先在笔记本导出。** 如果选择这条路径，运行下面的命令，只传输完整的 `data/datasets/task_000_pick_place/`。同一批示教只需导出一次，训练机可跳过导出。

```bash
python -m lerobot.scripts.piper_replay --task_id 0 --export
```

回读一条轨迹、诊断试采或旧版存档时，用 `--episodes` 指定实际目录。需要查看点云时，在命令末尾加 `--frame 48 --plot data/runs/frame48.png`。也可在 `--episodes` 后列出多条成功轨迹，追加 `--export 新目录` 导出选中的数据。

```bash
python -m lerobot.scripts.piper_replay --episodes data/runs/task_000_pick_place/episode_000001
```

每个采样区间取第一组有效 P01 目标。主臂停发时仍保存观测，默认在缺失处切分训练轨迹。两臂开度在 [−1.00, 0] mm 内归零，保留原始值。两种动作共用同一组目标和修正后的目标开度。

<a id="training"></a>

## 2. 训练

在 **AMD 训练机** 上完成数据准备、训练和评估。首次使用或找不到 `.venv-rocm/bin/activate` 时，先按 [README 的 ROCm 安装与验收步骤](README.md#rocm)创建环境。下列命令都在同一个独立训练终端中执行。

### 训练机准备与数据导出

在新终端中，若 Conda 已自动激活，先用 `conda deactivate` 退出。清除 ROS 等环境注入的路径，再激活项目内的 Python 3.12 环境。若刚在当前终端做完 [ROCm 验收](README.md#check-rocm)，只需执行最后两行 `export`。训练和评估沿用 PyTorch 的设备名 `--device cuda`。

```bash
cd /home/bigegg/songling
unset PYTHONPATH LD_LIBRARY_PATH
source .venv-rocm/bin/activate
export HF_HOME="$PWD/outputs/hf-cache" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
```

<a id="transfer"></a>

#### 从采集机复制数据

以任务 0 为例，按手上的数据选一行。复制完整的 `task_000_pick_place/` 文件夹，保留内部结构。其他任务按[任务表](#按任务录制)替换文件夹名和任务编号。

| 任务文件夹内有什么 | 训练机上复制完成后的路径 | 接下来做什么 |
|---|---|---|
| 原始录制，包含 `episode_000001/metadata.json` 等 | `/home/bigegg/songling/data/runs/task_000_pick_place/` | 执行下方导出命令 |
| 已导出的 LeRobot v3 数据集，包含 `meta/piper.json` 和 `data/` | `/home/bigegg/songling/data/datasets/task_000_pick_place/` | [直接训练](#first-train) |

在训练机上可用 `mkdir -p data/runs data/datasets` 创建上级目录。导出程序会自行创建目标任务目录，目标已存在时会拒绝覆盖。

#### 仅原始录制需要导出

默认从 `data/runs/task_000_pick_place/` 选择成功的正式示教。每次导出的任务和标定版本须一致。离线导出会回放 CAN 日志、核验标定、深度图和点云，在缺失动作处切分片段，生成 `action_joint` 和 `action_ee` 两列标签。原始录制保留不变。

```bash
python -m lerobot.scripts.piper_replay --task_id 0 --export
```

成功后应有 `data/datasets/task_000_pick_place/meta/piper.json`。J7 和 E10 共用这份 `v1_observed` 数据集。注意录制与导出脚本使用 `--task_id`，训练脚本使用 `--task-id`。

- **已有其他存放路径**　`--root` 指原始任务文件夹的上一级。只有数据直接放在 `data/task_000_pick_place/` 时才加 `--root data`。
- **追加示教后重新导出**　将上面命令中的 `--export` 改为 `--export data/datasets_v2/task_000_pick_place`，训练时加 `--datasets-root data/datasets_v2`。这样可保留旧数据集和对应的训练记录。

<a id="first-train"></a>

### 首次短训练与推理权重

[训练入口](scripts/train_flowdp3.py)默认用 `episode_000002` 做验证，其余示教用于训练。请确保导出数据中至少有两条成功示教，且在默认 10 Hz 配置下，训练和验证两侧各有至少一个连续 16 帧的窗口。若默认验证轨迹缺失或太短，可加 `--val-recordings episode_000005` 指定实际可用的示教编号，多个编号用空格分隔。

下面用 [D 组点云编码器](#四组点云消融)和 J7 关节动作训练 20 步，只记录本地指标。输出路径与[第 3 节](#inference)的推理配置一致。该短测用于检查训练和权重加载流程，真机执行前仍需验证策略表现和现场安全条件。

```bash
python scripts/train_flowdp3.py --task-id 0 --ablation D --action-key action_joint \
  --device cuda --steps 20 --batch-size 80 --seed 42 --wandb-mode disabled \
  --output outputs/pick_place-D-J7-single
```

完成后，检查 `outputs/pick_place-D-J7-single/` 下的 `run.json`、`best_ema/` 和 `latest.pt`。重复短测时请换用新的 `--output` 目录。正式训练使用下方的 [25,000 步训练命令](#正式训练与可视化)。

### 动作空间与训练窗口

两个动作空间分别训练、保存权重。下表中的标签来自同一次导出。

| 策略 | 训练标签 | 每步预测内容 |
|---|---|---|
| J7 | `action_joint` | 6 个关节目标角度和夹爪开度 |
| E10 | `action_ee` | 抓取中心位置 3 维、旋转 6 维和夹爪开度 |

用 `PiperTrainingView.from_task_id(0, config)` 读取任务 0 的默认导出目录。项目 `task_id` 随数据保存，LeRobot 根据任务描述在每份数据集内分配 `task_index`。单独导出任务 1 时，`task_id=1`、`task_index=0`。二者都不进入策略观测。

每个任务按完整示教轨迹划分训练集、验证集。同一条示教切出的片段放在同一侧。只输入时刻 `t` 的 `observation.state` 和该帧点云，监督动作从 `t` 到 `t+15`。状态窗口为 `[B,1,23]`，点云为 `[B,1,N,C]`，合并后观测特征为 128 维。评估取预测和标签的前 8 步，首步均为 `t`。每组只选对应的动作列，归一化统计只用训练集计算。点云保持米制。

### 正式训练与可视化

单组训练和批量消融默认**每个模型训练 25,000 步，每 1,000 步验证一次，每 5,000 步保存一次完整断点**。对应参数为 `--steps 25000 --val-every 1000 --save-every 5000`。下方命令沿用这些默认值。

[训练配置](configs/train/pick_place.yaml)为四组共用，使用 2048 点、两层半径 0.04 / 0.14 m。两次速度预测共享权重并参与反传，损失为分段终点误差加 1e-5 倍的速度一致性误差。采样沿用原配置的零随机扩散系数和 10 步求解。

**默认使用参考项目的完整网络。** FiLM U-Net 三个阶段的通道数为 `[512, 1024, 2048]`。`--full-size` 仍可显式指定这一宽度。此前使用 `[64, 128, 256]` 的短测权重只适用于对应的小网络，不能在完整网络上直接续训。

训练和验证默认每批使用 **80 个窗口**。可省略 `--batch-size 80`，也可以用 `--batch-size` 指定其他大小。下面是可选的 W&B 在线训练示例，先用 `wandb login` 登录，再任选一种。如果只需要上面的本地联调结果，可跳过这些示例。

#### 单独训练 J7（关节空间）

```bash
python scripts/train_flowdp3.py --task-id 0 --action-key action_joint \
  --device cuda --batch-size 80 --seed 42 --wandb-mode online
```

#### 单独训练 E10（末端空间）

```bash
python scripts/train_flowdp3.py --task-id 0 --action-key action_ee \
  --device cuda --batch-size 80 --seed 42 --wandb-mode online
```

#### 依次训练 J7 和 E10

下面的循环先运行 J7，再运行 E10。每个模型各训练 25,000 步，分别保存权重并创建独立的 W&B 运行记录。

```bash
for key in action_joint action_ee
do
  python scripts/train_flowdp3.py --task-id 0 --action-key "$key" \
    --device cuda --batch-size 80 --seed 42 --wandb-mode online
done
```

### 四组点云消融

四组共用同一份 `v1_observed` 导出，同一动作空间下使用相同的示教划分、窗口采样、状态网络和 U-Net 初始权重。点云编码器单独初始化，种子记在 `run.json` 的 `encoder_seed`。单组训练默认 D。

| 组别 | 每帧点云 | 编码器 | 编码器参数量 |
|---|---|---|---:|
| A | 基座 XYZ，3 维 | PointNet++ SSG v2 | 164,416 |
| B | 相对 TCP 位移及距离，4 维 | PointNet++ SSG v2 | 164,480 |
| C | 基座 XYZ，3 维 | 自研关系编码器，内部计算到基座原点的距离 | 198,450 |
| D | 相对 TCP 位移及距离，4 维 | 自研末端关系编码器 | 198,450 |

A/C 读取 `observation.point_cloud`。B/D 使用 `observation.pointcloud_distance`，训练前按相同点序核对前三维等于 XYZ 减去同帧未归一化的 `state[12:15]`，第四维等于位移模长。普通编码器在第二层后拼接中心坐标与局部特征，经过 259→256 的全局 MLP，再做最大池化。**单帧版本只接受 `n_obs_steps=1`。** 原有双帧模型的 U-Net 条件层输入宽度从 384 改为 256，四组旧权重和断点都需要重新训练。可直接复用已有的示教和导出的数据集，训练脚本会重算统计量。

以下示例在一张显卡上串行训练 A、B、C，每组 25,000 步，只记录本地指标。要同时重跑基线，两个命令都使用 `--groups A B C D`。E10 改用 `--action-key action_ee` 和 `E10` 目录。

```bash
python scripts/train_ablation.py --task-id 0 --groups A B C \
  --action-key action_joint --device cuda --batch-size 80 --seed 42 --wandb-mode disabled
python scripts/summarize_ablation.py outputs/ablation/pick_place/J7 --groups A B C --seed 42
```

- 输出按 `<输出根目录>/<任务名>/<J7或E10>/<组别>/seed_<种子>/` 隔离。默认根目录为 `outputs/ablation`。重复训练时指定新的 `--output`，已有目录不会被覆盖。
- 原训练命令追加 `--resume` 可跳过已完成的组、恢复已有断点、启动未开始的组。未到验证间隔就用 `--stop-after` 暂停时只保存断点，避免额外选择最佳模型。中断时尚无断点的目录需要另选输出路径。
- 汇总输出 CSV，包含末轮及最佳 EMA 的归一化动作 MSE、最佳 EMA 对应的物理误差。只合并相同数据清单、划分、动作空间和训练设置的完整运行。离线误差不能代替真机成功率。
- 仅训练某一组可用 `python scripts/train_flowdp3.py --ablation C --action-key action_joint --device cuda --wandb-mode disabled`。训练侧支持四组，在线推理仍遵循第 3 节的输入限制。

### W&B、输出目录与断点恢复

需要代理时将 `WANDB_HTTP_PROXY`、`WANDB_HTTPS_PROXY` 分别设为训练终端使用的 HTTP、HTTPS 代理。项目名为 `songling-flowdp3`，记录配置、训练指标、验证误差和动作对照图。原始文件和模型保留在本地。省略模式时默认 `offline`，完全关闭 W&B 用 `--wandb-mode disabled`。CPU 调试可用 `--device cpu --val-windows 8`，默认评估所有验证窗口。

单组训练未指定 `--output` 时，脚本会在 `outputs/` 下按任务、组别、动作空间、种子和时间创建独立目录。`run.json` 记录训练参数，`metrics.jsonl` 保存逐步指标，`validation-*.png` 显示预测与目标。

- **推理权重 `best_ema/`**　每 1,000 步验证一次。只有验证集前 8 步归一化动作误差 `val/action_mse` 创新低时，才更新 EMA 权重、配置和处理器。单独验证不会写入完整断点。
- **续训断点 `latest.pt`**　默认在第 5,000、10,000、15,000、20,000、25,000 步滚动覆盖同一个文件，包含普通权重、EMA、优化器、统计量和随机状态。正常训练结束时总会验证并保存完整断点。计划暂停用 `--stop-after`，到指定步数会保存完整断点，无需等到下个保存间隔。
- **意外中断**　`--resume` 从最近的 `latest.pt` 继续，之后的训练步数需要重跑。若中断前已经选出更好的 `best_ema/`，续训时会保留它，直到验证误差更低。首个完整断点写入前中断，需要换新目录重新训练。

单组续训时用 `--output` 指向原目录，保持总步数、验证间隔、模型、数据划分和日志模式等参数与原运行一致。旧实验若使用 50,000 步、每 100 步验证，续训时须显式指定 `--steps 50000 --val-every 100`。保存间隔可单独调整。

```bash
# 在一个尚未使用的目录测试中断和恢复
python scripts/train_flowdp3.py --steps 3 --stop-after 2 --output outputs/resume-demo --val-windows 4 --wandb-mode disabled
python scripts/train_flowdp3.py --steps 3 --resume --output outputs/resume-demo --val-windows 4 --wandb-mode disabled
python scripts/eval_flowdp3.py outputs/resume-demo/latest.pt --device cuda
```

<a id="inference"></a>

## 3. 推理

只看预测时使用下面的两份预览配置。真实下发使用单独的 [P02 执行配置和联测说明](#piper-execution)，默认关闭动作权限。

**P02 只预测，支持单帧 [Sync](configs/inference/piper_flowdp3.yaml) 和 [Guided RTC](configs/inference/piper_flowdp3_rtc.yaml)。** 两者共用 LeRobot 的 `lerobot-rollout` 和 [PiPER 只预测策略](lerobot-main/src/lerobot/rollout/strategies/piper_shadow.py)。相机与 CAN 只提供观测。程序不下发动作、不使能、不回零，退出时释放设备并核对 CAN 收发计数。

### 准备新权重

从 [AMD 训练机的 D/J7 训练结果](#first-train)中取出同一次运行的 `run.json` 和完整 `best_ema/`，复制到 **NVIDIA 笔记本**。默认推理配置在笔记本上读取以下目录。

```text
/home/mecx/songling/outputs/pick_place-D-J7-single/
├── run.json
└── best_ema/
```

使用其他目录时保留上述父子关系，启动时指定 `--policy.path=实际目录/best_ema`。训练、评估和推理使用同一版代码。旧双帧模型无法加载。

在[已配置 CUDA 环境的笔记本](README.md#cuda)上打开终端，先执行以下命令，再按现场接线选择单臂或双臂流程。

```bash
cd /home/mecx/songling
conda activate lerobot-cuda
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

### 单臂 P02 只预测启动

仅在电脑与 **P02 单臂** 独立相连、确认没有其它控制程序时使用。先检查接口状态。普通模式允许控制器在总线上确认接收，应用层只运行接收程序。单臂只听时现场曾只收到重复的 `0x1C1`。关于确认位的区别，见 [CAN 只听模式说明](https://onlinedocs.microchip.com/oxy/GUID-E48B4A26-F201-4F0A-BCBA-16461582816A-en-US-4/GUID-155CE676-0DE6-40B0-971E-3D49FBFF13DC.html)。

```bash
ip -details -statistics link show dev can0
```

仅当接口处于 `DOWN` 时执行以下初始化。已开启的接口应为 1 Mbit/s、`ERROR-ACTIVE`、普通模式。仅出现在 `ctrlmode_supported` 里的功能表示支持能力。

```bash
sudo ip link set dev can0 type can bitrate 1000000 listen-only off &&
  sudo ip link set dev can0 up &&
  ip -details -statistics link show dev can0
```

选择下面一种命令启动四画面预览。看到顶部的“等待开始”后，单击预览画面，按空格开始推理。每轮最多运行 60 秒，到时自动回到等待。省略 `--duration=60` 时每轮持续到手动结束或出现故障。

```bash
# Guided RTC
lerobot-rollout --config_path=configs/inference/piper_flowdp3_rtc.yaml \
    --robot.single_arm=true --duration=60

# Sync 对照
lerobot-rollout --config_path=configs/inference/piper_flowdp3.yaml \
    --robot.single_arm=true --duration=60
```

测试结束后，若本次由你开启接口且已无程序使用，执行 `sudo ip link set dev can0 down`。程序本身不更改 CAN 模式。单臂选项仅用于上述独立接线。如果收到主臂目标、TX 计数变化、链路错误或反馈中断，当前测试将中止。

### 双臂示教时旁路预测

切换接线前结束单臂测试。双臂按第 1 节开启 **硬件只听**，省略 `--robot.single_arm=true`，运行 `lerobot-rollout --config_path=configs/inference/piper_flowdp3.yaml`。使用同一个 Conda 环境、工作目录和 `PYTHONPATH`。相机被占用时先退出录制或预览程序。P01 目标不作为模型输入。

### PiPER 只预测窗口

[推理配置](configs/inference/piper_flowdp3.yaml) 默认启用 `interactive: true`。PiPER 复用 LeRobot 的 [InteractiveSession](lerobot-main/src/lerobot/rollout/interactive.py) 和 [RolloutController](lerobot-main/src/lerobot/rollout/controller.py)。程序只加载和预热一次模型。等待时相机与 CAN 持续采集，四画面继续刷新，模型不生成新的预测。

**窗口按键只在四画面窗口获得焦点时生效，无需回车。** 顶部显示“单击画面激活按键”时，先单击画面。切换到其他程序后，推理继续运行，快捷键不再响应。也可以在启动程序的终端中输入等价命令并回车。

| 窗口按键 | 终端命令 | 只预测模式下的行为 |
| --- | --- | --- |
| 空格 | `/start` | 用本轮首个有效单帧开始预测，每轮独立计时。运行中按空格不会重启或暂停 |
| R | `/reset` | 结束本轮，清空动作队列并使后台未完成的旧结果失效，返回等待。再次按空格开启新一轮，机械臂不回位 |
| Q 或 Esc | `/stop` | 结束整个会话，释放设备并保存汇总日志 |
| H | `/help` | 在画面上展开或收起快捷键说明。显示帮助期间推理继续运行 |
| ← 或 → | — | 旋转下方两幅点云图 |

只预测会话只注册这四条终端命令，不提供语言任务、问答或自动规划功能。以上操作均不发动作、位置保持、回位或急停指令。关闭窗口或在终端按 Ctrl+C 也会退出整个会话。关闭标准输入同样会退出，请保持终端打开。真机的空格、R 和失焦行为见[真机按键](#piper-live-keys)。

想在启动后直接预测，可追加 `--interactive=false`。此时 `--duration=60` 表示运行 60 秒后退出程序。

### 动作队列和 SDK 原生限幅

采样器是唯一的 10 Hz 时钟。每个有效时隙最多取一个候选动作。跳帧、无效观测或当前步过期会清空队列，下一次预测从新观测开始。两种模式均使用单帧模型，一次预测 16 步。

| 模式 | 预测和衔接 |
|---|---|
| Sync | 取 `[:, :8]` 入队，连续有效时每 8 个时隙重新推理一次，约 1.25 Hz |
| Guided RTC | 后台线程保留完整 16 步。剩余 11 步时通常会触发下一轮，约每 5 个时隙更新一次。LeRobot 根据近期耗时可提前发起请求 |

RTC 在消费当前动作前绑定该帧和剩余队列。用模型归一化空间的前 6 步作为引导范围，权重按 `EXP` 衰减，上限为 10。预计延迟由 LeRobot 动态估算，实际接入位置由原始采样时隙决定。例如源帧为 `t`，新结果在 `t+2` 时可用，就取新块的索引 2。已经由队列丢弃的前缀不会重复扣除。首个时隙没有旧候选可用，记录 `waiting`。队列耗尽记录 `starved`，整块过期记录 `expired_chunk`，两种情况都会清空旧队列并等待新的观测。

RTC 当前只支持 D/J7。前缀引导在推理阶段计算动作梯度，保留原来的 FlowDP3 训练损失、10 步积分和从噪声到动作的时间方向。无需额外训练专用 RTC 模型。

[SDK 限幅预览](lerobot-main/src/lerobot/robots/piper/protection.py) 在无 CAN 连接的 `piper_sdk 0.7.0a1` V3 实例上开启关节和夹爪限位。只做单位转换并调用与 [JointCtrl](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/interface/piper_interface_v2.py) 和 [GripperCtrl_V3](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/interface/piper_interface_v3.py) 相同的 SDK 限幅函数。每个越界分量截到对应边界，其余分量和后续队列保留。本机 SDK 将 J5 的 70° 限到 69.901°，夹爪宽度 70.98 mm 限到 70 mm。

日志中 `actions` 保存整段原始预测，`candidate` 为当前原始目标，`limited_action` 为该步 SDK 限幅值。预览中的轨迹使用原始预测。`valid` 只说明该步计算完成且按时返回，不能据此判断它适合真机执行。只预测时 `dispatch_allowed` 始终为 `false`。

速度限制和碰撞保护由机械臂控制器处理。只预测程序不会按 100 ms 位移自行判定超速，也不会因碰撞状态码单独退出或清空队列。程序不下发动作、保持或急停指令。2026-12-18 回读的 P02 六轴速度上限均为 3.00 rad/s，碰撞等级均为 3，回读结果只反映查询时的配置。

### 可选的单臂参数查询

推理启动不需要回读文件。仅需核对参数时，在单独接入 P02（固件 S-V1.8-8）、机械臂空闲且没有其他控制程序的条件下，按单臂配置打开 CAN，单独执行以下命令。双臂示教时不要运行查询。

```bash
python -m lerobot.scripts.piper_read_protection --interface can0 --isolated-p02
```

此工具发送 6 帧 `0x472` 和 1 帧 `0x477` 参数查询，将结果保存到 `data/inference/p02_protection.json`。它不会使能机械臂或写入控制器参数。

### 配置、可视化和日志

- `--strategy.visualize=false` 关闭窗口。四画面分别显示 RGB、原始 Z16 伪彩深度、基座系点云和 TCP 矢量点云。绿色为当前 TCP，黄色为历史，蓝色为从当前步开始的剩余预测。当前步超时时，剩余轨迹显示为红色。界面标出当前步序号，`queued` 表示本步直接取自队列。
- `--policy.path=.../best_ema` 更换模型。保留上一级的 `run.json` 和同目录下的预处理、后处理及统计量。当前支持 FlowDP3 J7、23 维状态和 2048×4 矢量点云。启动会核对任务、标定、点数、动作顺序、权重与归一化参数。更换任务时同时设置 `--strategy.task_id`。
- 现有 `Sampler` 从 30 Hz RGB-D 中选择 10 Hz 时隙，使用原有 P02 插值和点云算法。采集线程只保留一份最新待处理观测，出现时隙缺口时重置动作队列。每步为 6 个关节目标角和夹爪宽度，单位 rad、m。
- 使用 CUDA FP32、10 步采样，默认预热 5 次。该显卡上短序列卷积使用原生 CUDA 更快，`--strategy.use_cudnn=true` 可复测 cuDNN。选项只作用于本次推理，浮点运算次序可能导致细微差异。
- 同一会话的各轮共用 `data/inference/shadow_日期_时间/`。CAN 日志和接收时间包括等待时段。`predictions.jsonl` 只记录运行时隙，`segment` 从 1 开始区分各轮。退出时 `summary.json` 的 `segments` 记录启动轮数，频率、丢帧和队列覆盖统计排除轮间等待时间。另存 `latency.json`，有记录时导出 `predictions.parquet`，有预测时生成 `latency.png` 和 `trajectory.png`。长时间运行需留意日志占用的磁盘空间。
- `slot_hz` 根据输出候选的时间间隔计算，`on_time_hz` 只统计按时返回的候选。`prediction_hz` 按首次取用的新预测块计数，预热和被重置丢弃的结果不计入。`total_ms` 从当前深度帧源时间计至当前候选的 TCP 换算和 SDK 限幅完成。超过当前帧 100 ms 时限或该步原始截止时间标为 `expired`。
- `network_ms` 由 CUDA Event 测量，每块首次使用时记录。RTC 的 `engine_ms` 是本时隙请求和取队列的耗时，网络在后台运行。`summary.json` 的 `refill_total_ms` 在 RTC 中统计源深度帧到新块进入队列的延迟，在 Sync 中统计重新预测时的 `total_ms`。界面显示本轮最近 100 次补充队列的 P50、P95、P99。RTC 单次计算可跨多个时隙，同时查看 `queue_exhaustions`、`expired_slots`、`missing_slots` 和 `link.tx_delta`。
- `inference_delay` 为本次引导使用的估计步数，`trimmed_steps` 为新块首次取用时实际跳过的步数。`chunk_planned_ns` 和 `chunk_depth_ns` 保留该块的源时隙及深度帧时间。

### GPU 点云与 FP32 CUDA Graphs

两份配置都默认开启 GPU 点云处理。Sync 还启用 FP32 CUDA Graphs。Guided RTC 需要动作梯度，启动检查会拒绝同时打开整网 CUDA Graphs。

- `--strategy.gpu_geometry=true` 使用 PyTorch CUDA 做深度投影、裁剪和体素过滤，再由 Triton 完成最远点采样（FPS）。保留光栅顺序中的首点、体素排序和距离并列时的首索引。为了复现原始结果，质心和首点在 CPU 上计算，最终的 TCP 相对向量也沿用 NumPy。录制程序继续使用原有 CPU 实现。
- `--strategy.cuda_graphs=true` 将 FlowDP3 D 的单帧编码和 10 步动作生成捕获为一张图。每次推理复制新的输入和噪声，保留 FP32、原有归一化及有限值和距离检查。检查在图外执行。预热和图捕获不计入稳态延迟。
- 加速资源在连接硬件前初始化。Triton 缺失或内核初始化失败时可以回到 CPU，图捕获不可用时可以回到普通推理。检查启动日志和 `metadata.json` 中的 `gpu_geometry`、`cuda_graphs` 确认实际启用情况。体素候选点超过 8192 时仅 FPS 回到 CPU，日志标记为 `cuda_cpu_fps`，不会截断候选点。各路径使用次数见 `summary.json` 的 `geometry_backends`。

在同一台单臂机器复测旧路径时使用以下命令。也可以只指定其中一个开关，分别测量两项优化。

```bash
lerobot-rollout --config_path=configs/inference/piper_flowdp3.yaml \
    --robot.single_arm=true --duration=60 \
    --strategy.gpu_geometry=false --strategy.cuda_graphs=false
```

<a id="piper-execution"></a>

### P02 真机执行与下发联测

[执行配置](configs/inference/piper_flowdp3_execute.yaml) 复用 LeRobot 的 `lerobot-rollout`、交互会话和 `send_next_action`。单帧 FlowDP3 D/J7 使用 Guided RTC，10 Hz 每个有效时隙最多发一步。正式路径由[执行策略](lerobot-main/src/lerobot/rollout/strategies/piper.py)把当步预测交给 [P02 驱动](lerobot-main/src/lerobot/robots/piper/follower.py)，不读取示教动作。

#### 使用训练权重

**正式执行一经授权启动，机械臂会在按空格之前自动回位。** 六轴先运动到配置姿态，停稳后夹爪调整到 5 mm。请在运行命令前核实当前负载、整段运动路径、夹爪间隙与物体落点，确认独立急停和现场恢复规程可用。程序直接发送关节目标，没有避障规划。只读预览不执行此动作。

1. 先按上文验证只预测结果。执行入口要求完整的 `best_ema/`、上级 `run.json`、一致的任务、统计量和标定。在 `best_ema/evaluation.json` 中，训练步数 `step` 需为正整数，`val/action_mse` 需非负且有限。通过文件检查不能证明动作可安全执行。
2. 仅在 P02 单臂独立接入、无其他控制程序、已核对起始姿态、运动范围和急停条件时，按上文配置普通模式的 1 Mbit/s CAN。程序不切换接口状态。默认 `allow_motion: false` 且 `gripper_effort: null`，直接启动会拒绝执行。正式启动的命令模板如下，夹爪力矩参数须按实物确认，SDK 单位为 0.001 N·m。

   ```bash
   lerobot-rollout --config_path=configs/inference/piper_flowdp3_execute.yaml \
     --robot.allow_motion=true --robot.gripper_effort="${PIPER_GRIPPER_EFFORT:?请先确认并设置夹爪力矩参数}"
   ```

3. 连接和预热期间不下发控制帧。[执行 YAML](configs/inference/piper_flowdp3_execute.yaml) 的 `robot.home_on_start: true` 让程序在预热完成、交互可用且新观测有效后自动回位一次。控制器必须先确认上一次运动已结束，当前六轴角度可以与配置目标不同。程序按需使能，核实六轴反馈并进入 CAN MOVE J。
4. 启动和 R 共用 `home_joint_deg: [-0.3, 0.0, -0.6, -3.8, 12.6, 0.0]`（J1 至 J6，单位 °）、`home_gripper_width_mm: 5.0` 和 `home_speed_percent: 10`。SDK 开启原生限位，J2 的指令下限为 0°。配置缺项、数值无效或回位目标会被 SDK 截断时拒绝启动。程序不改写控制器速度上限或碰撞等级。
5. 看到“等待开始”后再按空格或输入 `/start`。程序重新取得新观测，启动本轮实验与推理。回位时的空格不会排队。切换焦点、继续推理、标记结果和退出均不会自动回位。

<a id="piper-live-keys"></a>

#### 真机按键与操作顺序

[交互控制](lerobot-main/src/lerobot/rollout/strategies/piper_session.py)沿用 LeRobot 的模型和 RTC 工作线程。执行 YAML 默认 `duration: 0`，一轮持续到手动结束或异常中止。四画面窗口获得焦点后直接按键。窗口失焦默认请求暂停，重新获得焦点不会启动运动。打开窗口时，启动、恢复和回位命令也要求窗口有焦点。无窗口运行时仅有终端命令，无法检测窗口失焦。

启动时若窗口没有焦点，界面会显示“回位暂停”。核实现场后，选中窗口并按 R 重新发起回位。启动回位或手动回位中按 P 或失焦也会请求暂停，确认暂停后只能通过 R 重新回位。若显示“动作锁定”，请按下文的锁定流程处理。

| 按键 | 终端命令 | 真机行为 |
|---|---|---|
| 空格 | `/start` 或 `/end` | 等待时启动新实验。推理中或已暂停时结束本轮，停稳后进入结果标记 |
| P | `/pause` 或 `/resume` | 推理时请求暂停。确认暂停后再按 P，保留实验编号，丢弃旧队列、未完成预测与引导前缀，从新观测开始 |
| R | `/reset` | 等待、已暂停、等待标记或回位暂停时可用。先确认六轴到位，再恢复并验证夹爪开度。到位后等待新的空格 |
| S / F | `/success` 或 `/failure` | 仅在等待标记时生效。保存结果后回到等待，不自动回位 |
| H、左右方向键 | `/help`、窗口方向键 | 显示帮助、旋转点云，操作不会暂停运动 |
| Q / Esc | `/stop` | 撤销下发权限，结束会话并等待后台保存。关窗、标准输入关闭也会退出 |

- **暂停后继续**。按 P，等待“已暂停”。确认现场允许继续后再按 P。暂停期间继续采集和保存观测。
- **暂停后重来**。按 P，确认已暂停后按 R。未标记的实验计入 `aborted`。回位完成后按空格开启新实验。运行中或正在暂停时按 R 会被忽略，没有延迟执行的回位请求。回位期间 P 或失焦会中断回位，确认暂停后仅 R 可重新回位。
- **完成实验**。空格结束，等待停稳，按 S 或 F。若希望回到初始位置，再按 R。成功率仅按本次会话中明确标记的成功与失败计算。

**P 是软件暂停，现场须保留独立急停措施。** 程序先撤销新目标的发送权限。若有待停运动，程序通过 [SDK 规划控制](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/interface/piper_interface_v2.py) 请求暂停和终止当前规划。实测曾出现控制器报告待机后关节继续向原目标运动的情况。请勿仅凭窗口提示进入运动区域。

| 阶段 | 控制程序的判断 |
|---|---|
| 推理下发 | 每帧发送前核对使能与 CAN MOVE J，禁止在待机模式下发送目标 |
| 等待停止 | 最多观察 2 秒。独立检查反馈时效、六轴速度、角度和夹爪开度的稳定性。只有保持使能和 CAN MOVE J、稳定性和控制器到位标志都连续满足 200 ms，才允许正常暂停、结束或中断回位 |
| 启动及 R 回位 | 每个阶段最多等待 15 秒。除上述确认条件外，六轴与回位目标的最大绝对误差须不超过 1°，再恢复夹爪并验证开度误差不超过 1 mm。停稳观察期间的角度变化限制仍为 0.1° |

**动作锁定（LOCKED）**　停止期间观察到待机、启动前控制器报告未到位，或停止、回位确认超时时，程序清空推理队列。反馈正常时四画面继续刷新，显示锁定原因和当前控制器状态。若本会话已提交完整关节目标，还会显示与该目标的最大角度误差。误差小不代表已经停稳，不能解除锁定。

锁定后空格、P、R 和对应终端命令均无效，不缓存请求。Q 或 Esc 可退出。即使反馈后来恢复，本次会话也不会重新使能、恢复推理或自动回位。现场须按已确认的设备恢复规程处理。硬件故障、反馈链路中断、外部控制或部分发送失败仍会终止会话。

#### 实验数据

默认 `strategy.save_episode: true`。每次新实验按任务递增编号，目录为 `data/inference/task_000_pick_place/episode_000001/` 等。暂停与恢复留在同一目录，等待下一轮和回位动作不写入实验。正式交互执行只归档以下四类数据以及对齐和判读所需的元数据。

| 文件 | 内容 |
|---|---|
| `frames.parquet` | `state` 为 23 维同步反馈，`action` 为实际完整提交的 7 维 SDK 限幅目标，关节角用 rad，长度用 m，元素类型为 float32 |
| `rgb/000000.png` | 640 × 480 原始 RGB，按 `frame_index` 关联 |
| `depth/000000.png` | 同编号 16 位 Z16 原始深度，乘 `depth_scale_m` 转为米 |
| `metadata.json` | 任务、权重路径、标定 ID、字段顺序、数量、暂停次数和结果。结果为 `success`、`failure`、`aborted` 或 `fault`。实验中进入动作锁定时以 `fault` 结束归档，`motion_lock_reason` 记录原因。写入中的目录标识为 `incomplete` |

`planned_ns` 是 10 Hz 控制时隙，`rgb_ns`、`depth_ns` 是对应图像时间。`state_ns` 对应反馈插值的深度时刻，`action_ns` 为整组命令提交完成时间，均为主机单调时钟纳秒。动作提交无法证明机械臂到位。初次等待、暂停、无动作或部分提交时，`action` 和 `action_ns` 为空，`action_valid=false`。通过 `phase`、`image_valid` 和 `error` 检查各帧。无有效状态时 `state` 为空，不用相邻帧填补。

[后台写入进程](lerobot-main/src/lerobot/rollout/strategies/piper_recorder.py)采用共享内存，默认 `strategy.save_queue_capacity: 16`，约占 23.4 MiB 图像缓冲。图像缓冲满时保留状态和动作，缺失的图像对计入 `dropped_images`。整时隙缺口计入 `missing_slots`。写入失败或行数据队列耗尽会中止并报错。归档完成后再读取 Parquet。未保存点云、候选动作块或 MP4，当前版本未改动 `visual/`。

离线验证可在项目根目录执行 `python -m pytest -q tests/test_piper_session.py tests/test_piper_recorder.py`。CUDA 对照用例读取本机归档，使用模拟总线。加 `-s -k cuda_archive_interaction` 查看开启和关闭保存时的模拟提交延迟。

#### 没有训练权重时验证下发链路

[联测脚本](tests/test_piper_execution.py) 在内存初始化随机权重，运行点云、模型、RTC 和动作选择。它在驱动入口核对所选动作后，仅将 `task_000_pick_place/episode_000001` 的指定实测动作交给 SDK。遇到无效帧、缺帧或序列耗尽就停止。随机预测只记入日志。

```bash
cd /home/mecx/songling
conda activate lerobot-cuda
export PYTHONPATH="$PWD/lerobot-main/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
# 默认使用归档深度图和内存总线，不连接设备
python tests/test_piper_execution.py --count 8
python tests/test_piper_execution.py --gripper
```

- `--count 1/3/8` 从帧号 12 开始，只验证六轴。`--gripper` 单独使用帧号 60～65 的夹爪宽度。加 `--observe` 会读取实时相机和单臂反馈，核对 TX 增量为零。
- `--live` 会连接真机并要求现场输入确认。关节测试默认要求起点与第 12 帧每轴相差不超过 1°，不会自动靠近。指定 `--start-deg` 时须给出六个已核实的起始角，每轴距第 12 帧不超过 6°，读数须在起始角和 SDK 限幅值构成的区间内，容差 0.5°。正常完成后确认到位，再下发一次限幅后的回位目标。异常中止不会自动回位。
- 真机夹爪测试另需 `--effort`，要求六轴已使能并处于 CAN MOVE J，夹爪已接近首个宽度。它不发关节目标，不自动恢复夹爪宽度。
- 空桌时若 8 mm 体素过滤后不足 2,048 点，可仅在此脚本加 `--empty-table`，用 7 mm 体素的临时工作区副本并重算标定 ID。保留 2,048 点要求，不改采集、训练或正式执行配置。
- 对照 `predictions.jsonl` 中的 `candidate`、`source_frame`、`recorded_target` 和 `sent_action`。关节测试另有 `initial.json`、`return.json`、`settling.jsonl`。联测结果仅用于核对发送和反馈，无法衡量抓取成功率。

<a id="single-frame-benchmark"></a>

### 2026-12-20 单帧离线测量

RTX 4060 Laptop GPU，完整 D/J7 网络，FP32，10 步积分，批大小 1。使用临时随机初始化权重和 `episode_000002` 归档帧。网络单项用已放在 GPU 的输入，固定噪声，预热 5 次后计 40 次。各项独立测量，单位为 ms。

| 项目 | P50 | P95 | P99 |
|---|---:|---:|---:|
| GPU 点云，128 帧中去掉前 5 帧计时 | 2.54 | 2.63 | 2.66 |
| Sync 普通推理 | 58.09 | 58.42 | 58.53 |
| Sync CUDA Graphs | 51.48 | 51.53 | 51.54 |
| RTC 无前缀 | 60.20 | 60.70 | 60.77 |
| RTC 引导 6 步，估计延迟 2 步 | 110.95 | 111.56 | 111.64 |

128 帧的 GPU 矢量点云与归档逐值一致。按 10 Hz 模拟 128 个时隙，首个时隙等待，随后 127 个时隙均取得时间对齐的候选。共使用 26 个预测块，首块跳过 1 步，其余 25 块各跳过 2 步。模拟时隙起点到队列更新的 P50/P95 为 125.21/126.12 ms。回放不含相机等待、实时 CAN、界面和机械臂执行，不能据此判断真机端到端延迟或抓取质量。

### 2026-12-18 旧双帧模型单臂实测（历史记录）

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
