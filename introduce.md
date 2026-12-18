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

**已接通离线动作采样与评估。** 短测权重只用于核验训练链路。以下为未来部署流程，当前训练和评估脚本不会连接机械臂。

1. 每 100 ms 更新一次 P02 状态和矢量点云，保留最近两帧。
2. 从模型输出的 16 步中取 `[1:9]`，得到从当前时刻开始的 8 步动作。J7 输出关节目标，E10 输出抓取中心目标。
3. 先离线回放，再在线只预测，核对运动方向、夹爪开合时序和延迟。实机执行需单独验收并授权。
