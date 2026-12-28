# PiPER × FlowDP3 操作指南

以任务 **0 · 抓取放置（pick_place）** 为例。两台机器使用同一版代码，首次部署见 [环境配置](README.md)。

| 阶段 | 在哪里运行 | 完成后得到 |
|---|---|---|
| [1. 录制](#v03) | NVIDIA 笔记本，双臂示教 | `data/runs/task_000_pick_place/` |
| [2. 训练](#training) | AMD 训练机，离线导出和训练 | 最优模型 `best_ema/` 和最近断点 `latest.pt` |
| [3. 推理](#inference) | NVIDIA 笔记本，仅接 P02 | 预测日志或真机实验记录 |

已有权重可直接从 [第 3 节](#inference) 开始。录制和推理的轨迹都可用 [四画面播放器](visual/README.md) 回放。

**命令怎么读**　先进入各自机器的仓库根目录，再复制代码块。每段命令下方列出可填的值和省略时的行为。标为“开关”的参数只写参数名，如 `--resume`。允许多选的参数用空格分隔，如 `--groups A B C`。`lerobot-rollout` 用 `--参数名=值`，布尔值写 `true` 或 `false`。路径可用绝对路径或相对仓库根目录的路径。`RUN` 是当前终端的目录变量，换终端后要重新赋值。

| [任务编号](configs/tasks.yaml) | 任务 | 录制、导出和训练共用的任务目录名 |
|---|---|---|
| `0` | 抓取放置 | `task_000_pick_place` |
| `1` | 堆叠方块 | `task_001_stack_blocks` |
| `2` | 打开抽屉 | `task_002_open_drawer` |

录制和回读用 `--task_id`，训练用 `--task-id`，推理用 `--strategy.task_id`。换任务时，编号、数据目录、权重和推理任务要一起换。

<a id="v03"></a>
<a id="passive"></a>

## 1. 录制

手动操作主臂 P01，从臂 P02 跟随。电脑只监听 CAN，按 10 Hz 保存图像、P02 状态和 P01 目标。开始前确认 D435i 可用，且[标定工作区](calibration/README.md) `data/runs/v03/workspace.json` 与现场一致。

### 1.1 双臂接入，开启只听模式

```bash
cd /home/mecx/songling
conda activate lerobot-cuda
ip -details -statistics link show dev can0
```

| 填写位置 | 可选值与用途 |
|---|---|
| `cd`、`conda activate` 后的值 | 填笔记本上的仓库目录和已安装录制依赖的 Conda 环境名。这里分别为 `/home/mecx/songling`、`lerobot-cuda`。 |
| `dev can0` | 填实际 CAN 接口名，如 `can0` 或 `can1`。录制时须与 [任务表](configs/tasks.yaml) 的 `recording.interface` 一致。下文同一台机器的接口名一起替换。 |
| `-details`、`-statistics` | 分别显示链路配置和收发计数。检查模式、速率及错误时保留两项。 |

接口为 `DOWN` 时执行下方命令。已开启且模式正确可跳过。若模式不符，先确认没有其他程序使用接口，再执行 `sudo ip link set dev can0 down`，其中 `down` 关闭指定接口。

```bash
sudo ip link set dev can0 type can bitrate 1000000 listen-only on &&
  sudo ip link set dev can0 up &&
  ip -details -statistics link show dev can0
```

| 参数 | 可选值与本步要求 |
|---|---|
| `dev can0`、`type can` | 填上一步核实的接口名，接口类型固定为 `can`。 |
| `bitrate 1000000` | 单位为 bit/s，本项目要求 `1000000`（1 Mbit/s）。 |
| `listen-only` | `on` 只听，`off` 正常收发。**双臂示教必须用 `on`**。 |
| `up` / `down` | `up` 启用，`down` 关闭。配置在关闭状态下修改。`&&` 表示上一步成功后才执行下一步。最后用 `-details -statistics` 显示配置和计数。 |

确认状态为 `UP`、`ERROR-ACTIVE`、`bitrate 1000000`，且当前模式含 `LISTEN-ONLY`。

### 1.2 录制一条示教

```bash
python -m lerobot.scripts.piper_record --live --task_id 0
```

| [录制参数](lerobot-main/src/lerobot/scripts/piper_record.py) | 可填值 | 省略时的行为 |
|---|---|---|
| `--live` | 必填开关，启用相机预览和被动录制 | 缺少时拒绝启动 |
| `--task_id` | 必填。`0` 抓取放置、`1` 堆叠、`2` 开抽屉 | 无默认值 |
| `--config` | 含任务和录制参数的 YAML 文件 | `configs/tasks.yaml` |
| `--root` | 任务目录的**上一级**，如 `/mnt/disk/runs`，脚本自动追加任务名和轨迹编号 | `data/runs` |
| `--slots` | 正整数，每条录制的计划时隙数。例如 `--slots 300` 在 10 Hz 下约 30 秒 | 手动按空格结束 |
| `--workspace` | 与当前相机、机械臂和录制模式匹配的标定 JSON 文件 | 正式录制用 `data/runs/v03/workspace.json`，改 `--root` 不会改变此路径 |
| `--diagnostic` | 开关，使用诊断标定，默认文件为 `data/runs/v03/diagnostic_2048.json`。诊断数据不能用于正式训练 | 正式示教 |

**空格开始 → 完成示教 → 空格停止 → S 标记成功。** 重复这一流程可连续录制多条。

- 启动后先等约 3–4 秒，看到「Space 开始录制」再按空格。预热期间按空格不会排队。预览遇到时间戳异常会清空画面，连续 3 对帧通过检查后恢复。若持续异常，请保留终端中的 `depth_age_ms`、`rgb_age_ms` 和 `clock_drift_ms`。正式录制期间时间校验失败会中止本条录制。
- 界面固定为四画面。上排是 RGB 和深度，按空格开始录制后，下排显示同一帧的 FPS 采样点云和矢量距离。左下按高度着色，右下按到夹爪中心的距离着色，近红远蓝。绿点标记参考点，箭头只抽样绘制。按 **← / →** 同时旋转两张点云。
- 先看方块和盒子是否在左下图中保留，再看夹爪接近方块时右下图对应区域是否变红。观测无效时下排清空并提示原因。状态栏的「无效观测」只统计观测问题，主臂动作是否缺失还需看录制结束后的报告。
- 停止后按 **F** 填写失败原因，按 **R** 保留本条并立即重录。
- 录制时按 **P** 只暂停预览，数据继续写入。**Q** 退出，未确认片段记为中断。
- 每条轨迹保存到 `data/runs/task_000_pick_place/episode_XXXXXX/`，按任务递增编号。其他任务见 [任务表](configs/tasks.yaml)。

### 1.3 检查并传输

按 Q 退出并等写盘完成。确认本次开启的接口已无人使用，再关闭并回读。

```bash
sudo ip link set dev can0 down
python -m lerobot.scripts.piper_replay --task_id 0
```

| [回读参数](lerobot-main/src/lerobot/scripts/piper_replay.py) | 可填值与用途 |
|---|---|
| `dev can0 down` | 关闭本次使用的接口。离线回读本身无需连接 CAN。 |
| `--task_id` | `0` 抓取放置、`1` 堆叠、`2` 开抽屉。读取该任务下已写完的轨迹，不加 `--export` 时只检查。 |
| `--root`、`--config` | 按任务读取时分别填原始任务目录的上一级、任务 YAML。默认 `data/runs`、`configs/tasks.yaml`。 |
| `--episodes` | 指定一个或多个原始轨迹目录，例如 `--episodes data/runs/task_000_pick_place/episode_000003`。代替 `--task_id`，路径直接指向轨迹。 |
| `--log` | 单个 CAN 日志路径，如轨迹目录中的 `can.log.gz`，只做总线统计。 |
| `--session`、`--workspace` | 检查静态标定时分别填含 `session.json` 的会话目录和配套工作区 JSON，两项一起用。 |
| `--plot`、`--frame` | 只选一条轨迹时可写 `--plot check.png --frame 12`。输出文件须为新路径，帧号从 `0` 开始，默认 `0`，必须是有效观测。不能同时导出。 |
| `--export`、`--hold-rule` | 本步均省略。`--export` 可单独使用或跟新数据集目录，`--hold-rule` 后填已验证的补值规则 JSON。具体组合见[导出训练集](#export)。 |

**输入四选一**　`--task_id`、`--episodes`、`--log`、`--session` 必须且只能选一个。只有前两种输入可用于绘图、导出或按规则修复。单写 `--export` 而不指定输出目录时，输入必须选 `--task_id`。

检查有效观测数和动作缺失情况。需要看画面时见[回放命令及参数](#playback)。把整个 `data/runs/task_000_pick_place/` 复制到训练机仓库的同一相对路径，保留每条轨迹的图像、标定和 CAN 日志。

<a id="training"></a>
<a id="transfer"></a>

## 2. 训练

在 [AMD 训练机](README.md#rocm) 的独立终端操作，无需相机或机械臂。若已激活 Conda，先退出。ROCm 下 PyTorch 仍使用 `--device cuda`。

```bash
cd /home/bigegg/songling
unset PYTHONPATH LD_LIBRARY_PATH
source .venv-rocm/bin/activate
export HF_HOME="$PWD/outputs/hf-cache" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
```

| 填写位置 | 可选值与用途 |
|---|---|
| `cd`、`source` 后的路径 | 分别填 AMD 机器上的仓库目录和虚拟环境激活脚本。按 [ROCm 安装流程](README.md#rocm) 安装后用 `.venv-rocm/bin/activate`。 |
| `unset PYTHONPATH LD_LIBRARY_PATH` | 清除当前终端继承的 Python 和动态库搜索路径，避免混入 ROS 或其他环境的依赖。 |
| `HF_HOME`、`HF_HUB_OFFLINE` | 前者填可写缓存目录，`$PWD` 是当前目录。后者用 `1` 离线读取、`0` 允许联网。本流程使用本地数据，保留 `1`。 |
| `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS` | CPU 线程数，均填正整数。这里分别用 `4` 和 `1`。 |

<a id="export"></a>

### 2.1 导出训练集

已有 `data/datasets/task_000_pick_place/meta/piper.json` 和配套数据时，直接跳到 [训练](#first-train)。

```bash
python -m lerobot.scripts.piper_replay --task_id 0 --export
```

| 参数 | 可填值与默认行为 |
|---|---|
| `--task_id` | `0` 抓取放置、`1` 堆叠、`2` 开抽屉。按任务导出时只选成功示教。 |
| `--root`、`--config` | 分别填原始任务目录的上一级和任务表路径，默认 `data/runs` 和 `configs/tasks.yaml`。 |
| `--export` | 不写此项只回读。单写 `--export` 自动生成 `data/datasets/任务目录名`。也可直接跟**完整的新任务目录**，例如 `--export data/datasets_v2/task_000_pick_place`。 |
| `--episodes` | 可代替 `--task_id`，空格分隔同任务、同标定的成功轨迹目录。此时 `--export` 后必须显式填目标目录。 |
| `--hold-rule` | 可选，填已独立验证的补值规则 JSON，回读时也可用。带此参数导出为 `v2_repaired`。**当前训练只接受省略此项得到的 `v1_observed`**，缺失动作处切分轨迹。 |

导出不会覆盖已有目录。若导出到 `data/datasets_v2/task_000_pick_place`，训练时填 `--datasets-root data/datasets_v2`，脚本会自动追加任务目录名。

<a id="first-train"></a>

### 2.2 训练 D/J7

默认训练 **双帧 D/J7**。每帧包含 23 维状态和 2,048 个相对该帧夹爪中心的矢量点。两帧共享自研末端关系编码器，按时间顺序拼接成 256 维观测特征。D 组训练和推理的 SA1、SA2 默认各取 256、128 个中心。

在 10 Hz 下，模型读取 `[t-1, t]`，预测 `[t, …, t+15]`。默认留出 `episode_000002` 验证，其余示教用于训练。每侧至少需要连续 17 帧有效数据，不跨断帧或轨迹边界。更换验证轨迹用 `--val-recordings episode_000005`。

**相对关节角实验**复用现有导出数据，无需重新录制或导出。16 步关节目标都减去当前帧 `t` 的实测 J1–J6，夹爪保持绝对开度。训练脚本仅用训练窗口拟合统计量。双帧模型需要新建训练目录，单帧权重可继续按原配置推理。

```bash
RUN=outputs/pick_place-D-J7-REL-obs2-seed42
python scripts/train_flowdp3.py --task-id 0 --ablation D --action-key action_joint \
  --joint-mode relative --device cuda --batch-size 80 --seed 42 \
  --steps 50000 --val-every 5000 --save-every 5000 \
  --wandb-mode online --output "$RUN"
```

| [单组训练参数](scripts/train_flowdp3.py) | 可填值与用途 | 省略时 |
|---|---|---|
| `--task-id` | `0` 抓取放置、`1` 堆叠、`2` 开抽屉 | `0` |
| `--ablation` | 选一组。`A` 基座 XYZ + PointNet++，`B` 相对夹爪的位移和距离 + PointNet++，`C` 基座 XYZ + 关系编码器，`D` 相对夹爪的位移和距离 + 关系编码器。真机执行选 `D` | `D` |
| `--action-key` | `action_joint` 为 J7（六关节角和夹爪开度），`action_ee` 为 E10（末端位置 3 维、旋转 6 维和夹爪开度）。E10 只支持绝对位姿 | `action_joint` |
| `--joint-mode` | `absolute` 绝对关节角，`relative` 相对当前帧的关节角偏移。**仅 `action_joint` 可选 `relative`**，夹爪始终用绝对开度 | `absolute`，本例显式选 `relative` |
| `--device` | `cuda` 使用 GPU（ROCm 和 NVIDIA 都填这个），`cpu` 用于 CPU 测试 | `cuda` |
| `--batch-size` | 正整数，每步训练的窗口数。显存不足时可减小 | `80` |
| `--seed` | 整数随机种子。同一组对照实验使用相同值 | `42` |
| `--steps` | 正整数，每个模型计划训练的总步数 | `50000` |
| `--val-every` | 正整数，每隔多少步验证一次 EMA 模型 | `5000` |
| `--save-every` | 正整数，每隔多少步覆盖一次完整断点 `latest.pt` | `5000` |
| `--wandb-mode` | `online` 登录并上传指标和图表，`offline` 本地记录 W&B 日志，`disabled` 关闭 W&B，仍保留项目本地指标 | `offline`，本例显式选 `online` |
| `RUN`、`--output` | `RUN` 填本次实验目录。`--output "$RUN"` 使用该目录，新训练要求目录尚不存在，续训则指向原目录 | 不传 `--output` 时自动生成 `outputs/任务名-组别-动作标签-seed种子-时间戳` |

| 其他可选参数 | 可填值与默认行为 |
|---|---|
| `--config` | 训练 YAML 路径，默认 [configs/train/pick_place.yaml](configs/train/pick_place.yaml)。若文件指定了 `action_key`、`joint_mode` 或 `ablation`，须与所选参数一致。 |
| `--datasets-root` | 导出任务目录的**上一级**，默认 `data/datasets`。不要在末尾再加 `task_000_pick_place`。 |
| `--val-recordings` | 一个或多个原始轨迹编号，默认 `episode_000002`。例如 `--val-recordings episode_000002 episode_000005` 将整条示教留作验证，训练集也要留有可用轨迹。 |
| `--val-windows` | 非负整数。默认 `0` 使用全部验证窗口，正整数限制验证窗口数，例如 `8`。 |
| `--target-action-fps` | 目标动作频率，正整数，须整除数据集帧率。10 Hz 数据可填 `1`、`2`、`5`、`10`。默认配置为 `10`，当前推理要求 `10`。 |
| `--sampling-stride` | 默认 `auto`。观测和动作使用同一采样步长，等于数据集帧率除以目标频率，须为正整数。双帧窗口需要连续 `16 × 步长 + 1` 帧，单帧需要 `15 × 步长 + 1` 帧。 |
| `--full-size` | 开关，强制设置网络各层宽度为 `[512, 1024, 2048]`。省略则沿用 YAML，当前默认文件已是这个尺寸。 |
| `--warmup` | 整数，默认 `0` 使用恒定学习率。填 `1` 到 `steps − 1` 时，先预热指定步数，再按余弦衰减。 |
| `--stop-after` | 从 `1` 到 `--steps` 的整数，表示**累计到第几步暂停**。例如总步数 `50000`、此项 `20000`，会在第 20,000 步保存完整断点并退出。省略则跑到计划总步数。 |
| `--resume` | 开关，须指定原 `--output`。在原命令后加 `--resume`，去掉已到达的 `--stop-after`。沿用原数据、模式、总步数、验证间隔、W&B 模式等，允许更改 `--save-every`。 |

**保存和续训**　默认训练 50,000 步，每 5,000 步验证并覆盖 `latest.pt`，只保留一个滚动完整断点。计划训练的最后一步总会验证并保存，按 `--stop-after` 提前暂停时也会保存完整断点。验证集 `val/action_mse` 创新低时更新 `best_ema/`。`--resume` 只能继续未完成的计划，已跑完 50,000 步后不能直接把 `--steps` 改成 60,000 续训。

**绝对关节角对照**用 `--joint-mode absolute`（省略时默认）并换一个输出目录。旧权重按绝对模式加载。两种模式的权重、断点和归一化统计量不能混用，相对模式要重新训练。跨模式比较使用还原后的关节角误差、TCP 误差和 Jerk，归一化 MSE 仅用于同一运行内选优。

| 目的 | 操作 |
|---|---|
| 查看指标 | 读 `$RUN/metrics.jsonl`、`validation-*.png` 和 `joint-jerk-*.png`。W&B 对应 `val/predictions` 和 `val/joint_jerk` |
| 核对旧实验 | 查看 `$RUN/run.json`，恢复旧实验时按原值显式指定 `--steps`、`--val-every` 等参数 |
| 送回推理机 | 同步 `run.json`。用最优模型时带上完整的 `best_ema/`，用最近断点时带上 `latest.pt` 和 `metrics.jsonl`。可同时保留两套。 |

J7 验证在每个窗口的前 8 步绝对关节角上独立计算三阶差分，按动作采样频率换算成 °/s³。图中对照示教和预测的均方根值，不含夹爪、RTC 切换或机械臂反馈。

### 2.3 离线评估完整断点

```bash
python scripts/eval_flowdp3.py "$RUN/latest.pt" --device cuda
```

| [评估参数](scripts/eval_flowdp3.py) | 可填值与默认行为 |
|---|---|
| `"$RUN/latest.pt"` | 必填的第一个位置参数，填完整 `.pt` 断点文件路径。评估其中的 EMA 权重，不能填 `best_ema/` 目录。需能按断点记录的路径读取原训练数据集和标定。 |
| `--device` | 填 PyTorch 可用设备名，如 `cuda`（ROCm 或 NVIDIA GPU）或 `cpu`。默认 `cpu`。 |

终端打印验证指标。使用 `latest.pt` 时会在同目录写入 `latest.png`，J7 还会生成 `latest.joint-jerk.png`。

<a id="四组点云消融"></a>

<details>
<summary>可选实验 · 四组点云消融与末端动作</summary>

**依次训练所选组别**　以下示例使用绝对 J7，每组单独训练 50,000 步。

```bash
python scripts/train_ablation.py --task-id 0 --groups A B C D \
  --action-key action_joint --device cuda --seed 42 --wandb-mode disabled
```

| [消融训练参数](scripts/train_ablation.py) | 可填值与默认行为 |
|---|---|
| `--task-id` | `0` 抓取放置（默认）、`1` 堆叠、`2` 开抽屉。 |
| `--groups` | `A`、`B`、`C`、`D` 中选一组或多组，空格分隔、不能重复，按填写顺序训练。默认 `A B C D`，只跑前三组填 `--groups A B C`。本命令不接收 `--ablation`。 |
| 组别含义 | `A`、`C` 输入基座系 XYZ，`B`、`D` 输入相对夹爪的位移和距离。`A`、`B` 使用 PointNet++，`C`、`D` 使用关系编码器。 |
| `--action-key`、`--joint-mode` | `action_joint`（默认）配 `absolute`（默认）生成 `J7`，配 `relative` 生成 `J7-REL`。`action_ee` 生成 `E10`，只能用 `absolute` 或省略模式。 |
| `--device`、`--seed` | 设备填 `cuda`（默认，含 ROCm）或 `cpu`。种子填整数，默认 `42`。 |
| `--wandb-mode` | `online` 联网上传、`offline` 本地记录（默认）、`disabled` 关闭 W&B（本例）。 |
| `--output` | 输出根目录，默认 `outputs/ablation`。脚本自动追加 `任务名/动作标签/组别/seed_种子`，例如 `pick_place/J7/A/seed_42`。 |
| `--resume` | 开关。跳过已完成组，从 `latest.pt` 恢复未完成组，并启动尚未创建的组。已有目录缺少断点时会报错。 |
| `--steps`、`--val-every`、`--save-every`、`--batch-size` | 都填正整数，每组默认分别为 `50000`、`5000`、`5000`、`80`。其余数据、采样、验证、预热与暂停参数同 [单组训练](#first-train)。 |

**汇总已完成的组别**

```bash
python scripts/summarize_ablation.py outputs/ablation/pick_place/J7 --groups A B C D --seed 42
```

| [汇总参数](scripts/summarize_ablation.py) | 可填值与默认行为 |
|---|---|
| `outputs/ablation/pick_place/J7` | 必填的第一个位置参数。填到动作标签这一层，末尾选 `J7`（绝对关节）、`J7-REL`（相对关节）或 `E10`（末端）。相对实验示例为 `outputs/ablation/pick_place/J7-REL`。 |
| `--groups` | 从 `A B C D` 中选一个或多个已训练完成的组，空格分隔。默认四组，若只训练了前三组就填 `--groups A B C`。 |
| `--seed` | 整数，默认 `42`，须与训练时一致。脚本按这个值查找每组的 `seed_42` 等目录。 |

脚本核对数据集、验证划分和训练设置，向终端输出 CSV，列出各组最佳和最后一次验证结果。

</details>

<a id="inference"></a>

## 3. 推理

### 3.1 选择权重，核对单臂接线

在 NVIDIA 笔记本上选择与当前标定匹配的 D 组权重。推理自动识别观测帧数及 J7、J7-REL 或 E10。J7-REL 用本次重规划的当前帧实测角还原绝对目标，RTC 用同一帧重新计算剩余目标的相对量。E10 在当前步出队时用 Placo 做一次逆解。驱动始终接收绝对 J7。

```bash
cd /home/mecx/songling
conda activate lerobot-cuda
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
RUN=outputs/pick_place-D-J7-REL-obs2-seed42
POLICY="$RUN/best_ema"  # 最优模型。换用最近断点时改成 POLICY="$RUN/latest.pt"
ls -ld "$RUN/run.json" "$POLICY"
ip -details -statistics link show dev can0
```

| 填写位置 | 可填值与用途 |
|---|---|
| `cd`、`conda activate` 后的值 | 分别填 NVIDIA 笔记本的仓库路径和已安装推理依赖的环境名。示例为 `/home/mecx/songling`、`lerobot-cuda`。 |
| `PYTHONPATH` | 将当前仓库根目录 `$PWD` 加到 Python 搜索路径最前面，保留已有路径。进入仓库后原样执行。 |
| `RUN` | 填含 `run.json` 的实验目录。示例使用第 2.2 节训练完成的双帧模型。使用已有单帧模型时换成对应目录，再重新设置 `POLICY`。 |
| `POLICY="$RUN/best_ema"` | 使用验证集 `val/action_mse` 最低的 EMA。保留完整的 `best_ema/` 目录。 |
| `POLICY="$RUN/latest.pt"` | 使用最近一次保存的 EMA。首次启动在连接设备前生成 `last_ema/`，后续复用，断点更新后自动重新转换。 |
| `dev can0`、`-details`、`-statistics` | 填实际接口名，如 `can0` 或 `can1`。后两项显示接口配置与计数。换接口时，预览和执行命令也要加对应的 `--robot.interface=can1`。 |

也可直接填 `POLICY="$RUN/last_ema"`。同目录有 `latest.pt` 时会核对缓存。真机执行要求 `metrics.jsonl` 中有该断点**同一步**的 `val/action_mse`，转换时会写入 `last_ema/evaluation.json`。缺少对应验证记录时仅可预览。跨机器使用已转换的模型只需复制 `run.json` 和完整的 `last_ema/`。

**使用 E10**　完成上面的环境设置后，执行下方命令切换到 [Placo 环境](environments/README.md#e10-本地逆解) 和末端权重。首次安装见链接。J7 用户可跳过。

```bash
source .venv-piper-ik/bin/activate
RUN=outputs/pick_place-D-ee-abs-seed42
POLICY="$RUN/latest.pt"  # 或 "$RUN/best_ema"
command -v lerobot-rollout
```

**以下命令仅用于单独连接 P02。** 确认 P01 未接入、没有其他控制程序。接口为 `DOWN` 时执行下方命令。若已开启，确认状态为 `UP`、`ERROR-ACTIVE`、1 Mbit/s，且当前模式不含 `LISTEN-ONLY`。

```bash
sudo ip link set dev can0 type can bitrate 1000000 listen-only off &&
  sudo ip link set dev can0 up &&
  ip -details -statistics link show dev can0
```

| 参数 | 可选值与本步要求 |
|---|---|
| `dev can0`、`type can`、`bitrate 1000000` | 三处接口名保持一致。类型用 `can`，PiPER 总线速率固定为 `1000000` bit/s。 |
| `listen-only` | `off` 正常收发，**仅限单独连接 P02**。`on` 只听，用于双臂示教。此开关只决定接口模式，真机动作还需单独授权。 |
| `up` / `down` | `up` 启用，`down` 关闭。只有接口关闭时才修改配置。`&&` 表示前一步成功才继续，最后用 `-details -statistics` 核对配置和计数。 |

### 3.2 先只预测

[Guided RTC 预览](configs/inference/piper_flowdp3_rtc.yaml) 读取相机和 P02 反馈，不使能、不回位、不发送动作。

预览和真机默认采用 **16/8/4**。每次预测 16 步，队列剩 8 步时用新观测请求下一次预测，取剩余动作的前 4 步引导新动作块。控制频率为 10 Hz，通常每 8 步（0.8 秒）重规划一次。推理期间继续执行旧队列，新动作块接管时跳过已过期的步。实际执行步数会随推理延迟变化。

**双帧时序**　观测每 100 ms 更新。第 8 拍重规划使用第 7、8 拍，第 16 拍使用第 15、16 拍。开始和暂停恢复后先等两帧新观测，通常多等 100 ms。预热、暂停、回位和上一轮的帧不会带入新一轮。双帧权重须附带标注观测和动作索引的 `sampling.json`，旧版从上一拍开始预测的双帧权重需要重训。

```bash
lerobot-rollout --config_path=configs/inference/piper_flowdp3_rtc.yaml \
  --policy.path="$POLICY" --robot.single_arm=true --duration=60
```

| 预览参数 | 可填值与默认行为 |
|---|---|
| `--config_path` | 两份只预测配置任选其一。`configs/inference/piper_flowdp3_rtc.yaml` 为 Guided RTC（D 组），[configs/inference/piper_flowdp3.yaml](configs/inference/piper_flowdp3.yaml) 为同步预测（B 或 D 组）。均支持单帧和双帧，要求每帧 2,048 个矢量点、10 Hz。 |
| `--policy.path` | 用第 3.1 节的 `"$POLICY"` 覆盖 YAML 默认路径。绝对或相对模式随权重读取，无需添加训练参数 `--joint-mode`。 |
| `--robot.single_arm` | `true` 表示只接 P02 且 CAN 为正常模式（本例），`false` 为只听模式（预览默认值，要求 `LISTEN-ONLY`）。两种预览都不发送动作。 |
| `--duration` | 每轮预测的时长上限，填有限的非负秒数。`60` 表示 60 秒，默认 `0` 表示不限时。 |
| `--strategy.task_id` | `0` 抓取放置（默认）、`1` 堆叠、`2` 开抽屉。必须与 `run.json` 一致，换任务时显式填写，例如 `--strategy.task_id=1`。 |
| `--robot.interface`、`--robot.workspace` | CAN 接口名和工作区 JSON 路径，默认 `can0` 和 `data/runs/v03/workspace.json`。标定 ID 和点数须与训练一致。 |
| `--robot.output` | 日志根目录，默认 `data/inference`，程序自动新建 `shadow_*` 子目录。 |
| `--device`、`--fps` | 本项目的 PiPER 推理只接受 `cuda` 和 `10`，两份配置都已设好。 |

<details>
<summary>预览和真机共用的推理参数（按需展开）</summary>

命令行按 `--字段名=值` 覆盖 YAML，例如 `--strategy.warmup=5`。以下默认值来自本项目提供的配置。RTC 专用参数不用于同步预测。

| 参数 | 可填值与默认行为 |
|---|---|
| `--strategy.warmup` | 正整数，正式预测前的预热次数，默认 `5`。 |
| `--strategy.visualize`、`--strategy.gpu_geometry`、`--strategy.use_cudnn` | 各填 `true` 或 `false`，依次控制四画面窗口、GPU 几何处理和 cuDNN。配置依次为 `true`、`true`、`false`。按本文窗口按键操作时保留可视化。 |
| `--strategy.cuda_graphs` | 同步预测配置为 `true`，可设为 `false`。Guided RTC 必须为 `false`。 |
| `--inference.queue_threshold`、`--inference.rtc.execution_horizon` | RTC 队列阈值默认 `8` 步，引导前缀长度默认 `4` 步。均为正整数，须满足 `1 ≤ 前缀步数 ≤ 队列阈值 < 16`。 |
| `--inference.rtc.prefix_attention_schedule` | 控制前缀过渡区间的引导权重。`ZEROS` 在该区间取零，`ONES` 取一，`LINEAR` 线性衰减，`EXP` 指数衰减。配置为 `EXP`。 |
| `--inference.rtc.max_guidance_weight` | 引导权重上限，填有限正数，配置为 `10.0`。 |

</details>

单击四画面窗口，按 **空格** 开始预测，每轮最多 60 秒。**R** 清空队列并返回等待，**Q** 退出。

查看 `data/inference/shadow_*/summary.json`，核对 `link.tx_delta` 为 0，检查漏帧和超时计数 `missing_slots`、`expired_slots`。只做预览时直接跳到[结束与回放](#playback)。

**E10 检查**　蓝线是模型预测的夹爪中心轨迹。RTC 的 16 步和引导前缀均保留 10 维。启动时，程序根据工作区 `T_E_G` 的平移和旋转，在 [URDF](configs/robot/piper_description/piper_no_gripper.urdf) 的临时副本里将夹爪中心 `gripper_tcp` 固定到 `link6`。

每次动作出队时，程序以本帧实测角为中心，用 URDF 速度上限乘以 0.1 秒得到各轴单步范围（J1–J5 约 ±28.648°，J6 约 ±17.189°）。该范围与 SDK、URDF 关节限位取交集，按 0.001° 向内取整。Placo 在这个范围内联合求解六轴角度，所有迭代共用同一范围。下一帧根据新反馈重新计算，不补走上一步的差额。

**末端残差仅用于诊断。** 程序用量化后的关节角做正解，记录夹爪中心与模型目标的位置差 `ik_mm` 和旋转差 `ik_deg`。即使偏差较大，只要其余检查通过，程序仍会采用受关节约束的近似解。真机零点、标定和跟踪误差另计。

若目标到肩部的距离超过连杆与工具长度之和，程序会在求解前拒绝该步。无可用关节范围、求解失败、结果非有限、关节越界或单步变化超限时也会拒绝。范围内的目标仍可能无法精确到达，程序不做避障。

若 `status.ik_failed` 非零，先看 `predictions.jsonl` 的 `dispatch_error`、`ik_mm`、`ik_deg` 和 `ik_delta_deg`。只预测会清队列重新取样。正式执行会中止本轮并请求停止，不重发旧目标。**本机这组 E10 权重在归档验证中出现过拒绝，先排查再考虑真机执行。**

<a id="piper-execution"></a>

### 3.3 真机执行

**运行下方命令后，机械臂会在按空格前自动回位。** [执行配置](configs/inference/piper_flowdp3_execute.yaml) 默认禁止动作，命令中的 `--robot.allow_motion=true` 会授权本次执行。程序没有避障规划。退出只预测程序后，先核实人员隔离、完整路径、夹爪间隙、独立急停和恢复措施。条件未满足时停在只预测阶段。

| 阶段 | 当前配置 |
|---|---|
| 启动或按 R 回位 | 速度 10%，J1–J6 为 `[-0.3, 0, -0.6, -3.8, 12.6, 0]°`，到位后夹爪调至 5 mm |
| 按空格开始推理 | MOVE J 位置速度模式，J7、J7-REL 和 E10 均为 100%，Guided RTC 按 10 Hz 下发 |
| 推理与回位共用 | 夹爪力矩参数 1000（1.0 N·m） |

**推理时速度比例会生效。** 录制使用[松灵高跟随模式](https://github.com/agilexrobotics/piper_sdk/blob/master/asserts/double_piper.MD)，该模式忽略速度比例。两边字段相同，实际运动速度可能不同。

<details>
<summary>已确认现场条件后，展开真机启动命令（会运动）</summary>

```bash
lerobot-rollout --config_path=configs/inference/piper_flowdp3_execute.yaml \
  --policy.path="$POLICY" --robot.allow_motion=true
```

| 真机执行参数 | 可填值与当前执行配置 |
|---|---|
| `--config_path` | 本步使用 `configs/inference/piper_flowdp3_execute.yaml`，要求交互式 Guided RTC 和 D 组权重。只预览请用第 3.2 节的命令。 |
| `--policy.path` | 沿用已通过预览的 `"$POLICY"`。若预览后同步了新的断点，先重新预览。 |
| `--robot.allow_motion` | `false`（默认）拒绝启动真机执行。**`true` 授权运动，按当前配置启动时就会回位**。 |
| `--robot.single_arm` | 布尔值。真机配置已设为 `true`，要求只接 P02 且 CAN 正常收发。`false` 会拒绝执行。 |
| `--strategy.task_id`、`--duration` | 任务填 `0` 抓取放置（默认）、`1` 堆叠、`2` 开抽屉，与权重一致。时长填非负有限秒数，默认 `0` 不限时，正数到时按正常结束流程处理。 |
| `--robot.interface`、`--robot.workspace`、`--robot.output` | 分别填 CAN 接口名、标定 JSON 和归档根目录。默认 `can0`、`data/runs/v03/workspace.json`、`data/inference`。与预览保持一致。 |
| `--robot.speed_percent`、`--robot.home_speed_percent` | J7 推理速度和各模式回位速度，各填 `1` 到 `100` 的整数百分比，执行配置分别为 `100` 和 `10`。 |
| `--robot.ee_speed_percent` | E10 推理单独使用，填 `1` 到 `100` 的整数百分比，执行配置为 `100`。 |
| `--robot.gripper_effort` | 推理和回位共用，填 `0` 到 `5000` 的整数，每单位 0.001 N·m。执行配置为 `1000`，不可留空。 |
| `--robot.home_on_start` | `true` 启动时回位（当前配置），`false` 跳过启动回位。按 R 回位仍使用配置的目标。 |
| `--robot.home_joint_deg`、`--robot.home_gripper_width_mm` | 回位目标须成对设置。前者按 J1–J6 填六个有限角度，例如 `'[-0.3,0,-0.6,-3.8,12.6,0]'`，单位为度。后者填非负毫米数，当前为 `5`。均须在 SDK 限位内。 |
| `--strategy.pause_on_focus_loss`、`--strategy.save_episode` | 各填 `true` 或 `false`，分别控制窗口失焦暂停和保存实验轨迹。当前均为 `true`。 |
| `--strategy.save_queue_capacity` | 写盘队列容量，填 `1` 到 `128` 的整数，当前为 `16`。 |

表中的数值范围是程序接受的输入范围。改变速度、力矩或回位目标前，需重新确认现场安全条件和完整运动路径。

</details>

<a id="piper-live-keys"></a>

**一轮操作**　等“等待开始” → 空格开始 → 空格正常结束 → 等“标记结果” → S 成功或 F 失败 → 确认回程安全后按 R → 等“等待开始”再开下一轮。

- **空格** 正常结束时停止取新动作，机械臂仍会执行最后一个目标。出现“复核停稳”时，等提示解除后再按键。
- **启动或 R 回位完成后**，若到位标志波动，界面进入“等待停稳”（`SETTLING`）。程序只读复核，最多等 5 秒。重新到位并连续停稳 200 ms、位姿仍在容差内时恢复 `READY`，需要重新按空格。等待期间的按键不会排队。位置超差仍需按 R，复核超时、失去使能或控制模式异常会锁定。
- **P 或窗口失焦** 请求暂停。确认已暂停后，按 P 继续，或按 R 放弃本轮并回位。切回窗口不会自动继续。**P 不能代替急停。**
- **Q / Esc** 退出。若显示“动作锁定”，停止尝试恢复或回位，按现场规程接管。退出程序和关闭 CAN 都不会自动让机械臂失能。

正常结束、暂停、回位和关节标定共用[关节停稳阈值](lerobot-main/src/lerobot/robots/piper/follower.py)。连续 200 ms 内，每个关节的电机反馈速度绝对值须 ≤ 0.1 rad/s，角度最大值与最小值之差须 ≤ 0.2°。这些阈值只用于判断停稳，目标跟踪、回位到位和校零精度仍分别检查。若已使能时出现异常位移，请停止真机操作并排查原因。

回位和锁定日志保存在 `data/inference/execution_*/motion.jsonl`，可按 `last_episode` 查找最近一轮，核对关节和夹爪的发送与确认时间、状态反馈和锁定原因。已标记的实验结果保持不变。

<a id="playback"></a>

### 3.4 结束与回放

程序退出、现场已接管且接口无人使用后，关闭本次开启的 `can0`。

```bash
sudo ip link set dev can0 down
```

| 参数 | 可填值与用途 |
|---|---|
| `dev can0 down` | `can0` 换成本次实际启用的接口名。`down` 关闭该接口，`up` 会重新启用。只回放已有文件时跳过此命令。 |

```bash
python -m visual
```

| [回放参数](visual/README.md) | 可填值与默认行为 |
|---|---|
| 不加参数 | 在本机启动播放器并打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)，可选择录制或推理轨迹。按 Ctrl+C 关闭服务。 |
| `--runs-root`、`--inference-root` | 分别填原始录制和真机归档的根目录，默认 `data/runs` 和 `data/inference`，下方应有任务和轨迹目录。 |
| `--port` | 整数 `0` 到 `65535`，默认 `8765`。端口被占用时填 `0` 自动分配，按终端打印的地址打开。 |
| `--open` / `--no-open` | 二选一开关，分别为自动打开或不打开浏览器。默认启动服务时打开，导出 HTML 时不打开。 |
| `--recording`、`--inference`、`--dataset` | 最多选一种数据源。前两项分别填单条录制或真机推理的 `episode_XXXXXX/` 目录。第三项填含 `meta/piper.json` 的导出任务目录，例如 `data/datasets/task_000_pick_place`。 |
| `--serve` | 开关。指定 `--recording` 或 `--inference` 时，加它按需播放，省略则导出 HTML。未选数据源时默认启动服务。不能与 `--dataset` 或 `--output` 同用。 |
| `--episode` | 仅用于 `--dataset`，填从 `0` 开始的有效数据集片段序号，默认 `0`。一条示教可能切成多段，不能直接填原始轨迹名。 |
| `--start`、`--stop` | 指定数据源后可填整数帧号，起始帧包含、结束帧不包含。默认从 `0` 到末尾，须满足 `0 ≤ start < stop ≤ 总帧数`。 |
| `--near`、`--far` | 深度色标的近端和远端，单位为米，默认 `0.2` 和 `1.0`，须满足 `0 < near < far ≤ 65.535`。 |
| `--workspace` | 推理轨迹匹配的工作区 JSON。省略时优先读轨迹内的 `calibration.json`，再尝试 `data/runs/v03/workspace.json`。 |
| `--output` | 导出时填尚不存在的 `.html` 文件路径，例如 `visual/outputs/trial_003.html`。省略则在 `visual/outputs/` 自动命名。 |

真机实验保存在 `data/inference/task_000_pick_place/episode_XXXXXX/`。用 `metadata.json` 查看结果，用 `frames.parquet` 对照观测状态和已提交的动作目标。两者时间戳不同，目标值不代表实际到位。播放器从 RGB、深度和状态重建四画面，单帧绘图见 [paint](paint/README.md)。

E10 回放仍记录实际提交的 7 维动作。用 `planned_ns` 对照 `data/inference/execution_*/ik.jsonl` 中的原始 10 维 `candidate`、逆解 `candidate_j7`、量化结果 `limited_action` 和已发送的 `sent_action`。

<a id="single-frame-benchmark"></a>

<details>
<summary>历史参考 · 单帧离线延迟</summary>

2026-12-20，RTX 4060 Laptop，D/J7 随机权重，128 个归档时隙。RTC 队列更新延迟 P50 为 125.21 ms，P95 为 126.12 ms。该测试不含实时相机和机械臂执行，详见 [实验记录](daily.md#log)。

</details>
