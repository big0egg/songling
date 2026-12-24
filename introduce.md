# PiPER × FlowDP3 操作指南

以任务 **0 · 抓取放置（pick_place）** 为例。两台机器使用同一版代码，首次部署见 [环境配置](README.md)。

| 阶段 | 在哪里运行 | 完成后得到 |
|---|---|---|
| [1. 录制](#v03) | NVIDIA 笔记本，双臂示教 | `data/runs/task_000_pick_place/` |
| [2. 训练](#training) | AMD 训练机，离线导出和训练 | 同一目录下的 `run.json` 和 `best_ema/` |
| [3. 推理](#inference) | NVIDIA 笔记本，仅接 P02 | 预测日志或真机实验记录 |

已有权重可直接从 [第 3 节](#inference) 开始。录制和推理的轨迹都可用 [四画面播放器](visual/README.md) 回放。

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

接口为 `DOWN` 时执行下方命令。已开启且模式正确可跳过。若模式不符，先确认没有其他程序使用接口，再执行 `sudo ip link set dev can0 down`。

```bash
sudo ip link set dev can0 type can bitrate 1000000 listen-only on &&
  sudo ip link set dev can0 up &&
  ip -details -statistics link show dev can0
```

确认状态为 `UP`、`ERROR-ACTIVE`、`bitrate 1000000`，且当前模式含 `LISTEN-ONLY`。

### 1.2 录制一条示教

```bash
python -m lerobot.scripts.piper_record --live --task_id 0
```

**空格开始 → 完成示教 → 空格停止 → S 标记成功。** 重复这一流程可连续录制多条。

- 停止后按 **F** 填写失败原因，按 **R** 保留本条并立即重录。
- 录制时按 **P** 只暂停预览，数据继续写入。**Q** 退出，未确认片段记为中断。
- 每条轨迹保存到 `data/runs/task_000_pick_place/episode_XXXXXX/`，按任务递增编号。其他任务见 [任务表](configs/tasks.yaml)。

### 1.3 检查并传输

按 Q 退出并等写盘完成。确认本次开启的接口已无人使用，再关闭并回读。

```bash
sudo ip link set dev can0 down
python -m lerobot.scripts.piper_replay --task_id 0
```

检查有效观测数和动作缺失情况。需要看画面时运行 `python -m visual`。把整个 `data/runs/task_000_pick_place/` 复制到训练机仓库的同一相对路径，保留每条轨迹的图像、标定和 CAN 日志。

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

### 2.1 导出训练集

已有 `data/datasets/task_000_pick_place/meta/piper.json` 和配套数据时，直接跳到 [训练](#first-train)。

```bash
python -m lerobot.scripts.piper_replay --task_id 0 --export
```

默认只导出成功示教，缺失动作处切分轨迹。导出不会覆盖已有目录。追加示教后可改用 `--export data/datasets_v2/task_000_pick_place`，训练时相应增加 `--datasets-root data/datasets_v2`。

<a id="first-train"></a>

### 2.2 训练 D/J7

正式推理使用单帧 D/J7。模型读取 23 维状态和 2,048 个相对夹爪中心的矢量点，一次预测从当前帧开始的 16 步关节角与夹爪开度。

默认留出 `episode_000002` 验证，其余示教用于训练。两侧各需至少一个连续 16 帧的窗口。更换验证轨迹用 `--val-recordings episode_000005`。

**相对关节角实验**复用现有导出数据，无需重新录制或导出。每个动作窗口的 16 步关节目标都减去窗口起始帧的实测 J1–J6，夹爪保持绝对开度。训练脚本仅用训练窗口重新计算关节偏移的均值和标准差。

```bash
RUN=outputs/pick_place-D-J7-REL-seed42
python scripts/train_flowdp3.py --task-id 0 --ablation D --action-key action_joint \
  --joint-mode relative --device cuda --batch-size 80 --seed 42 \
  --wandb-mode online --output "$RUN"
```

单组和消融实验默认每个模型训练 **50,000 步，每 5,000 步验证并滚动覆盖完整断点 `latest.pt`**，等价于 `--steps 50000 --val-every 5000 --save-every 5000`。验证集 `val/action_mse` 创新低时另外更新 `best_ema/`。训练结束或按 `--stop-after` 计划暂停也会保存完整断点。新实验的 `RUN` 目录必须尚未创建。只记录本地指标可改用 `--wandb-mode disabled`。

**绝对关节角对照**用 `--joint-mode absolute`（省略时默认）并换一个输出目录。旧权重按绝对模式加载。两种模式的权重、断点和归一化统计量不能混用，相对模式要重新训练。跨模式比较使用还原后的关节角误差、TCP 误差和 Jerk，归一化 MSE 仅用于同一运行内选优。

| 目的 | 操作 |
|---|---|
| 查看指标 | 读 `$RUN/metrics.jsonl`、`validation-*.png` 和 `joint-jerk-*.png`。W&B 对应 `val/predictions` 和 `val/joint_jerk` |
| 断点续训 | 保持原目录、关节模式、总步数和验证间隔等参数，原命令追加 `--resume`。恢复旧实验时按其 `run.json` 显式指定 `--steps`、`--val-every` |
| 离线评估 | `python scripts/eval_flowdp3.py "$RUN/latest.pt" --device cuda` |
| 送回推理机 | 将 `$RUN/run.json` 和完整的 `$RUN/best_ema/` 一起复制到笔记本的同名目录 |

J7 验证在每个窗口的前 8 步绝对关节角上独立计算三阶差分，按动作采样频率换算成 °/s³。图中对照示教和预测的均方根值，不含夹爪、RTC 切换或机械臂反馈。

<a id="四组点云消融"></a>

<details>
<summary>可选实验 · 四组点云消融与末端动作</summary>

A、C 使用基座系 XYZ，B、D 使用相对夹爪中心的位移与距离。A、B 使用 PointNet++，C、D 使用关系编码器。以下为绝对 J7 对照。相对实验给训练命令加 `--joint-mode relative`，汇总目录改为 `outputs/ablation/pick_place/J7-REL`。末端动作 E10 用 `--action-key action_ee`，不支持相对关节模式。

```bash
python scripts/train_ablation.py --task-id 0 --groups A B C D \
  --action-key action_joint --device cuda --seed 42 --wandb-mode disabled
python scripts/summarize_ablation.py outputs/ablation/pick_place/J7 --groups A B C D --seed 42
```

</details>

<a id="inference"></a>

## 3. 推理

### 3.1 选择权重，核对单臂接线

在 NVIDIA 笔记本上选择与当前标定匹配的 D/J7 权重。下方使用本机已有的训练结果。使用第 2 节新训练的模型时，两台机器先同步代码，再把 `RUN` 换成传回的目录，例如 `outputs/pick_place-D-J7-REL-seed42`。推理自动读取权重中的动作模式。相对模型会给整段预测加回起始实测关节角，RTC 用新观测重新计算旧动作块剩余目标的相对量。下发给机械臂的始终是绝对 J7 目标。

```bash
cd /home/mecx/songling
conda activate lerobot-cuda
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
RUN=outputs/pick_place-D-J7-seed42-20261223-204259
ls "$RUN/run.json" "$RUN/best_ema/model.safetensors" "$RUN/best_ema/evaluation.json"
ip -details -statistics link show dev can0
```

**以下命令仅用于单独连接 P02。** 确认 P01 未接入、没有其他控制程序。接口为 `DOWN` 时执行下方命令。若已开启，确认状态为 `UP`、`ERROR-ACTIVE`、1 Mbit/s，且当前模式不含 `LISTEN-ONLY`。

```bash
sudo ip link set dev can0 type can bitrate 1000000 listen-only off &&
  sudo ip link set dev can0 up &&
  ip -details -statistics link show dev can0
```

### 3.2 先只预测

[Guided RTC 预览](configs/inference/piper_flowdp3_rtc.yaml) 读取相机和 P02 反馈，不使能、不回位、不发送动作。

```bash
lerobot-rollout --config_path=configs/inference/piper_flowdp3_rtc.yaml \
  --policy.path="$RUN/best_ema" --robot.single_arm=true --duration=60
```

单击四画面窗口，按 **空格** 开始预测，每轮最多 60 秒。**R** 清空队列并返回等待，**Q** 退出。

查看 `data/inference/shadow_*/summary.json`，核对 `link.tx_delta` 为 0，检查漏帧和超时计数 `missing_slots`、`expired_slots`。只做预览时直接跳到[结束与回放](#playback)。

<a id="piper-execution"></a>

### 3.3 真机执行

**运行下方命令后，机械臂会在按空格前自动回位。** [执行配置](configs/inference/piper_flowdp3_execute.yaml) 默认禁止动作，命令中的 `--robot.allow_motion=true` 会授权本次执行。程序没有避障规划。退出只预测程序后，先核实人员隔离、完整路径、夹爪间隙、独立急停和恢复措施。条件未满足时停在只预测阶段。

| 阶段 | 当前配置 |
|---|---|
| 启动或按 R 回位 | 速度 10%，J1–J6 为 `[-0.3, 0, -0.6, -3.8, 12.6, 0]°`，到位后夹爪调至 5 mm |
| 按空格开始推理 | MOVE J 位置速度模式，速度 50%，Guided RTC 按 10 Hz 下发 |
| 推理与回位共用 | 夹爪力矩参数 1000（1.0 N·m） |

<details>
<summary>已确认现场条件后，展开真机启动命令（会运动）</summary>

```bash
lerobot-rollout --config_path=configs/inference/piper_flowdp3_execute.yaml \
  --policy.path="$RUN/best_ema" --robot.allow_motion=true
```

</details>

<a id="piper-live-keys"></a>

**一轮操作**　等“等待开始” → 空格开始 → 空格正常结束 → 等“标记结果” → S 成功或 F 失败 → 确认回程安全后按 R → 等“等待开始”再开下一轮。

- **空格** 正常结束时停止取新动作，机械臂仍会执行最后一个目标。出现“复核停稳”时，等提示解除后再按键。
- **P 或窗口失焦** 请求暂停。确认已暂停后，按 P 继续，或按 R 放弃本轮并回位。切回窗口不会自动继续。**P 不能代替急停。**
- **Q / Esc** 退出。若显示“动作锁定”，停止尝试恢复或回位，按现场规程接管。退出程序和关闭 CAN 都不会自动让机械臂失能。

<a id="playback"></a>

### 3.4 结束与回放

程序退出、现场已接管且接口无人使用后，关闭本次开启的 `can0`。

```bash
sudo ip link set dev can0 down
python -m visual
```

真机实验保存在 `data/inference/task_000_pick_place/episode_XXXXXX/`。用 `metadata.json` 查看结果，用 `frames.parquet` 对照观测状态和已提交的动作目标。两者时间戳不同，目标值不代表实际到位。播放器从 RGB、深度和状态重建四画面，单帧绘图见 [paint](paint/README.md)。

<a id="single-frame-benchmark"></a>

<details>
<summary>历史参考 · 单帧离线延迟</summary>

2026-12-20，RTX 4060 Laptop，D/J7 随机权重，128 个归档时隙。RTC 队列更新延迟 P50 为 125.21 ms，P95 为 126.12 ms。该测试不含实时相机和机械臂执行，详见 [实验记录](daily.md#log)。

</details>
