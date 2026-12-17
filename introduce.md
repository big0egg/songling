# PiPER × FlowDP3 使用说明

<a id="v03"></a>
<a id="passive"></a>

## 1. 数据集录制

在 `/home/mecx/songling` 运行。P01 由人示教，P02 跟随执行。电脑只接收数据，`can0` 需已开启硬件 `LISTEN-ONLY`，速率 1 Mbit/s。

### 录制一条轨迹

**诊断试采**用现有标定检查画面和数据。按空格后录制 300 帧，约 30 秒。数据保存在 `data/runs/episode_*/`，仅供回读。

```bash
python -m lerobot.scripts.piper_record --live --diagnostic \
  --workspace data/runs/v03/diagnostic_2048.json \
  --root data/runs --layout bench --slots 300
```

**正式示教**使用 `data/runs/v03/workspace.json`。原装夹爪的两指尖中点 G 沿末端局部 +Z 偏移 142.5 mm，取自装配图标称尺寸。`A01` 是桌面初始布局编号，同一布局可以重复使用。每次开始录制都会创建一条新轨迹。

```bash
python -m lerobot.scripts.piper_record --live \
  --workspace data/runs/v03/workspace.json \
  --root data/runs/pick_place --layout A01
```

| 时机 | 按键与操作 |
|---|---|
| 预览时 | 按空格开始，看到“录制”后再示教 |
| 录制中 | 空格停止。P 暂停或恢复画面，数据继续写入 |
| 停止后 | S 保存成功轨迹，F 记录失败原因，R 保留本次并重录 |
| 退出 | Q 退出，未确认的片段标为中断 |

D435i 以 30 Hz 采集 RGB 和深度，按 10 Hz 保存。每帧以深度时间对齐 P02 反馈，得到 23 维状态。将原生深度反投影到 P02 基座系，在 X [0.03, 0.65]、Y [−0.35, 0.30]、Z [−0.02, 0.35] m 内裁剪，做 8 mm 体素降采样，再用最远点采样（FPS）取 2,048 点。保存 `[2048,3]` XYZ，每个点减去同帧抓取中心并附上距离，生成 `[2048,4]` 矢量点云。诊断模式使用控制器末端作参考。

录制实际使用 `--workspace` 所指 JSON 的 `crop` 参数。新工作区使用[当前配置](configs/pointcloud/workspace_real.yaml)生成，旧的 `diagnostic.json` 仍为 512 点。回读时按各自存档核验。若出现 `queue_full`，该帧未写入，需要检查录制负载并重录。

### 回读与导出

把 `EP` 设为录制结束时终端打印的目录。先回读整条轨迹，检查 `observations`、`sources` 和拒绝原因。需要查看点云时，在命令末尾加 `--frame 48 --plot data/runs/frame48.png`，输出文件名须未被占用。

```bash
EP=data/runs/pick_place/episode_实际编号
python -m lerobot.scripts.piper_replay --episodes "$EP"
```

只导出同一正式标定版本下的成功轨迹。多条轨迹时，在 `--episodes` 后依次列出目录。导出目录必须是新目录。

```bash
python -m lerobot.scripts.piper_replay --episodes "$EP" \
  --export data/pick_place_v1_observed
```

每个采样区间取第一组有效 P01 目标。主臂停发时仍保存观测，默认在缺失处切分训练轨迹。两臂开度在 [−1.00, 0] mm 内归零，保留原始值。两种动作共用同一组目标和修正后的目标开度。

## 2. 训练

**当前已接通数据读取和观测编码，完整训练入口尚未实现。** 计划在 AMD 训练机上使用同一份 LeRobot 数据集分别训练两套 FlowDP3 策略。

| 策略 | 训练标签 | 每步预测内容 |
|---|---|---|
| J7 | `action_joint` | 6 个关节目标角度和夹爪开度 |
| E10 | `action_ee` | 抓取中心位置 3 维、旋转 6 维和夹爪开度 |

两组按原始示教轨迹和布局划分训练集、验证集。同一条示教切出的片段放在同一组。每次输入最近两帧 `observation.state` 和 `observation.pointcloud_distance`，监督窗口为 16 步。每组只选对应的动作列，归一化统计只用训练集计算。

## 3. 推理

**当前动作采样和真机执行尚未接通。** 计划在笔记本上加载所选策略的权重、预处理配置和归一化统计，沿用录制时的标定与点云处理流程。

1. 每 100 ms 更新一次 P02 状态和矢量点云，保留最近两帧。
2. 从模型输出的 16 步中取 `[1:9]`，得到从当前时刻开始的 8 步动作。J7 输出关节目标，E10 输出抓取中心目标。
3. 先离线回放，再在线只预测，核对运动方向、夹爪开合时序和延迟。实机执行需单独验收并授权。
