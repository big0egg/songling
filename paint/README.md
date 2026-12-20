# PiPER 真机绘图

从遥操作录制直接画点云和矢量，不需要训练、GPU、CAN 或相机。模块只读取已保存的数据，所有示例都在项目根目录执行。图形布局参考 ManiSkill 的 `visual/`，运行时不依赖仿真环境。

查看整段录制的 RGB、RGB-D、点云和矢量点云，请使用[四画面播放器](../visual/README.md)。原有单帧绘图命令统一使用 `python -m paint.pointcloud`。

| 入口 | 数据 | 状态 |
|---|---|---|
| [pointcloud.py](pointcloud.py) | 真机原始录制、导出的 LeRobot 数据集或单帧缓存 | 已用本机真机录制验证点云和矢量 |
| [tsne.py](tsne.py) | 同一模型的专家和闭环点云特征 | 提取与绘图逻辑已写，训练后联调 |
| [action_flow.py](action_flow.py) | 同一次策略推理的完整求解轨迹 | 记录与绘图逻辑已写，待动作采样器接入 |

## 1. 直接查看真机结果

本机已有两组样例，打开各目录的 `comparison.png` 看四图对比，或双击 `viewer.html` 在浏览器内切换图层、旋转、缩放，悬停读取坐标及矢量分量。HTML 包含全部运行资源，可以单文件复制。浏览器需支持 WebGL。

| 本机样例 | 用途 |
|---|---|
| [第 48 帧对比图](outputs/frame_000048/comparison.png) · [交互图](outputs/frame_000048/viewer.html) | 可见夹爪和托盘，便于看点云结构和矢量起点 |
| [第 150 帧对比图](outputs/frame_000150/comparison.png) · [交互图](outputs/frame_000150/viewer.html) | 控制器末端已离开相机视野，仍能根据反馈显示矢量 |

两组使用同一视角、范围和 0–0.65 m 色标。`paint/outputs/` 和 `data/` 属于本机数据，不随 Git 分发。

**这批数据的标定状态为 `diagnostic`。** 录制时使用 `diagnostic_E_only`，矢量起点是 P02 控制器末端 E。使用原装夹爪示教配置时显示 G。程序始终使用该帧存档的 `state[12:15]`，不会把新的工具偏移重复加到旧数据上。

## 2. 选一帧出图

本机 Anaconda 基础环境已具备绘图依赖。即使终端激活了 `lerobot-cuda`，以下命令也可以直接运行。第 48 帧的序号从 0 开始计数。

~~~bash
cd /home/mecx/songling
PY=/home/mecx/anaconda3/bin/python
REC=data/runs/episode_0c2adcb80826441f86a57eda28efd0d5

"$PY" -m paint.pointcloud --recording "$REC" --frame 48 \
    --vectors 32 --distance-max 0.65 --export-ply \
    --output-dir paint/outputs/review_048
~~~

换一条录制时，将 `REC` 指向含 `metadata.json`、`calibration.json`、`frames.parquet` 以及 `rgb/`、`depth/`、`point_cloud/`、`vector_distance/` 的 `piper-raw-v3` 目录。程序按原始 `frame_index` 查找。主臂目标缺失时，只要观测、反馈和点云有效就可以绘制。无效观测会报告原因。

**每次使用空目录或新目录。** 切换视角可用 `--elev 34 --azim 119`，跨帧比较建议直接复用保存的 `camera.json`。若指定距离上限，该值须覆盖本帧最长矢量。只出静态图可传 `--no-html`，印刷可加 `--dpi 300`。

~~~bash
"$PY" -m paint.pointcloud --recording "$REC" --frame 150 \
    --display-camera paint/outputs/review_048/camera.json --distance-max 0.65 \
    --output-dir paint/outputs/review_150

"$PY" -m paint.pointcloud --frame-data paint/outputs/review_048/frame.npz \
    --vectors 64 --elev 48 --azim 135 --no-html \
    --output-dir paint/outputs/redraw_048
~~~

如果已经导出 PiPER v0.3 的 LeRobot 数据集，传入含 `meta/piper.json` 和 `data/` 的根目录。这里的两个序号都属于**导出后的数据集**，原始帧号和来源轨迹写入 `manifest.json`。此入口要求导出器保留标定、嵌入式 RGB/Z16 PNG 和两组逐点字段。

~~~bash
"$PY" -m paint.pointcloud --dataset /path/to/piper_dataset --episode 0 --frame 3 \
    --output-dir paint/outputs/exported_003
~~~

新机器可用 Python 3.10+ 的独立环境安装 [requirements.txt](requirements.txt)，并安装支持中文的字体，例如 Droid Sans Fallback 或 Noto Sans CJK。绘制点云无需安装 PyTorch、PiPER SDK 或 LeRobot。

~~~bash
python -m venv paint/.venv
paint/.venv/bin/python -m pip install -r paint/requirements.txt
PY="$PWD/paint/.venv/bin/python"
~~~

## 3. 四种视图与数据核验

| 文件 | 读图方法 |
|---|---|
| `01_raw.png`、`01_raw.pdf` | 原生非零深度像素反投影，按彩色相机外参取 RGB。彩色视野以外为灰色 |
| `02_fps.*` | 录制时通过最远点采样保留的全部 XYZ，兼容 512 和 2048 点。蓝色深浅表示基座系高度 |
| `03_overlay.*` | 采样点和按距离排序等间隔抽取的矢量，默认 32 条，最多可选全部点 |
| `04_vectors.*` | 从红色参考点到全部采样点的等比例线段。长度单位为米，颜色对应距离 |
| `comparison.png`、`comparison.pdf` | 四图共用正交视角和等比例坐标轴，下方两图共用距离色标 |
| `viewer.html` | 四种模式共用交互相机。原始点云在展示范围内固定种子抽取至多 40,000 点，采样点和完整矢量全部保留 |
| `frame.npz` | RGB、Z16、S4、XYZ、矢量及距离、标定和来源信息，可脱离原录制重绘 |
| `camera.json`、`manifest.json` | 视角、范围、色标、标定、参考点、展示点数、抽取索引和逐点误差 |
| `raw.ply`、`fps.ply` | 加 `--export-ply` 时生成。前者保留工作区裁剪前的全部非零深度点，含可能的远处噪点。后者按距离着色 |

[帧读取与核验](frames.py) 使用同一帧的原生 Z16、深度内参、深度比例和 `T_B_D` 计算 P02 基座系 XYZ，单位 m。RGB 通过 `T_C_D` 投影到彩色图并取最近像素，遮挡边缘可能串色。当前支持零畸变内参。静态原始图只显示相机展示范围内的点，默认范围覆盖工作区和参考点。

逐点检查录制的 `point_cloud[i]` 和 `vector_distance[i]`。设 `p` 为采样点，`o` 为参考点，四维矢量字段应为 `[p.x-o.x, p.y-o.y, p.z-o.z, ||p-o||₂]`。每个采样点应对应一个独立的非零深度像素。深度重建、位移分量和长度的最大绝对误差分别小于 `1e-5 m` 才出图。图中不重新采样。以上检查衡量数据内部一致性，不代表实际空间精度。

### 离线测试

~~~bash
PIPER_RECORDING="$REC" "$PY" -m pytest -q -s paint/tests
~~~

省略 `PIPER_RECORDING` 会跳过本机录制检查。测试覆盖异视角投色、位移方向、长度、像素匹配、标定篡改、无效观测、缺失动作、Parquet 回读、缓存重绘和各格式输出。本机 300 帧诊断录制的最大深度重建误差约为 `1.81e-7 m`，位移和长度与存档一致。

## 4. 训练后接入 t-SNE

在训练或评估环境导入 [tsne.py](tsne.py) 的函数。由调用方加载训练好的策略、切换到 `eval()` 并使用实际推理的预处理。分别为训练集专家轨迹和闭环记录生成一份缓存。建议按同一决策频率取样，两份数据共用包含权重摘要、EMA 选择及预处理版本的 `model_id`。

~~~python
from paint.tsne import extract_latest, save_features

# 在每个决策批次调用，batch 含当前单帧点云 [B,1,N,C] 或 [B,N,C]
features = extract_latest(policy, batch)
# 汇总同一来源的所有批次后保存，以下数组逐行对应
save_features("expert.npz", features=all_features, episode=episode_ids,
              step=decision_steps, progress=progress, model_id=model_id)
save_features("rollout.npz", features=rollout_features, episode=rollout_ids,
              step=rollout_steps, progress=rollout_progress, model_id=model_id,
              success=rollout_success)
~~~

取 `policy.cloud_encoder` 在拼接状态前的最新一帧输出，形状为 `[N,64]`。每个样本需要轨迹号、决策步、归一化进度 `[0,1]`，成败可用 1、0、−1 表示成功、失败、未知。绘图按进度三等分，在每段内平衡两个来源，再联合拟合 t-SNE。不同模型各自绘制。

~~~bash
"$PY" -m paint.tsne --expert expert.npz --rollout rollout.npz \
    --perplexity 30 15 --seed 42 --neighbors 5 --output-dir paint/outputs/tsne
~~~

每个 perplexity 输出一张包含来源、阶段和闭环结果三个视图的 PNG/PDF，CSV 提供二维坐标和原始 64 维空间中至同阶段专家的平均近邻距离。专家查询排除自身整条轨迹，近邻不足时留空。perplexity 必须小于平衡后的总样本数。

## 5. 训练后接入 action flow

[模型当前接口](../lerobot-main/src/lerobot/policies/flowdp3/modeling_flowdp3.py) 已返回完整 16 步动作。在一次固定观测的推理中用 [FlowTrace](action_flow.py) 记录初始噪声和每个已接受的更新状态。以下为调用位置示意，模块本身不加载权重、不执行动作。

~~~python
from paint.action_flow import FlowTrace
from paint.frames import Recording

frame = Recording(recording_path).frame(frame_index)
trace = FlowTrace()
# 每次更新前记录当前状态以及可选的实际速度场
for t, x, velocity in accepted_step_inputs:
    trace.record(t, x, velocity)
trace.record(final_time, final_state)
trace.save("flow.npz", frame=frame, model_id=model_id, action_key=policy.config.action_key,
           decode=inverse_action_transform, prediction=physical_prediction,
           joint_to_tcp=workspace.target_pose)
~~~

- 每个 `x` 是同一决策的完整 `[16,7]` 或 `[16,10]` 动作块，允许单样本批维。推理时间递增。没有速度记录时每次只传 `t, x`。
- `decode` 将单个 NumPy 动作块逆变换为物理量，保留全部 16 步。`prediction` 传入同一次推理的 16 步物理动作，或传入 Sync 的前 8 步。保存时核对传入的全部步，绘图取 `[0:8]`。旧双帧模型的缓存需要重新生成。
- J7 通过对应的 P02 正运动学及存档工具变换得到 TCP，要求参考点为 G。E10 的前三维已是基座系绝对位置，直接画出，无需累加。可选传入 `measured_tcp`，形状为 `[8,3]`，用于叠加同次决策后实测的 TCP 轨迹。
- 缓存保留完整状态、解码值、位置及可选速度场。绘图选取初始、最接近推理时间中点的真实中间状态和最终状态。灰色箭头表示相邻展示阶段的预测位置变化，颜色对应预测步。当前尚未用训练权重验证这两个训练后入口。

~~~bash
"$PY" -m paint.action_flow --trace flow.npz --output-dir paint/outputs/action_flow
~~~

输出 `action_flow.png`、`action_flow.pdf`、逐次更新的八步位置 `path.csv` 和 `manifest.json`。三个阶段共用场景、视角和坐标范围。
