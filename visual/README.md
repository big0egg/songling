# PiPER 录制与推理回放

在项目根目录运行，默认打开本机浏览器。播放器只读已归档文件，不连接 CAN、相机或机械臂，也不运行模型。单帧出图、t-SNE 和 action flow 仍在 [paint](../paint/README.md)。

```bash
conda activate lerobot-cuda
cd /home/mecx/songling
python -m visual
```

默认地址为 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。页面按归档元数据修改时间从新到旧排序。顶部可选择 **真机推理 / 遥操作录制 → 任务 → 轨迹**。按空格播放，切换轨迹后重新按空格。终端按 Ctrl+C 关闭服务。录制新轨迹后重启服务以刷新目录。

- 页面只按需请求当前帧和少量后续帧。服务仅监听本机回环地址，端口冲突时可用 `python -m visual --port 0` 自动选端口。加 `--no-open` 可以只打印地址。
- 默认索引 `data/runs/` 和 `data/inference/` 下的 `task_*/episode_*/` 及早期 `episode_*/`。可用 `--runs-root`、`--inference-root` 指定其他根目录。未完成的推理、嵌套探针和仅含诊断日志的目录不进入列表。
- 本机可直接打开[第 3 轮推理回放](outputs/inference_pick_place_000003.html)和[原有 30 秒录制回放](outputs/replay.html)。后者保留了旧版界面。数据和生成的 HTML 均由 Git 忽略。

## 对比 4、6、8 mm 体素过滤

在项目根目录用 `lerobot-cuda` 环境运行 [visual.voxel](voxel.py)。模块读取一帧原始 RGB 和 Z16，离线重建点云，生成可直接打开的单文件页面。无需启动回放服务。当前电脑可直接打开[第 23 轮推理第 2 号帧的对比页](outputs/voxel-4-6-8mm-023-002.html)。

```bash
python -m visual.voxel --inference data/inference/task_000_pick_place/episode_000023 \
    --frame 2 --blue --roi 右侧圆环 471 302 561 392 --roi 四件全景 263 205 564 386 --open

python -m visual.voxel --recording data/runs/task_000_pick_place/episode_000100 \
    --frame 2 --open
```

- 在左上方 RGB 图拖动框选零件，三列同步放大。左下方是工作区裁剪后的点。每列上方的青色点显示体素过滤结果，下方的黄色点显示全局最远点采样（FPS）结果。勾选 **叠加实拍** 检查孔洞和边缘。
- 各列标题中的全局点数统计整个工作区。图内点数只统计投到 RGB 选区的点。**只看蓝色区域** 按投影位置的颜色估算蓝色零件点数，遮挡和阴影会影响结果。检查其他颜色的物体时关闭该选项。框选及颜色筛选都在采样之后执行。
- 三组共用原始深度、归档对应的标定和裁剪范围，按项目 CPU 算法在每格保留第一个实测点，再对整个工作区采样 2,048 点。候选点不足时该列提示缺少候选点。即使来源为旧版 512 点录制，本页也统一按 2,048 点重算。不会更改录制、训练、推理配置或原始数据。
- `--frame` 为从零开始的原始帧号。`--roi 名称 X0 Y0 X1 Y1` 可重复指定，坐标使用 RGB 原图像素，以左上角为原点，不含右下边界。省略时显示全图。`--blue` 默认勾选蓝色筛选。推理可用 `--workspace` 指定匹配的标定。默认在 `visual/outputs/` 新建文件，可用 `--output` 指定尚不存在的 `.html` 路径。

## 查看指定片段

```bash
python -m visual --serve --inference data/inference/task_000_pick_place/episode_000003
python -m visual --serve --recording data/runs/task_000_pick_place/episode_000001 --start 12 --stop 55
```

`--start` 含起始帧，`--stop` 不含结束帧。第二条命令读取第 12～54 帧。在页面地址末尾加 `#48` 后打开可从第 48 帧开始。序号从零开始。

| 操作 | 效果 |
|---|---|
| 空格或播放按钮 | 播放、暂停，结束后再次播放 |
| ← / →、Home / End | 暂停并逐帧检查、跳到首帧或末帧 |
| 拖动进度条、点击右侧曲线 | 按时间定位，并暂停 |
| 单击 J1～J6 或夹爪所在行 | 切换实测值与目标值的全段对照曲线 |
| 倍速、循环 | 支持 0.25×、0.5×、1×、1.5×、2× |
| 拖动下方任一画面、滚轮 | 两幅点云联动旋转、缩放 |
| R、双击点云或重置视角按钮 | 仅重置点云视角 |

切换浏览器标签页时自动暂停。进度条按归档阶段分色，推理可看到准备、推理、暂停、停止、正常结束等实际出现的阶段。右上角显示整轮结果，故障原因来自归档中的 `motion_lock_reason`。帧率较低时播放会按时间跳到对应帧，逐帧检查请使用方向键。

## 数据如何对齐

| 画面或数值 | 数据来源 |
|---|---|
| RGB、RGB-D | 同一采样行的彩色图和 Z16。用深度比例、内参和 `T_C_D` 投到 RGB 坐标，保留最近的有效深度，空洞显示黑色。`--near`、`--far` 控制色标范围，单位为米 |
| 点云 | 左下为 P02 基座系 XYZ，颜色表示高度。录制读取原有 512 或 2048 点，推理使用归档深度和匹配标定在 CPU 上重建 |
| 矢量点云 | 右下从同帧 `state[12:15]` 指向各采样点，颜色表示距离。红点 G 为抓取中心，诊断标定时显示控制器末端 E |
| 实测、目标 | `state[0:6]` 与 `state[21]` 换算为度和毫米。录制目标取有效的 `target_q` 与 `target_width_m`，推理目标取归档中有效的已下发 `action`，缺失值显示为横线 |
| 时间 | 录制取 `frame_timestamp_ns`，缺失时取 `planned_ns`。推理取 `planned_ns`，保持采样间隔。状态和动作按同一归档行对照，动作可能在观测后才下发 |

推理文件未保存点云。程序优先用 `--workspace` 指定的标定，其次用轨迹目录中的 `calibration.json`，最后使用项目内的 `data/runs/v03/workspace.json`。必须与归档的 `calibration_id` 和深度比例相符。标定不匹配时请指定录制当时的文件。点云使用项目内 LeRobot 的 `PointCloudPipeline`，裁剪、体素筛选和最远点采样均采用对应工作区配置。

播放器保留已标记无效的采样行并显示原因。缺图时清空画面，已有状态和动作仍可查看。推理帧有图但状态缺失或有效点不足时，上排照常显示，下排提示原因。导出时发现标定冲突、时间倒退或未标记的文件损坏会停止写入。RGB 和叠加图为 JPEG 预览，定量测量请读取原始文件。

## 导出可离线打开的单文件

指定数据源并省略 `--serve` 即可导出。未指定 `--output` 时会在 `visual/outputs/` 创建新文件，不覆盖已有文件。加 `--open` 可在完成后打开。单文件包含所选的全部数据和播放器，打开时不需要服务器或 Python。长轨迹建议按需播放或分段导出。

```bash
python -m visual --recording data/runs/task_000_pick_place/episode_000001 \
    --output visual/outputs/demo_001.html --open
python -m visual --inference data/inference/task_000_pick_place/episode_000003 \
    --start 40 --stop 100 --output visual/outputs/trial_003_040_099.html
python -m visual --dataset /path/to/piper_dataset --episode 0 \
    --output visual/outputs/episode_0000.html
```

PiPER v0.3 LeRobot 数据集使用上面的第三条命令，根目录需有 `meta/piper.json` 和 `data/`。页面保留原始帧号，存在 `action_joint` 列时显示关节目标。

录制和数据集回放的基础依赖见 [requirements.txt](requirements.txt)，数据读取复用 [paint/frames.py](../paint/frames.py)。推理回放与完整测试请使用项目的 [lerobot-cuda 环境](../README.md#cuda)。运行 `python -m pytest -q visual/tests` 可验证两类归档、点云重建、时间轴、单文件导出和本机只读接口。接口测试短暂使用本机随机端口。
