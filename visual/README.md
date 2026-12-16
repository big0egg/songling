# PiPER 四画面轨迹回放

本机可直接用浏览器打开 [30 秒真机录制](outputs/replay.html)，按空格开始播放。文件位于 `/home/mecx/songling/visual/outputs/replay.html`。页面已包含整段数据、渲染和播放逻辑，复制这一份 HTML 即可离线查看，无需服务器或 GPU。原始录制和生成文件均由 Git 忽略。

| 上排左侧 | 上排右侧 |
|---|---|
| RGB 彩色画面 | RGB-D 深度对齐后叠加到彩色画面 |
| **下排左侧** | **下排右侧** |
| P02 基座系采样点云，颜色表示高度 | 矢量点云，红点为参考点，连线按长度着色 |

下方两图的视角联动。参考点取自同一帧的 `state[12:15]`。当前的 300 帧样例使用诊断标定，红点代表控制器末端 E。使用已验收抓取中心标定的录制时会标注 G。两种情况下都直接使用原始存档点和位移，兼容 512 和 2048 点。

## 操作

| 控件 | 操作 |
|---|---|
| 空格或播放按钮 | 播放、暂停，播放结束后再按可重播 |
| 左右方向键或前后帧按钮 | 暂停并逐帧检查 |
| 进度条、Home、End | 定位到指定帧、首帧或末帧。帧号从 0 开始 |
| 倍速与循环 | 0.25×、0.5×、1×、1.5×、2×，可循环 |
| 拖动下方任一画面、滚轮 | 两幅点云同步旋转、缩放 |
| R、双击点云或复位按钮 | 重置两个视角 |

可以在文件地址末尾追加 `#48`，让播放器从序号 48 开始。输出中的播放器显示采样序号，播放节奏由实际时间戳决定。切换到其他浏览器标签时会自动暂停。

## 生成其他回放

在项目根目录执行。现有 `lerobot-cuda` 环境已包含所需的 NumPy、Pillow 和 PyArrow。独立安装时使用 Python 3.10+ 和 [requirements.txt](requirements.txt)。生成器复用 [paint/frames.py](../paint/frames.py)，请保留两个同级目录。生成后打开 HTML 不需要 Python 环境。

~~~bash
conda activate lerobot-cuda
cd /home/mecx/songling
REC=data/runs/episode_0c2adcb80826441f86a57eda28efd0d5

python -m visual --recording "$REC" --output visual/outputs/my_replay.html --open
~~~

将 `REC` 换成对应的 `piper-raw-v3` 录制目录。保留其中的 `metadata.json`、`calibration.json`、`frames.parquet`、`rgb/`、`depth/`、`point_cloud/` 和 `vector_distance/`。命令不打开相机、CAN 或机械臂。`--open` 仅在生成完毕后调起浏览器，可省略。

对已经导出的 PiPER v0.3 LeRobot 数据集，指定含 `meta/piper.json` 和 `data/` 的根目录。每次选择一条轨迹，序号从 0 开始，播放器会保留与原始帧号的对应关系。

~~~bash
python -m visual --dataset /path/to/piper_dataset --episode 0 \
    --output visual/outputs/episode_0000.html
~~~

**长录制建议分段导出。** 本机 30 秒样例约 61 MiB，HTML 会一次性载入所选片段。以下命令回放第 40 至 99 帧。`--start` 包含起始帧，`--stop` 不含结束帧。参数均相对于当前录制或选中的数据集轨迹。

~~~bash
python -m visual --recording "$REC" --start 40 --stop 100 \
    --near 0.2 --far 1.0 --output visual/outputs/frames_040_099.html
~~~

默认写入 `visual/outputs/`，已有文件不会覆盖。若要单帧论文图、PDF、PLY、t-SNE 或 action flow，见 [paint 绘图模块](../paint/README.md)。

## 数据与核验

- 原生 Z16 按深度比例和内参反投影，经 `T_C_D` 投到彩色相机。投影重叠时取最近的有效深度，未覆盖处显示黑色。`--near` 和 `--far` 只控制 RGB-D 色标，单位为米。RGB 与叠加图使用 JPEG 存入播放页，定量测量请使用原始数据。
- 逐帧检查标定版本、深度像素、点序、矢量方向和距离。页面保存原始 XYZ 及四维矢量字段的 float32 值。四幅图在同一帧解码后一起刷新。主臂目标缺失不影响有效观测回放。
- 录制中已经标记为无效的观测会在对应时间显示原因，四幅图同时清空。时间回退、损坏的有效帧或标定不一致会终止导出，不会发布半成品。
- 可用 `python -m pytest -q visual/tests` 运行离线测试。测试覆盖深度遮挡、两种点数、非均匀采样间隔、无效帧、LeRobot 轨迹读取以及错误处理。
