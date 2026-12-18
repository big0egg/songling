# PiPER 录制与 FlowDP3 推理的 LeRobot 复用评估

2026-12-18 · Songling `54e6488` · 仓库内 LeRobot 0.7.2 · 任务 `pick_place`

## 一、决策摘要

**推荐保留 PiPER 被动录制，继续使用 LeRobot v3 存储训练数据，优先接入 LeRobot 同步推理引擎。** 录制和推理应共用一份传感器读取、时间对齐和点云生成实现。先完成在线只预测，再评估接入完整的 `lerobot-rollout` 控制循环。

| 方案 | 录制与对齐 | 推理与维护 | 结论 |
|---|---|---|---|
| 直接换成两个标准命令 | 标准录制依赖动作发送，现有被动监听流程无法直接接入 | 默认特征筛选会丢掉 PiPER 状态、动作和矢量点云 | 当前不选 |
| 保留专用采集，复用数据集和同步引擎 | 保留原始时间、缺帧、双动作标签和回放核验 | 已用真实权重验证推理一致性，适配工作集中在观测和执行接口 | **推荐** |
| 自建整套录制和推理框架 | 能实现全部项目规则 | 需要自行维护权重加载、归一化、数据集、调度和状态重置 | 重复工作多 |

原生同步引擎可以独立工作，完整的标准命令仍有前置条件。项目不需要再开发一套模型加载器、归一化器或数据集格式。

## 二、当前权重和数据能否接上

本机 `outputs/` 下只有一组 [D-J7 训练记录](outputs/pick_place-D-J7-b80-inference/run.json)。部署验证优先读取 [best_ema](outputs/pick_place-D-J7-b80-inference/best_ema/config.json) 目录，配套加载模型、预处理器、后处理器和统计量。`latest.pt` 用于续训，也是当前 [离线评估脚本](scripts/eval_flowdp3.py#L113) 接收的完整检查点。

| 项目 | 结果 |
|---|---|
| 输入 | 连续两个 10 Hz 观测，状态 `[1,2,23]`，矢量点云 `[1,2,2048,4]`。RGB 用于记录和查看，不进入这个模型 |
| 预处理 | 状态、动作使用训练集均值和标准差。矢量点云保持米制 |
| 动作 | 6 个关节目标角加夹爪宽度，单位 rad、m。模型生成 16 步，策略内部已取 `[1:9]`，返回 8 步 |
| 数据来源 | 两条成功示教，共 837 个时隙，836 个有效观测，755 个可训练帧。7 个连续片段产生 436 个训练窗口、264 个验证窗口 |
| 标定 | 两条示教、当前 [工作区](data/runs/v03/workspace.json) 和训练记录的标定 ID 一致。TCP 仍采用名义值，实际定位精度需另验 |

### 本次离线实测

使用本机 `lerobot-cuda` 环境，Python 3.12.16、PyTorch 2.9.1+cu128，计算设备限定为 CPU。未访问相机、CAN、机械臂或 GPU。

1. **数据核验通过。** 调用项目的 [review 和 observation](lerobot-main/src/lerobot/datasets/piper/replay.py#L73) 回读两条 CAN 日志，复核 P02 状态和 P01 标签。755 个可训练帧全部通过 Z16 深度重建、点云和矢量几何检查。
2. **训练清单和统计量一致。** 本机缺少 `data/datasets/` 导出目录。按现有导出逻辑在内存重建 `meta/piper.json`，SHA-256 与训练记录一致。按 [训练窗口规则](lerobot-main/src/lerobot/datasets/piper/action_selector.py#L133) 重算状态与 J7 动作的均值、标准差，与两个处理器保存值的最大绝对差均为 0。未对训练机上的导出文件做逐字节比较。
3. **同步引擎验证通过。** 严格加载 255,289,337 个模型参数和配套处理器。在三个足够长的连续片段中各取首、中、末三个 16 帧窗口，使用每个窗口的前两帧。每组先重置引擎，逐帧传入已组好的状态和矢量点云。固定相同采样噪声后，第二次 `get_action()` 与双帧直接调用 `predict_action_chunk()` 并反归一化后的第 1 步对比，**9 组 7 维动作最大绝对差均为 0**。未经过标准硬件特征组装和动作下发。
4. **发现三处不兼容。** 按标准 Rollout 的后缀规则筛选当前 PiPER 驱动，保留状态 0/23、动作 0/7。直接调用 `build_dataset_frame()` 只留下状态，遗漏二维点云。调用本地 RTC 兼容性检查明确拒绝 `n_obs_steps=2`。

**当前权重适合作为接口回归样本，暂不用于真机动作。** 训练仅 20 步，验证集只有一条独立示教。[随包评估](outputs/pick_place-D-J7-b80-inference/best_ema/evaluation.json) 在 264 个窗口的 8 步预测上记录了平均 TCP 位置误差 327.7 mm、旋转误差 52.9°、关节 MAE 23.7°、夹爪 MAE 29.3 mm。这些是离线预测与示教目标的差异，未测量真机抓取成功率。本次 9 组对照验证的是两条计算路径的一致性。

## 三、录制程序如何复用

### 保留当前被动录制入口

[标准录制循环](lerobot-main/src/lerobot/scripts/lerobot_record.py#L284) 读取观测和遥操作动作，再调用 `robot.send_action()`，随后写入数据集。没有待发动作时会跳过该帧。PiPER 的主从臂已交换控制数据，电脑只监听 P01 指令和 P02 反馈。两条示教的电脑发送增量均为 0。直接换入口会改变电脑在控制链路中的角色。

保留 [piper_record.py](lerobot-main/src/lerobot/scripts/piper_record.py#L196) 和 [RawEpisode](lerobot-main/src/lerobot/datasets/piper/real_recorder.py#L101) 的原始归档、失败标记、队列溢出记录和结束校验。P01 缺失时仍保留原始无效值和原因，再由离线规则决定能否形成标签。本批 82 个未纳入训练的时隙里，81 个缺目标，1 个区间不完整。直接复用上一条动作会改变这批数据的含义。

### 继续复用已有的 LeRobot v3 导出

[当前导出器](lerobot-main/src/lerobot/datasets/piper/replay.py#L208) 已使用 `LeRobotDataset.create → add_frame → save_episode → finalize`，同时保留 J7、E10 和原始帧索引。训练侧按任务选择动作列，按整条示教划分训练与验证。无需再做一次格式迁移。

[LeRobot 写入器](lerobot-main/src/lerobot/datasets/dataset_writer.py#L202) 用片段内的帧索引除以 FPS 生成标准时间戳。它适合等间隔训练采样。相机、CAN 和主机就绪时刻要继续留在原始档案和辅助字段中。缺帧处分段，避免把时间缺口两边的观测拼进一个窗口。

## 四、推理程序如何复用

| 层次 | 建议 | 关键约束 |
|---|---|---|
| 传感器和观测 | 抽出 PiPER 共用读取模块 | 同一组 RGB-D、P02 完整反馈、统一单调时钟、标定、TCP 和几何计算。把文件写入与采集分离 |
| 特征组装 | 显式传入 `observation.state` 和 `observation.pointcloud_distance` | 校验状态顺序、J7 顺序、形状、单位和有限值。原生 [Rollout 筛选](lerobot-main/src/lerobot/rollout/context.py#L575) 假设电机字段名，且 [组装函数](lerobot-main/src/lerobot/utils/feature_utils.py#L128) 不处理二维浮点点云 |
| 模型与归一化 | 直接复用 LeRobot 的 `from_pretrained` 和 `make_pre_post_processors` | 固定使用同一份 EMA 工件和统计量，避免重复归一化或重新拟合 |
| 单步预测 | 复用 [SyncInferenceEngine](lerobot-main/src/lerobot/inference/sync.py#L94) | 单帧输入时 [FlowDP3.select_action](lerobot-main/src/lerobot/policies/flowdp3/modeling_flowdp3.py#L89) 自带历史，首帧会复制。首个结果仅作预热，断帧后重置 |
| 8 步预测可视化 | 使用同一策略与处理器，显式堆叠双帧后调用 `predict_action_chunk` 一次 | 同次输出用于展示和提取首步，避免另调用一次随机采样造成轨迹和首步不一致 |
| 调度 | 复用 [CycleTimer](lerobot-main/src/lerobot/utils/cycle_timer.py#L353) 的节拍与统计，单独检查截止时间 | 显式设置 10 Hz，框架默认 30 Hz。超时丢弃，跳过错过的时隙，禁止追发积压动作 |
| RTC | 暂缓 | [默认策略约束](lerobot-main/src/lerobot/policies/pretrained.py#L442) 要求单帧，当前模型依赖双帧。不能为通过检查直接把参数改成 1 |
| 完整控制循环 | 延后接入 | [BaseStrategy](lerobot-main/src/lerobot/rollout/strategies/base.py#L70) 会进入动作发送路径。[当前 PiPER 类](lerobot-main/src/lerobot/robots/piper/piper.py#L60) 仅支持模拟，禁止下发动作。在线只预测应保持执行通道断开 |

为降低以后升级 LeRobot 的成本，优先在 PiPER 模块内实现字段映射和观测组装，对通用框架源码的改动保持最小。每次升级后重跑双帧输入、单步输出和数据导出对照。

## 五、录制与推理统一哪一条时间轴

[当前采样器](lerobot-main/src/lerobot/cameras/realsense/rgbd_stream.py#L65) 在 10 Hz 计划时刻前后 20 ms 内选一组未重复的 RGB-D。[动作对齐](lerobot-main/src/lerobot/datasets/piper/synchronizer.py#L100) 从相邻深度帧时刻之间选第一条有效的主臂目标。对 755 个可训练帧逐行比较，得到以下结果。

| 比较 | 帧数 | 对部署的含义 |
|---|---:|---|
| 深度时间晚于 `planned_ns` | 298 / 755 | 原有采样容许向时间轴右侧取图 |
| 相机接收时间晚于 `planned_ns` | 755 / 755 | 如果把原计划时刻直接当决策截止时间，当时这些图像都尚未收到 |
| 相机接收时间晚于 P01 标签源时间 | 748 / 755 | 示教目标常在图像送达前就已出现。标签源时间与实际机械臂运动时刻有区别 |

这些数字反映了采样基准差异，不能据此判定整批数据无效。现有记录只保存被选中的相机帧，未保存的 30 Hz 中间帧无法离线恢复。标准 RealSense 的 [最新帧缓存](lerobot-main/src/lerobot/cameras/realsense/camera_realsense.py#L820) 也无法回查程序调度晚到之前的帧。

### 推荐的统一规则

1. 以单调时钟定义每 100 ms 一次的观测截止时间 `T`。相机缓存保存同一组 RGB-D 的源时间、接收时间和复制完成后的可用时间。P02 缓存保存每组数据的源时间和完整解码后的可用时间。
2. 选取源时间和可用时间都不晚于 `T` 的最新合格图像。对 P02 先按同样条件过滤，再调用 [sample_feedback](lerobot-main/src/lerobot/datasets/piper/synchronizer.py#L16) 插值到深度时刻。右侧反馈可以晚于曝光，前提是整组在 `T` 前已可用。图像过旧、重复、缺失或没有合格反馈时记录原因并中断历史。
3. 用同一标定、裁剪、采样和 TCP 计算 2,048 个矢量点。模型仅接受相邻两个有效决策周期。推理时不读取 P01 作为模型输入。
4. 标签单独定义。留存原始示教，另建带版本号的导出，比较现有曝光对齐和按决策时刻、实测执行延迟对齐的标签。固定验证示教，比较首步误差、8 步误差和有效窗口数。变更标签后重新训练评估，保留旧权重作为基线。

## 六、落地顺序和验收

| 阶段 | 工作 | 验收 |
|---|---|---|
| 1. 离线回归 | 固化本次权重、双帧和字段顺序对照，覆盖缺帧、超时、跨段重置 | 同噪声输出一致，点云不丢失，断帧不沿用旧历史 |
| 2. 共用观测 | 分离硬件接收、观测构造、原始归档，保留现有录制入口 | 同一截止时间下，回放和在线选择相同帧号与 P02 组，任何输入均在截止时可用 |
| 3. 在线只预测 | 目标电脑用真实相机、P02 运行，记录 8 步预测、分段延迟和丢弃原因 | 发送增量为 0，测量曝光到动作就绪的 P50/P95/P99、超时率与有效决策率。沿用 [项目目标](PIPER_FLOWDP3_PLAN.md#L503) 10 Hz、P95 小于 100 ms |
| 4. 决定控制方案 | 补充示教与独立验证，确认实际 TCP、动作顺序、单位、反馈与执行接口 | 首步误差和延迟满足任务预算后，再单独评审真机执行。若同步推理超时，先按分段数据定位瓶颈 |

836 个有效观测的历史记录中，相机源时间到接收的 P95 为 34.45 ms，几何处理 P95 为 29.58 ms，两项逐帧相加后 P95 为 63.11 ms。这里尚未计入等待决策、模型推理和动作检查。目标 GPU 能否稳定达到 10 Hz，仍需阶段 3 实测。

**优先投入共用观测模块和只预测验证。** 现有权重已经证明同步引擎能接入。接下来最有价值的验证是同一时刻录制和推理能否看到同一份观测，以及动作就绪时这份观测已经过去了多久。
