# 第三方来源与改动

## LeRobot

[Hugging Face LeRobot](https://github.com/huggingface/lerobot) 的本地源码位于 [lerobot-main](lerobot-main/)。源码包元数据版本为 0.7.2，原始目录没有可核实的上游 Git 提交。保留原作者的版权声明、[LICENSE 及随附许可](lerobot-main/LICENSE)。

Songling V0.1 增加 PiPER 只读模拟接口、RGB-D 快照、点云处理、数据视图、策略和离线脚本。在策略注册表加入 FlowDP3，将可选的 Praxis 模型改为延迟加载。调整了本地说明和打包数据，使安装包包含编码器许可。上游工作流和缺少实体文件的 LFS 测试样本不在项目发布范围内。

## FlowDP3 点云编码器

从用户本地的 `3D-flow-matching-master/3D-Diffusion-Policy/diffusion_policy_3d/model/vision/` 迁入 `pointnetpp_encoder.py` 和 `ee_relation_pointnetpp_encoder.py`。保留原工程随附的 [MIT 许可和版权声明](lerobot-main/src/lerobot/policies/flowdp3/vision/LICENSE)，Copyright (c) 2024 Yanjie Ze。迁入版本做了格式整理、相邻通道配对长度检查和等价的条件合并。LeRobot 适配层单独实现。运行时不依赖原工程路径。

## FlowDP3 训练与采样

[条件时间网络](lerobot-main/src/lerobot/policies/flowdp3/conditional_unet1d.py) 和 [分段一致性损失与采样](lerobot-main/src/lerobot/policies/flowdp3/consistency.py) 由同一项目的 `model/diffusion/` 和 `policy/flow_dp3.py` 适配，沿用[随附 MIT 许可](lerobot-main/src/lerobot/policies/flowdp3/vision/LICENSE)。保留全局 FiLM 条件、两次可微速度预测、边界 1 和零扩散系数的采样路径，增加动作填充掩码。EMA 使用本地 LeRobot 的实现并对齐原始更新时序。

## 设备

V0.2 在采集笔记本通过 [python-can](https://github.com/hardbyte/python-can) 读取日志，使用[松灵 PiPER SDK](https://github.com/agilexrobotics/piper_sdk) 的 V3 协议解码与正运动学，并用 [RealSense SDK](https://github.com/realsenseai/librealsense) 验证 RGB-D 和深度反投影。版本见[可选依赖](environments/requirements-v02.txt)。现场监听使用系统的 [can-utils](https://github.com/linux-can/can-utils)。仓库不分发上述设备库，V0.1 模拟录制和 AMD 训练环境无需安装这些额外依赖。
