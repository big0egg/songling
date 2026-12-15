# 第三方来源与改动

## LeRobot

[Hugging Face LeRobot](https://github.com/huggingface/lerobot) 的本地源码位于 [lerobot-main](lerobot-main/)。源码包元数据版本为 0.7.2，原始目录没有可核实的上游 Git 提交。保留原作者的版权声明、[LICENSE 及随附许可](lerobot-main/LICENSE)。

Songling V0.1 增加 PiPER 只读模拟接口、RGB-D 快照、点云处理、数据视图、策略和离线脚本。在策略注册表加入 FlowDP3，将可选的 Praxis 模型改为延迟加载。调整了本地说明和打包数据，使安装包包含编码器许可。上游工作流和缺少实体文件的 LFS 测试样本不在项目发布范围内。

## FlowDP3 点云编码器

从用户本地的 `3D-flow-matching-master/3D-Diffusion-Policy/diffusion_policy_3d/model/vision/` 迁入 `pointnetpp_encoder.py` 和 `ee_relation_pointnetpp_encoder.py`。保留原工程随附的 [MIT 许可和版权声明](lerobot-main/src/lerobot/policies/flowdp3/vision/LICENSE)，Copyright (c) 2024 Yanjie Ze。迁入版本做了格式整理、相邻通道配对长度检查和等价的条件合并。LeRobot 适配层单独实现。运行时不依赖原工程路径。

## 设备

[松灵 PiPER SDK](https://github.com/agilexrobotics/piper_sdk) 和 RealSense SDK 是后续真机集成的依赖。当前 PiPER 离线测试不需要安装这两个 SDK。
