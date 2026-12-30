---
title: 02 具身数据工程
sidebar:
  order: 1
---

## 先把一段原始数据读对

从 [鱼眼、IMU 与双手到 LeRobot 回读](./ego-pipeline/) 开始。拿到一条记录后，检查时间、投影和缺失标志，再读 [19 项 EGO 研究与练习](./ego-reading/)。手持设备可从 [UMI](./umi/) 开始。完整任务见 [EGO 数据处理与手部位姿](/Embodied-AI-Roadmap/ego/)。

## 专题：EGO/UMI 工位定位与训练数据质量

从设备对比继续读 [双目鱼眼＋IMU＋桌面 AprilTag：时空标定、TCP 世界系位姿、训练标签质检](./ego-umi-spatiotemporal-calibration/)。本篇从 Kalibr、鱼眼 IPPE/PnP、工具外参、时间偏差到 VLA Action Chunk，附两张流程图与可执行合成反例；与 [HiFi-UMI](./hifi-umi-deep/) 和 [MonoEgo](./monoego-deep/) 配合学习。

## 专题：双 Vive Tracker 的工具外参与 TCP 标定

继续阅读 [UMI Tracker 手眼 AX=XB、Pivot TCP 标定与双手 Replay 坐标链](./umi-tracker-handeye-pivot-calibration/)：解释 OpenVR 坐标与时钟、rigid eye-in-hand 的使用边界、Pivot 的可观测性、双手工具独立外参，并用 CPU 合成契约验证接口方向。与上文的相机/IMU 时空标定互补。


## 2026-11-06 新增：MCAP → LeRobot v3 → π₀.₅ 的工业数据契约

**[工业 EGO/UMI 多模态数据工程：设备时钟、曝光时刻、SE(3) 动作语义、v3 Episode、openpi 适配与训练质检](./mcap-lerobot-v3-temporal-action-contract/)**。承接上述 EGO/UMI 外参与时间校准，重点区分 MCAP log/publish time 与真实采样时间、避免未来视觉泄漏、处理不同频率的状态和机器人命令；附两张技术图、独立 CPU 负例验证脚本和从 10 段采集到真机评估的实验路线。**v3 容器不等于旧版 openpi 直接兼容，也不自动从人类视频产生机器人监督。**

## 2026-11-15 新增：HiFi-UMI-2K 真数据到 π₀.₅ 的动作合约

**[HiFi-UMI-2K：六视角视频分片检索、Rot6D 行约定、20D 绝对动作、逐维 Mask 与 π₀.₅ Action Adapter](./hifi-umi2k-action-video-contract/)**。作为 [HiFi-UMI 采集技术深读](./hifi-umi-deep/) 的工程续篇，依据官方数据卡、LeRobot v3 与 openpi 实现明确：如何在多 part 下安全定位一条 episode；为何不能删除无效行再索引 MP4；如何检验 Rot6D“前两行”与常见“前两列”的方向误差；如何避免绝对 next-state 被误作 delta。附两张自绘技术图与 CPU 负例测试，**不把合成验证冒充真实 2000h 数据训练**。


## 2026-11-17 新增：EgoActionBench 双手原子动作语义质量基准

**[EgoActionBench：Left/Right/Both 动作时间线、五阶段人审与 Agent QC、Omin/tIoU/一对一 F1、Qwen3-VL SFT→GRPO 及工业 EGO 标注验收](./egoactionbench-dense-atomic-actions-source-audit/)**。补上 EGO/UMI 数据管线中容易被忽视的**语义标注可评估性**：为什么同一段话覆盖两个原子动作也不能得满分，为什么 0.6 秒中位长度让低帧率视频推理不足，以及为何 GRPO 的提升不能冒充动作策略收益。包含系统图、三轨时间线、可执行纯 CPU 负例。**作者目前尚未开源完整 evaluator、模型与训练脚本；本页明确列出可复现边界。**


## 2026-11-21 新增：HubEgo-100K 万小时 EGO 数据的训练契约

**[HubEgo-100K：真实工作场景的 10,124 小时 RGB/IMU、五存储结构、时间因果、元数据防泄漏和 π₀.₅ 共训设计](./hubego100k-rgb-imu-curation-training-contract/)**。核实 2026-11-16 发布的 [论文](https://arxiv.org/abs/2611.21938) 和 [官方 HF 数据卡](https://huggingface.co/datasets/HubLabs/HubEgo-100K)。重点解析 LeRobot v3 帧级 6D 状态只是**头部加速度与角速度，不是工具动作**；同源录制和人员切分的重要性、iOS/Android 原生 IMU 单位差异，以及离线插值和在线因果的差别。附两张原创 SVG 图和纯 CPU 五项负例；不将受限数据集的发布等同于真实视频下载、模型复现或成功率提升。


## 2026-11-22 续读：EGO 规模化数据如何进入世界动作模型

[Open-HumanWAM 50K 源码级精读](../01-foundations/world-models/open-humanwam-50k-scaling-goal-source-audit/) 连接 EGO 数据治理与机器人后训练：七种子集索引的源片段去重、训练时相机系动作的可信度 Mask、49D/64D 动作 ABI、Goal 在线因果与 RoboTwin 分组评测；对照本节的 [HubEgo](./hubego100k-rgb-imu-curation-training-contract/) 区分“只有 RGB/IMU”与“有可信手动作伪标签”。

## 2026-11-23 新增：MonoTag SLAM 官方源码与米制 Atlas 有效性审计

**[MonoTag 源码级进阶：IPPE 双解判别、尺度可观性、A/B 工位 Metric Reanchor、回溯 PnP、147D 状态 / 12D 腕局部动作与 LeRobot v3 Mask](./monotag-slam-metric-atlas-validity-source-audit/)**。在原有 [MonoEgo 采集入门](./monoego-deep/) 的基础上对照 2026-09 原论文、官方 MonoTag-SLAM 发布、运行哈希和 LeRobot 导出源码，给出两张原创架构图及7组 CPU 正负例。特别区分静止腕标记 1–3mm 精密性与动态绝对腕定位、map_id/revision 及零填充无效标签；不将本地合成测试当成官方 C++ 系统或 VLA 真实复现。

## 2026-12-24｜跨设备时钟进阶

[Aria Gen2 多设备时钟、曝光及世界系对齐](/Embodied-AI-Roadmap/02-data-engineering/aria-gen2-clock-exposure-world-contract/)。按时钟映射→实际曝光差→空间参考三道质量门排查，保留重复帧、映射缺口及原始纳秒索引；附标准库 CPU 验证与真实数据对照设计。


## 2026-12-28｜Kalibr 时间外参可观性与静止手漂移

[Kalibr 进阶：时差符号、运动退化、独立留出验证](/Embodied-AI-Roadmap/02-data-engineering/kalibr-offset-observability-contract/)。补充官方角速度相关初始化、连续时间目标、一维秩亏反例、5组 CPU 合成验证及 LeRobot 源索引合同；原版与真实硬件标定未执行。

## 2026-12-30｜视频帧血缘与标签回读

[EGO 视频 VFR→CFR 帧血缘与 LeRobot 回读](/Embodied-AI-Roadmap/02-data-engineering/ego-video-cfr-frame-lineage-contract/)：区分媒体 PTS 和真实曝光，显式保留逐视角源帧 ID、重复帧 mask 和标签 revision；独立 CPU 合成 MP4 实际编解码及侧车负例通过，真实 LeRobot/GPU/设备复测待做。
