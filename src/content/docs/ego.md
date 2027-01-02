---
title: "EGO 数据处理与手部位姿"
description: "从多路鱼眼原始视频和惯性测量恢复世界坐标中的双手，逐级检验训练标签。"
sidebar:
  order: 1
---

**先拍一个能看出错在哪儿的片段。** 左手按住桌角，左右转头，保持左手不动。然后让右手穿过左手上方，遮挡后再分开。第一段检查世界系是否稳定，第二段检查左右手身份和遮挡恢复。没有独立真值时，这两段能帮助定位问题，只能说明一致性。

[直接做转头实验](/Embodied-AI-Roadmap/03-perception/ego-wrist-lab/) · [看双手精度对照](/Embodied-AI-Roadmap/03-perception/ego-hands/) · [检索全部课程](/Embodied-AI-Roadmap/catalog/)

## 六节实操

每一步都保留上一层的原始索引。排错时沿着同一只手、同一个曝光时刻往回查。

| 顺序 | 学习任务 | 交付物与检查方式 |
| --- | --- | --- |
| 01 | [多路画面和 IMU 怎样对齐](/Embodied-AI-Roadmap/02-data-engineering/ego-pipeline/) | 一条可回读的记录。随机选一帧，从 LeRobot 行号查回各路相机帧、时间差与原图。 |
| 02 | [从双鱼眼 VIO 到四目定位](/Embodied-AI-Roadmap/03-perception/ego-head-tracking/) | 保存在线和离线两版头部轨迹，标出断点、参考坐标系、平移和转角误差。 |
| 03 | [佩戴者双手识别与三维姿态](/Embodied-AI-Roadmap/03-perception/ego-hands/) | 在原图回投每只手的关节。分别统计他人手误收、交叉时换手、出画和遮挡。 |
| 04 | [转头为什么会让手腕漂移](/Embodied-AI-Roadmap/03-perception/ego-wrist-lab/) | 调整时间偏差，跑 Python 双鱼眼实验，解释误差均值和全帧达标率的差别。 |
| 05 | [从人手到灵巧手回放](/Embodied-AI-Roadmap/04-human-to-robot/ego-retargeting/) | 分开验证腕部位姿与手指关节，检查关节限位、指尖残差、接触和穿透。 |
| 06 | [从回放到双臂任务](/Embodied-AI-Roadmap/05-control/mobile-dual-arm/) | 用相同物体与任务切分，对照机器人示范、人类视觉和接触标签的贡献。 |

## 按故障找算法

| 观察到的现象 | 先做一次对照 | 对应课程 |
| --- | --- | --- |
| 图像对齐，手腕仍然重影 | 在各路未拼接的原图上复核标定，画出曝光差随时间的变化 | [时空标定](/Embodied-AI-Roadmap/02-data-engineering/ego-umi-spatiotemporal-calibration/) · [MonoTag](/Embodied-AI-Roadmap/02-data-engineering/monotag-slam-metric-atlas-validity-source-audit/) |
| 单帧手形准确，抓取深度有偏差 | 先锁定裁剪和内参，再比较单目、前臂约束与双目 | [HaMeR](/Embodied-AI-Roadmap/03-perception/hamer/) · [EgoForce](/Embodied-AI-Roadmap/03-perception/egoforce-forearm-ray-solver-source-guide/) · [EgoHand](/Embodied-AI-Roadmap/03-perception/egohand-dinov3-soma-camera-qc/) |
| 头动手也动，短遮挡后手腕跳变 | 固定同一条头姿，替换手部时序模型，按遮挡长度分组 | [HaWoR](/Embodied-AI-Roadmap/03-perception/hawor/) · [MINT](/Embodied-AI-Roadmap/03-perception/mint/) · [Anneal](/Embodied-AI-Roadmap/03-perception/anneal-world-model-ego-annotation/) |
| 视频能播放，训练标签错位 | 检查抽帧前后的物理时间、缺帧掩码和动作起点 | [MCAP 与 LeRobot](/Embodied-AI-Roadmap/02-data-engineering/mcap-lerobot-v3-temporal-action-contract/) · [HiFi-UMI-2K](/Embodied-AI-Roadmap/02-data-engineering/hifi-umi2k-action-video-contract/) |
| 抓取时刻被误标 | 独立标记动作区间、接触事件和夹爪切换，查看错例 | [EgoActionBench](/Embodied-AI-Roadmap/02-data-engineering/egoactionbench-dense-atomic-actions-source-audit/) · [ActionCap](/Embodied-AI-Roadmap/02-data-engineering/actioncap-log-motion-caption/) · [EventVLA](/Embodied-AI-Roadmap/01-foundations/vla/eventvla-contact-supervision/) |
| 人手轨迹好看，机器人回放失败 | 先做运动学回放，对比局部腕动作与工位绝对动作 | [EgoEngine](/Embodied-AI-Roadmap/04-human-to-robot/egoengine-code-reproduction/) · [TATE](/Embodied-AI-Roadmap/04-human-to-robot/tate-teleoperation-anchored-transform/) · [EgoLAM](/Embodied-AI-Roadmap/04-human-to-robot/egolam-head-hand-latent-action/) |

## 进阶实验

[手形与绝对腕位置：EgoSurgHands、JRN 与指标反例](/Embodied-AI-Roadmap/03-perception/egosurghands-jrn-metric-audit/)：冻结主干、分离根平移与相对关节残差，检查跨佩戴者泛化和缺失输出。

## 如何换设备、换数据

对照 [UMI](/Embodied-AI-Roadmap/02-data-engineering/umi/)、[MonoEgo](/Embodied-AI-Roadmap/02-data-engineering/monoego-deep/)、[Ego-OSCAR](/Embodied-AI-Roadmap/02-data-engineering/ego-oscar-deep/) 与 [KIWI](/Embodied-AI-Roadmap/02-data-engineering/kiwi-deep/)，先填一张设备表。记录每路相机模型、快门、时间戳含义、外参版本、左右手定义、可观测的动作和缺失字段。换设备先重做曝光对齐与回投，再判断手部网络是否需要微调。

继续读 [19 项研究与对照练习](/Embodied-AI-Roadmap/02-data-engineering/ego-reading/)。每次只改一个因素，固定原片段、参考时刻、输入相机、允许的先验和评测脚本。分开报告论文结果、合成检查、公开数据复测与自采实测。

## 2026-12-23｜头部6DoF、双手世界系位姿与 Agent 技能调用

**[联合技术调研：VIO/多鱼眼 IMU、POEM-v2/EgoHand/HaWoR、Skill4Harness/Fast-RUA](./03-perception/ego-head-hand-agent-skills-research-2026/)**。从曝光和坐标链到单/多目手部基线，再到任务级技能切分与直接调用 VLA；列出统一数据合同、错误案例和五项同协议验证。源码细读：[POEM-v2](./03-perception/poem-v2-multiview-hand-source-debug/)；Agent：[Fast-RUA](./04-human-to-robot/fast-rua-robot-use-agent/)。

## 2026-12-24｜跨设备时钟进阶

[Aria Gen2 多设备时钟、曝光及世界系对齐](/Embodied-AI-Roadmap/02-data-engineering/aria-gen2-clock-exposure-world-contract/)。按时钟映射→实际曝光差→空间参考三道质量门排查，保留重复帧、映射缺口及原始纳秒索引；附标准库 CPU 验证与真实数据对照设计。

**2026-12-25｜[HOT3D 双手身份、掩码与评测](/Embodied-AI-Roadmap/03-perception/hot3d-hand-identity-mask-evaluation/)**：按手、视角、时码解析姿态与 mask，区分可见和可用，补充腕部6DoF、覆盖率、左右手交换和短时失败的同协议验证。独立 CPU 合成测试通过，真实数据与 GPU 复测待做。


## 2026-12-27｜双腕相机补足 EGO 手部遮挡

[新课：EgoWrist + EgoHandBench](./03-perception/egowrist-egohandbench-multiview-world-pose/)：从头戴/双腕多视角token融合、腕相机附着约束、世界轨迹优化，到漏检惩罚、PA与绝对腕误差分离。先跑统一benchmark，再等待EgoWrist官方代码发布。


## 2026-12-28｜Kalibr 时间外参可观性与静止手漂移

[Kalibr 进阶：时差符号、运动退化、独立留出验证](/Embodied-AI-Roadmap/02-data-engineering/kalibr-offset-observability-contract/)。补充官方角速度相关初始化、连续时间目标、一维秩亏反例、5组 CPU 合成验证及 LeRobot 源索引合同；原版与真实硬件标定未执行。


## 2026-12-29｜鱼眼双目手部射线与透视裁剪

[鱼眼双目手部重建：虚拟透视裁剪、射线三角化与误差门控](/Embodied-AI-Roadmap/03-perception/fisheye-hand-ray-perspective-crop/)。核查公开论文摘要与 OpenCV 鱼眼几何，独立推导虚拟相机旋转和射线最小二乘；5类 CPU 合成检查通过，真实设备、论文网络及 GPU 未复现。补充错时、弱视差、错误针孔反投影的反例。

## 2026-12-30｜视频帧血缘与标签回读

[EGO 视频 VFR→CFR 帧血缘与 LeRobot 回读](/Embodied-AI-Roadmap/02-data-engineering/ego-video-cfr-frame-lineage-contract/)：区分媒体 PTS 和真实曝光，显式保留逐视角源帧 ID、重复帧 mask 和标签 revision；独立 CPU 合成 MP4 实际编解码及侧车负例通过，真实 LeRobot/GPU/设备复测待做。


## 2026-12-31｜多目手部鲁棒融合与置信度

[多视角手部鲁棒融合、3D协方差与腕部6DoF不确定性](/Embodied-AI-Roadmap/03-perception/ego-hand-robust-fusion-uncertainty/)：核查 Simon、Lee-Civera 与 Anipose 官方方法和接口；新增内点拒绝、视差退化、共享头姿误差传播、95%椭球校准、数据有效性合同及六类独立 CPU 合成验证。真实数据、原版 MATLAB、GPU 和腕部6DoF完整协方差实现尚未复现。


## 2027-01-01｜掌面坐标系与腕部6DoF协方差

[MANO 根参数、掌面帧和跨关节6D协方差](/Embodied-AI-Roadmap/03-perception/ego-palm-frame-mano-wrist-contract/)：构建左右手语义帧、拒绝几何退化、区分 MANO transl 与真实腕点，推导 9×9→6×6 协方差并讨论遮挡插值。独立 NumPy 六项合成测试通过（4000次采样，95%椭球实际覆盖约94.7%）；未执行原版 MANO、真实设备或时序插值验证。


## 2027-01-02｜SHaRe 双目度量手重建与因果时序细化

[SHaRe：显式深度、双眼表面锚点、MANO 时序修正与出画复位](/Embodied-AI-Roadmap/03-perception/share-stereo-causal-hand-refinement/)：核查 2026-12-30 论文和官方公开推理接口、非商业许可；补充世界系滤波负例、深度回退和前缀一致性。独立 NumPy 六项合成测试通过，未运行官方 GPU、权重或真实设备。
