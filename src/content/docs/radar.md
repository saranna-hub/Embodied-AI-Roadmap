---
title: 每日研究记录
description: "从更新日期直达课程、作者来源和代码变更。"
sidebar:
  order: 3
---

[全部课程](/Embodied-AI-Roadmap/catalog/) · [EGO 学习路线](/Embodied-AI-Roadmap/ego/) · [内容与复现进度](/Embodied-AI-Roadmap/status/) · [最近提交](https://github.com/saranna-hub/Embodied-AI-Roadmap/commits/main/)


## 2026-12-30｜视频帧血缘与标签回读

[EGO 视频 VFR→CFR 帧血缘与 LeRobot 回读](/Embodied-AI-Roadmap/02-data-engineering/ego-video-cfr-frame-lineage-contract/)：区分媒体 PTS 和真实曝光，显式保留逐视角源帧 ID、重复帧 mask 和标签 revision；独立 CPU 合成 MP4 实际编解码及侧车负例通过，真实 LeRobot/GPU/设备复测待做。

## 2026-12-29｜鱼眼双目手部射线与透视裁剪

[鱼眼双目手部重建：虚拟透视裁剪、射线三角化与误差门控](/Embodied-AI-Roadmap/03-perception/fisheye-hand-ray-perspective-crop/)。核查公开论文摘要与 OpenCV 鱼眼几何，独立推导虚拟相机旋转和射线最小二乘；5类 CPU 合成检查通过，真实设备、论文网络及 GPU 未复现。补充错时、弱视差、错误针孔反投影的反例。

## 2026-12-25

- **手部位姿进阶。** [HOT3D 双手身份、掩码与评测](/Embodied-AI-Roadmap/03-perception/hot3d-hand-identity-mask-evaluation/)：核查 HOT3D loader、TIME_CODE 最近邻门控与挑战评测 19 点、每10帧抽样；新增覆盖率及身份交换合成反例与两张图。上次 PR #38 的 build、阻断式全站 HTML audit、deploy 成功，线上日志确认 Aria Gen2、POEM-v2、Fast-RUA 和头手技能联合页及配套 SVG。真实 GPU/动捕复测仍待做。

## 2026-12-24

- **数据工程进阶。** [Aria Gen2 多设备时钟、曝光及世界系对齐](/Embodied-AI-Roadmap/02-data-engineering/aria-gen2-clock-exposure-world-contract/)：区分 SubGHz 时钟映射、相机曝光配对与空间配准；新增整数纳秒、映射缺口、重复帧、运动误差 CPU 合同和两幅原理图。真实 VRS 与硬件独立参考未复测。

## 2026-12-23

- **从原始数据到双手。** [多相机与 IMU 对齐、LeRobot 回读](/Embodied-AI-Roadmap/02-data-engineering/ego-pipeline/) · [头戴定位 30 项与 29 天核查](/Embodied-AI-Roadmap/03-perception/ego-head-tracking/) · [HOT3D 单双视角、左右手和遮挡](/Embodied-AI-Roadmap/03-perception/ego-hands/)。
- **动手做。** [手腕错时计算器与 Python 实验](/Embodied-AI-Roadmap/03-perception/ego-wrist-lab/) · [灵巧手回放](/Embodied-AI-Roadmap/04-human-to-robot/ego-retargeting/) · [双臂取放与插接](/Embodied-AI-Roadmap/05-control/mobile-dual-arm/)。
- **拓展。** [19 项 EGO 研究及练习](/Embodied-AI-Roadmap/02-data-engineering/ego-reading/)。本次实跑部分为合成几何测试，真实数据复测待做。

- **手部位姿进阶。** [EgoSurgHands：双头校正、绝对位置与覆盖率](/Embodied-AI-Roadmap/03-perception/egosurghands-jrn-metric-audit/)；作者报告与独立 CPU 合成反例分开记录，真实数据与 GPU 复现待验证。

- **补记 PR #37。** [POEM-v2](/Embodied-AI-Roadmap/03-perception/poem-v2-multiview-hand-source-debug/) · [Fast-RUA](/Embodied-AI-Roadmap/04-human-to-robot/fast-rua-robot-use-agent/) · [头手与技能联合路线](/Embodied-AI-Roadmap/03-perception/ego-head-hand-agent-skills-research-2026/) 已合并，前次 Actions build/audit/deploy 成功，但三页缺少逐页线上 curl 证据。此次尝试补齐，不宣称 GPU 或真机复现。

## 早期记录

日期按北京时间归档。有编号的项目使用合并日期，点编号可见具体改动。其余按原始课程记录归档。完整正文、原始来源、证据边界与实验条件见每篇文章。

| 日期 | 更新内容 |
| --- | --- |
| 2026-12-22 | [EventVLA 夹爪事件](/Embodied-AI-Roadmap/01-foundations/vla/eventvla-contact-supervision/) [#34](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/34) |
| 2026-12-21 | [Awaken-HI 共享运动专家](/Embodied-AI-Roadmap/04-human-to-robot/awaken-hi-shared-motion-expert/) [#33](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/33) |
| 2026-12-20 | [Ego-MINT 行为对齐](/Embodied-AI-Roadmap/04-human-to-robot/ego-mint-behavior-token-alignment/) [#32](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/32) |
| 2026-12-19 | [ProBE 配置适配](/Embodied-AI-Roadmap/05-control/probe-configuration-adaptation/) [#31](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/31) |
| 2026-12-18 | [Web-VLA 动作预训练](/Embodied-AI-Roadmap/04-human-to-robot/web-vla-internet-action-pretraining/) [#30](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/30) |
| 2026-12-17 | [Anneal 第一视角标注](/Embodied-AI-Roadmap/03-perception/anneal-world-model-ego-annotation/) [#29](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/29) |
| 2026-12-16 | [TATE 遥操作锚定](/Embodied-AI-Roadmap/04-human-to-robot/tate-teleoperation-anchored-transform/) [#28](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/28) |
| 2026-12-15 | [GLA 多视角潜动作](/Embodied-AI-Roadmap/01-foundations/vla/gla-mvp-lam-v2/) [#26](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/26) · [指令写回与 KV 缓存](/Embodied-AI-Roadmap/01-foundations/vla/instruction-writeback-kv-cache/) [#27](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/27) |
| 2026-12-14 | [EE-VLA 多视角边缘](/Embodied-AI-Roadmap/01-foundations/vla/edge-expert-vla/) [#24](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/24) · [WM4VLA 执行时序](/Embodied-AI-Roadmap/01-foundations/world-models/wm4vla-execution-aligned-foresight/) [#25](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/25) |
| 2026-12-12 | [Gaia-VLA 末端射线](/Embodied-AI-Roadmap/01-foundations/vla/gaia-vla-end-effector-rays/) [#23](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/23) |
| 2026-12-11 | [PIVOT 部署经验](/Embodied-AI-Roadmap/05-control/pivot-trfo-deployment-experience/) [#22](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/22) |
| 2026-12-10 | [ActionCap 运动标注](/Embodied-AI-Roadmap/02-data-engineering/actioncap-log-motion-caption/) [#21](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/21) |
| 2026-12-09 | [DC-HIL 与残差强化学习](/Embodied-AI-Roadmap/05-control/dchil-vra-residual-rl/) [#20](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/20) |
| 2026-12-08 | [TRACE 执行失败检测](/Embodied-AI-Roadmap/05-control/trace-attention-failure-detection/) [#19](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/19) |
| 2026-12-07 | [SpecWAM 草拟与修正](/Embodied-AI-Roadmap/01-foundations/world-models/specwam-draft-correct-decoding/) [#18](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/18) |
| 2026-12-06 | [SteerUMI 采集策略](/Embodied-AI-Roadmap/02-data-engineering/steerumi-policy-guided-collection/) [#17](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/17) |
| 2026-12-05 | [CREST 完成事件](/Embodied-AI-Roadmap/01-foundations/vla/crest-completion-event-memory/) [#16](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/16) |
| 2026-12-04 | [CamAct 相机运动](/Embodied-AI-Roadmap/04-human-to-robot/camact-camera-motion-masked-flow/) [#15](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/15) |
| 2026-12-03 | [PICES 动作时域](/Embodied-AI-Roadmap/05-control/pices-perturbation-adaptive-horizon/) [#14](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/14) |
| 2026-12-02 | [π₀.₅ 欧拉步进误差](/Embodied-AI-Roadmap/01-foundations/vla/pi05-euler-accuracy-stability/) [#13](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/13) |
| 2026-12-01 | [DataForgeVLA 合成动作](/Embodied-AI-Roadmap/02-data-engineering/dataforgevla-synthetic-video-action-contract/) [#12](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/12) |
| 2026-11-30 | [VLA-MOPD 在线蒸馏](/Embodied-AI-Roadmap/01-foundations/vla/vla-mopd-on-policy-distillation/) [#11](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/11) |
| 2026-11-29 | [EgoLAM 头手解耦](/Embodied-AI-Roadmap/04-human-to-robot/egolam-head-hand-latent-action/) [#10](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/10) |
| 2026-11-28 | [SLA 空间对齐](/Embodied-AI-Roadmap/01-foundations/vla/sla-spatial-continual-pretraining/) [#9](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/9) |
| 2026-11-27 | [EgoStudy 动作分量](/Embodied-AI-Roadmap/04-human-to-robot/egostudy-scaling-action-components/) [#8](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/8) |
| 2026-11-26 | [A3-VLA 交互注意力](/Embodied-AI-Roadmap/01-foundations/vla/a3-vla-attention-alignment/) [#7](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/7) |
| 2026-11-25 | [TacInno 触觉创新量](/Embodied-AI-Roadmap/01-foundations/vla/tacinno-tactile-innovation/) [#6](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/6) |
| 2026-11-24 | [InteractVLA 几何引导](/Embodied-AI-Roadmap/05-control/interactvla-soft-time-geometric-guidance/) [#5](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/5) |
| 2026-11-23 | [MonoTag 地图与米制尺度](/Embodied-AI-Roadmap/02-data-engineering/monotag-slam-metric-atlas-validity-source-audit/) [#4](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/4) |
| 2026-11-22 | [Open-HumanWAM 50K](/Embodied-AI-Roadmap/01-foundations/world-models/open-humanwam-50k-scaling-goal-source-audit/) |
| 2026-11-21 | [HubEgo-100K 的 RGB 与 IMU](/Embodied-AI-Roadmap/02-data-engineering/hubego100k-rgb-imu-curation-training-contract/) [#2](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/2) · [IMU 单位公式校正](/Embodied-AI-Roadmap/02-data-engineering/hubego100k-rgb-imu-curation-training-contract/) [#3](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/3) |
| 2026-11-19 | [EgoForce 前臂定位](/Embodied-AI-Roadmap/03-perception/egoforce-forearm-ray-solver-source-guide/) |
| 2026-11-17 | [EgoActionBench 双手原子动作](/Embodied-AI-Roadmap/02-data-engineering/egoactionbench-dense-atomic-actions-source-audit/) |
| 2026-11-15 | [HiFi-UMI-2K](/Embodied-AI-Roadmap/02-data-engineering/hifi-umi2k-action-video-contract/) |
| 2026-11-12 | [EgoHand](/Embodied-AI-Roadmap/03-perception/egohand-dinov3-soma-camera-qc/) |
| 2026-11-06 | [MCAP 到 LeRobot v3](/Embodied-AI-Roadmap/02-data-engineering/mcap-lerobot-v3-temporal-action-contract/) |
| 2026-10-17 | [π₀ 公式校正](/Embodied-AI-Roadmap/01-foundations/vla/pi0/) [#1](https://github.com/saranna-hub/Embodied-AI-Roadmap/pull/1) · 初始学习目录 |


## 2026-12-27｜EGO 双腕多视角研究

新增 [EgoWrist + EgoHandBench 课程](../03-perception/egowrist-egohandbench-multiview-world-pose/)。重点：head+dual-wrist RGB互补观测；WiLoR token多视角融合；VGGT-Ω相机轨迹初始化与腕相机attachment refinement；EgoHandBench将7个数据集统一MANO/针孔相机、固定split并对漏检加惩罚。代码状态已核查：EgoWrist仓库仍为coming soon。


## 2026-12-28｜Kalibr 时间外参可观性与静止手漂移

[Kalibr 进阶：时差符号、运动退化、独立留出验证](/Embodied-AI-Roadmap/02-data-engineering/kalibr-offset-observability-contract/)。补充官方角速度相关初始化、连续时间目标、一维秩亏反例、5组 CPU 合成验证及 LeRobot 源索引合同；原版与真实硬件标定未执行。


## 2026-12-30｜视频帧血缘与标签回读

[视频 VFR→CFR 与 LeRobot 回读](/Embodied-AI-Roadmap/02-data-engineering/ego-video-cfr-frame-lineage-contract/)：独立合成 MP4 测试本地通过；12月30日 CI 因缺少 ffmpeg 失败，尚未部署。


## 2026-12-31｜多目手部鲁棒融合与置信度

[多视角手部鲁棒融合、3D协方差与腕部6DoF不确定性](/Embodied-AI-Roadmap/03-perception/ego-hand-robust-fusion-uncertainty/)：核查 Simon、Lee-Civera 与 Anipose 官方方法和接口；新增内点拒绝、视差退化、共享头姿误差传播、95%椭球校准、数据有效性合同及六类独立 CPU 合成验证。真实数据、原版 MATLAB、GPU 和腕部6DoF完整协方差实现尚未复现。

> 2027-01-01 回查：12月31日 [Actions 52886220604](https://github.com/saranna-hub/Embodied-AI-Roadmap/actions/runs/52886220604) 的 FFmpeg 依赖修复、阻断式全站审计、部署及视频血缘/手部融合专项线上检查均通过，12月30日未部署状态已解除。


## 2027-01-01｜掌面坐标系与腕部6DoF协方差

[MANO 根参数、掌面帧和跨关节6D协方差](/Embodied-AI-Roadmap/03-perception/ego-palm-frame-mano-wrist-contract/)：构建左右手语义帧、拒绝几何退化、区分 MANO transl 与真实腕点，推导 9×9→6×6 协方差并讨论遮挡插值。独立 NumPy 六项合成测试通过（4000次采样，95%椭球实际覆盖约94.7%）；未执行原版 MANO、真实设备或时序插值验证。


## 2027-01-02｜SHaRe 双目度量手重建与因果时序细化

[SHaRe：显式深度、双眼表面锚点、MANO 时序修正与出画复位](/Embodied-AI-Roadmap/03-perception/share-stereo-causal-hand-refinement/)：核查 2026-12-30 论文和官方公开推理接口、非商业许可；补充世界系滤波负例、深度回退和前缀一致性。独立 NumPy 六项合成测试通过，未运行官方 GPU、权重或真实设备。
