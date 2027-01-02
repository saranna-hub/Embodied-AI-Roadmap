---
title: 内容建设进度
sidebar:
  order: 4
description: "六个技术领域的代表课程、待核验选题与实际运行边界"
---

[全部课程](/Embodied-AI-Roadmap/catalog/) 随每次构建更新。下表追踪代表专题与待核验选题，按日期查阅请到 [研究记录](/Embodied-AI-Roadmap/radar/)。

## EGO 复现进度

| 环节 | 已有材料 | 还需要验证 |
| --- | --- | --- |
| [数据处理](/Embodied-AI-Roadmap/02-data-engineering/ego-pipeline/) | VRS 读帧、时间匹配、LeRobot 回读示例 | 真实文件上的解码与回读 |
| [头戴定位](/Embodied-AI-Roadmap/03-perception/ego-head-tracking/) | 30 项方法和实现、29 天调研 | 在同一套自采数据上复测平移、转角及覆盖率 |
| [双手位姿](/Embodied-AI-Roadmap/03-perception/ego-hands/) | HOT3D 公开结果、左右手与遮挡评测设计 | 在公开数据与自采数据上执行模型 |
| [双鱼眼几何实验](/Embodied-AI-Roadmap/03-perception/ego-wrist-lab/) | 本站已运行 Python 合成验证，包含错时与缺检测对照 | 真实传感器的动态精度 |
| [灵巧手回放](/Embodied-AI-Roadmap/04-human-to-robot/ego-retargeting/) | 重定向与关节检查步骤 | 实际运行 Allegro 回放并复核接触 |

| [EgoSurgHands 指标与 JRN](/Embodied-AI-Roadmap/03-perception/egosurghands-jrn-metric-audit/) | 同协议结果与 CPU 合成指标反例 | 受限数据访问、逐文件源码、GPU 与独立精度参考 |

## 01 具身基础模型

| 工作/专题 | 状态 | 入口 |
| --- | --- | --- |
| π₀ | 已上线解读 | [模型架构、Flow Matching](/Embodied-AI-Roadmap/01-foundations/vla/pi0/) |
| Diffusion Policy | 已上线解读 | [动作扩散](/Embodied-AI-Roadmap/01-foundations/imitation/diffusion-policy/) |
| GR00T N1 | 已上线解读 | [双系统 VLA](/Embodied-AI-Roadmap/01-foundations/vla/gr00t-n1/) |
| RDT-1B | 已上线解读 | [Diffusion Transformer](/Embodied-AI-Roadmap/01-foundations/vla/rdt-1b/) |
| π₀-FAST | 已上线解读 | [动作频域 Tokenizer](/Embodied-AI-Roadmap/01-foundations/vla/pi0-fast/) |
| π₀.₅、π₀.₆、π₀.₇ | 已上线解读 | [π₀.₅](/Embodied-AI-Roadmap/01-foundations/vla/pi05-deep/) · [RECAP](/Embodied-AI-Roadmap/01-foundations/vla/pi06-recap-deep/) · [π₀.₇](/Embodied-AI-Roadmap/01-foundations/vla/pi07-deep/) |
| RT-1、RT-2、OpenVLA | 待深读 | — |
| ACT | 已上线解读 | [Action Chunking Transformer](/Embodied-AI-Roadmap/01-foundations/imitation/act/) |
| 强化学习基础 | 待深读 | — |
| Ego4WAM | 已上线解读 | [EGO 数据 scaling](/Embodied-AI-Roadmap/01-foundations/world-models/ego4wam/) |
| InternW0、IronMind、AtomEgo、Zeva-Ego、HABILIS | 需核验 | — |
| Dyna、Gen、世界模型其他家族 | 需核验成员的技术继承关系 | — |

## 02 具身数据工程

| 工作/专题 | 状态 | 入口 |
| --- | --- | --- |
| 原始 UMI | 已上线解读 | [UMI 采集与动作对齐](/Embodied-AI-Roadmap/02-data-engineering/umi/) |
| PolyUMI、HIL-UMI | 需核验 | — |
| EgoDex、EgoVerse、Ego4D、Ego-Exo4D | 待深读 | — |
| 工业数据集 Egocentric-10K、IndEgo、EgoLab | 需核验数据口径 | — |
| 数据手套与触觉：UVTA、DexTouch-WM、Touch2Robot | 需核验 | — |
| LeRobot、MCAP | 已上线解读 | [时序与动作](/Embodied-AI-Roadmap/02-data-engineering/mcap-lerobot-v3-temporal-action-contract/) |
| HDF5、RLDS | 待工程教程 | — |

## 03 感知与重建

| 工作/专题 | 状态 | 入口 |
| --- | --- | --- |
| HaMeR | 已上线解读 | [单帧三维手](/Embodied-AI-Roadmap/03-perception/hamer/) |
| HaWoR | 已上线解读 | [世界坐标手部运动](/Embodied-AI-Roadmap/03-perception/hawor/) |
| MINT | 已上线解读 | [相机与双手联合恢复](/Embodied-AI-Roadmap/03-perception/mint/) |
| Dyn-HaMR、ACE-Ego-Hand | 需核验 | — |
| EgoForce、EgoHand | 已上线解读 | [前臂射线求解](/Embodied-AI-Roadmap/03-perception/egoforce-forearm-ray-solver-source-guide/) · [相机几何](/Embodied-AI-Roadmap/03-perception/egohand-dinov3-soma-camera-qc/) |
| Ego-Exo4D-HM、HandMVNet | 需核验 | — |
| ORB-SLAM3、VINS-Fusion、Basalt、OpenVINS | 已收录对比 | [头戴定位](/Embodied-AI-Roadmap/03-perception/ego-head-tracking/) |
| Depth Anything、物体 6DoF、HOI 与 Affordance | 待专题 | — |

## 04 Human-to-Robot

| 工作/专题 | 状态 | 入口 |
| --- | --- | --- |
| Ego2Robot | 已上线解读 | [Robot-format 数据合成](/Embodied-AI-Roadmap/04-human-to-robot/ego2robot/) |
| UMI-Bridge | 已上线解读 | [动作锚定潜变量](/Embodied-AI-Roadmap/04-human-to-robot/umi-bridge/) |
| HumanEgo | 已上线解读 | [物体中心交互](/Embodied-AI-Roadmap/04-human-to-robot/humanego/) |
| EgoWild2Dex、DexRoam、EgoHumanoid-V2 | 需核验 | — |
| FlashDexRetarget、DexAgent、RAPID、Praxis | 需核验 | — |
| λ₀ / HumanVerse-500、Whole-Body UMI | 需核验 | — |
| Object-centric / Contact-centric 技术比较 | 待专题 | — |

WiLoR 和 Open-AoE 的使用条件见 [手部重定向](/Embodied-AI-Roadmap/04-human-to-robot/ego-retargeting/)。[EgoEngine](/Embodied-AI-Roadmap/04-human-to-robot/egoengine-code-reproduction/) 有独立的代码阅读路线。

## 05 控制与执行

[双臂实践计划](/Embodied-AI-Roadmap/05-control/mobile-dual-arm/) · [执行失败检测](/Embodied-AI-Roadmap/05-control/trace-attention-failure-detection/) · [流式动作解码](/Embodied-AI-Roadmap/05-control/flashvla-streaming-flow-action-decoding/)

## 06 仿真与评测

[EgoSim](/Embodied-AI-Roadmap/06-simulation/egosim-geometry-action-persistent-3d-state-source-guide/) · [LIBERO 泛化评测](/Embodied-AI-Roadmap/06-simulation/minerva-libero-capacity-and-generalization/)

## 如何判断证据

“已上线解读”表示有可阅读的文章。作者报告的数字沿用论文的评测条件。合成实验只检查给定假设下的数学或接口。完整复现需另有环境、数据版本、命令、运行日志和评测输出。[构建与线上检查](https://github.com/saranna-hub/Embodied-AI-Roadmap/actions/workflows/pages.yml) 仅验证页面、公式、资源与工作流中列出的测试。

## 2026-12-23｜多目手部与 Agent 技能调用专题

| 专题 | 已新增 | 真实复现边界 |
| --- | --- | --- |
| [POEM-v2 多目 Mesh 与推理排错](/Embodied-AI-Roadmap/03-perception/poem-v2-multiview-hand-source-debug/) | 源码入口、T_cw/K/手侧合同、训练推理 2×2 排查 | 官方权重/自采 GPU 未跑 |
| [EGO 头手 + Skill4Harness 路线](/Embodied-AI-Roadmap/03-perception/ego-head-hand-agent-skills-research-2026/) | 三条定位基线、联合世界系数据合同与五个同协议实验 | 实验设计，尚未在同一自采数据上验证 |
| [Fast-RUA Agent 工具调用](/Embodied-AI-Roadmap/04-human-to-robot/fast-rua-robot-use-agent/) | Harness/SFT/GRPO、复现及工程边界 | 未执行 GPU/真机 |

## 2026-12-24｜时钟与曝光合同

[Aria Gen2 多设备时钟、曝光及世界系对齐](/Embodied-AI-Roadmap/02-data-engineering/aria-gen2-clock-exposure-world-contract/)：新增官方 Gen2 时钟转换 API 说明、误差预算、两幅 SVG 和独立 Python CPU 验证（本地已通过）；待真实 Pilot VRS、外部时码板和 LeRobot 实际回读。

**2026-12-25｜[HOT3D 双手身份、掩码与评测](/Embodied-AI-Roadmap/03-perception/hot3d-hand-identity-mask-evaluation/)**：按手、视角、时码解析姿态与 mask，区分可见和可用，补充腕部6DoF、覆盖率、左右手交换和短时失败的同协议验证。独立 CPU 合成测试通过，真实数据与 GPU 复测待做。


## 2026-12-26｜EGO 手部接触与多视角标注

[EgoPressure：多视角 MANO、RGB-D 几何拟合与接触压力映射](/Embodied-AI-Roadmap/03-perception/egopressure-contact-mano-multiview/)：新增方法架构、参数与坐标合同、单位陷阱、迁移数据 schema、失败排查及同协议消融设计。论文/官方工具已核查；GPU和原始数据复现尚未执行。


## 2026-12-27｜EGO 双腕多视角与统一评测

| 专题 | 已新增 | 复现边界 |
| --- | --- | --- |
| [EgoWrist + EgoHandBench](/Embodied-AI-Roadmap/03-perception/egowrist-egohandbench-multiview-world-pose/) | MVHT逐关节视角融合、VGGT-Ω初始化、腕相机附着/时间约束、contact顶点、统一评测指标与失败矩阵 | EgoWrist官方代码尚未发布；EgoHandBench可运行评测入口尚待本地执行 |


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
