---
title: "EGO 头部6DoF、双手世界位姿与 Agent 调用技能：统一复现路线"
description: "2026-12-23专题：多鱼眼IMU定位、POEM-v2/EgoHand/HaWoR手部建模、世界系误差链、Skill4Harness/Fast-RUA机器人Agent、五项同协议实验"
sidebar:
  order: 18
---

> **研究日期：2026-12-23。** 先读 [头戴多目定位](./ego-head-tracking/)、[EGO 双手](./ego-hands/)、[POEM-v2 源码排错](./poem-v2-multiview-hand-source-debug/)，再读 [Fast-RUA](../04-human-to-robot/fast-rua-robot-use-agent/)。**本页是公开论文与开源接口的技术路线调研，非本站已经跑完全部公开数据或达到5mm的实测报告。**

# 1. 三个方向为什么必须一起研究？

工业 EGO 要把头盔相机中的手变为可执行技能，需要同一条坐标链：

$$
T_{WH}(t)\quad\to\quad T_{WC_i}(t)=T_{WH}(t)T_{HC_i}
\quad\to\quad
p_W(t)=T_{WC_i}(t)p_{C_i}(t).
$$

头部轨迹漂移、相机外参、相机-IMU时间偏移和手腕重建误差会逐级叠加。仅做漂亮的 Mesh 不代表手的**工位绝对位置**可用于训练。Agent 能调用「测量」「对准」「插接」等技能，但其前置条件也必须由高质量空间状态决定。本文把三条链联合定义，而非将 Agent 另起一套与 EGO 不兼容的数据标准。

## 2. EGO 头部6DoF：可复现三档方案

| 方案 | 模型/开源入口 | 适用条件 | 风险与建议 |
| --- | --- | --- | --- |
| OpenVINS | [官方 GitHub](https://github.com/rpng/open_vins) | 单/双目 + IMU，适合标定与误差基线 | 多鱼眼接入前核相机模型和 IMU 时间戳 |
| Basalt | [官方 GitHub](https://github.com/VladyslavUsenko/basalt) | 双目/鱼眼 + IMU 的 VIO/标定参考 | 自采 rig 的相机模型、rolling shutter 和光照不同 |
| ORB-SLAM3 | [官方 GitHub](https://github.com/UZ-SLAMLab/ORB_SLAM3) | 单/双目+IMU，回环建图 | 特征较少、快速转头与动态手遮挡时容易失败 |
| VINS-Fusion | [官方 GitHub](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion) | 传统 VIO 对照与标定调试 | 能跑作者集不意味着适配自采鱼眼，不应直接改文件格式冒充模型已兼容 |
| Tag/固定工位锚点 | [AprilTag](https://github.com/AprilRobotics/apriltag) | 任一 marker 出镜时约束世界原点 | marker 不可见时依赖 VIO，需明确离线/在线结果 |

建议沿**静态 AprilTag 工位世界系 + 双鱼眼 IMU VIO + 离线重优化**三阶段推进：先把 sensor 时钟、相机-IMU 外参和视觉重投影误差在可控数据上验收，再上多目鱼眼，最后对比是否有独立毫米级基准。

### 2.1 时间与外参误差预算

设头盔角速度 \(\omega\)、手腕到相机半径 \(r\)、相机曝光时差 \(\delta t\)：

$$
e_{\mathrm{rotation}}\approx r\omega\delta t,\qquad
e_{\mathrm{translation}}\approx v\delta t.
$$

例如 \(r=0.4m,\ \omega=1rad/s,\ \delta t=10ms\) 时，旋转导致约4mm的几何不一致。这只是量纲估计，没算外参、重建和视觉深度误差；5mm 目标不能只靠单项 ATE 推断能否达到。

### 2.2 同协议头位姿实验

固定同一批多目原始数据、曝光时间、IMU 频率、坐标原点和真值，比较：VINS-Fusion、OpenVINS、Basalt、Tag+VIO。报告 ATE/RPE、平移与旋转分别计算、局部1分钟漂移、失败初始化率、覆盖率、关键帧重定位时延、静态手世界系漂移。尤其要保存输入数据可用性与失败 episode，不能只报成功跑完的序列。

## 3. 双手位姿：五类方法并行对照

| 方法 | 原理/代码 | 输入优势 | 主要边界 |
| --- | --- | --- | --- |
| [HaMeR](https://github.com/geopavlakos/hamer) | 单图 Transformer + MANO 手网格 | 低成本单目基线 | 不保证绝对深度和世界系根位姿 |
| [HaWoR](https://hawor-project.github.io/) | 相机系手部重建 + EGO SLAM + 出画补帧 | 世界系连续手轨迹 | 补帧是预测，不能当独立测量真值 |
| [POEM-v2](https://github.com/JubSteven/POEM-v2/tree/release) | 多相机 Point-Embedded Transformer | 相机数量与相对布局更灵活，输出首相机度量网格 | 依赖有效相机重叠、正确 T_cw 和相机模型 |
| [EgoHand](https://arxiv.org/abs/2610.30293) | 大规模 EGO 训练、SOMA-Hand 与相机线索 | 单视角泛化的研究参考 | 绝对手根精度仍需同协议独立复测 |
| [HOT3D](https://www.projectaria.com/datasets/hot3d/) | 多目 EGO 数据与 object/hand GT | 可用于同协议评测 | 数据许可、硬件模型与工业自采不同 |

**建议先跑：POEM-v2（多目几何）、EgoHand（单视角强基线）、HaWoR（世界轨迹/出画补全）**。不要直接比较不同论文不同数据表格的 MPJPE；在同一数据集固定相机数、输入分辨率、标定、GT来源和有效帧口径。

### 3.1 左右手、身份、遮挡的样本合同

每一帧记录 \`subject_id\`（佩戴者/他人）、\`hand_side\`、\`visibility\`、\`in_frame\`、\`root_pose_valid\`、\`joints_valid_mask[21]\`、\`frame_id\`、\`timestamp_ns\`、\`source_method\` 和 \`confidence\`。出画补齐必须单独记录 \`is_imputed=true\`，不能给同等真值权重。

动态物体遮挡下，两只手可能分别跨多个相机可见：需要每一路相机重新匹配同一只手，跨时序维护佩戴者身份，并对出画后的再入画进行显式重关联。建议至少有三组难例：静止手+转头、左右手交叉、手遮挡/完全出画再入画。

## 4. 让 Agent 直接调用技能：Fast-RUA 与 Skill4Harness

| 路线 | 调用层级 | 训练对象 | 数据来源 |
| --- | --- | --- | --- |
| [Fast-RUA](../04-human-to-robot/fast-rua-robot-use-agent/) | 视觉测量、Python 3D工具、IK/运动控制 | Agent 工具决策 SFT + GRPO | 成功调用轨迹、环境返回、终局奖励 |
| [Emerge-Harness / Skill4Harness](https://arxiv.org/abs/2612.22178) | **每种技能一个专用 VLA expert**，Agent 组合技能 | Skill-level VLA + Agent | 任务轨迹分段、技能标签、Skill rollout 后训练 |
| 通用 Agent + 自定义技能 Registry | 任务、工具、模型协同 | Planner、技能专家、监测/恢复器 | 工序级、接触级、工具反馈和纠正记录 |

Emerge-Harness 论文（2026-12-14）尤其切题：**明确将 task-level demos 切成有起止时间与语义标签的 skill segments，让主 Agent 选择对应专属 VLA expert，再将执行时收集的局部失败/成功段回流训练该技能**。这说明 Agent 不一定减少数据需求，而是让数据生产单位从一个完整长任务转向**可复用的技能片段**。

### 4.1 推荐工业技能 ABI（设计建议，不是某篇论文的标准）

~~~json
{
  "skill_id": "pick_part",
  "version": "1.0",
  "input_schema": {
    "target_object_id": "string",
    "target_pose_frame": "world",
    "required_confidence": 0.9
  },
  "preconditions": ["head_pose_valid", "object_pose_valid", "reachable"],
  "backend": "vla_or_motion_planner",
  "output_schema": ["status", "failure_reason", "final_tcp_pose", "evidence_frames"],
  "timeout_ms": 15000,
  "on_failure": "relocalize_and_retry"
}
~~~

Agent 根据工序目标选择技能；技能接受当前测量与控制约束；Critic 验证执行结果；失败时只重新定位或调用恢复技能。**最后安全许可、力控限制和紧急停止必须由独立控制层管理**，不能依赖 Agent 的语言推理正确性。

## 5. 统一数据管线的最小可执行合同

$$
\mathrm{raw\ MCAP}
\to
\mathrm{sync/undistort}
\to
\mathrm{head\ VIO}
\to
\mathrm{world\ hand/objects}
\to
\mathrm{skill\ segments}
\to
\mathrm{VLA\ and\ Agent\ datasets}.
$$

- **L0 原始索引**：同步多目帧、IMU、真实曝光时间、设备与标定版本。
- **L1 空间标签**：\(T_{WH}\)、\(T_{WC_i}\)、\(\mathrm{hand\_mesh/joints/root}\)、物体6DoF及坐标变换有效性。
- **L2 技能片段**：\`skill_id,start_ns,end_ns,goal,preconditions,postconditions\`，保留失败与空白段。
- **L3 行为/结果**：机器人状态、工具调用、执行轨迹、末端成功验证、接管、失败原因。
- **L4 训练导出**：VLA 通过 LeRobot 输出 image/state/action；Agent 通过 JSONL 输出 observation→tool call→feedback/reward；World Model 输出 state/action→future state。

**同一 episode 可以同时生产 VLA、世界模型和 Agent 数据，但不能将人类手轨迹当作已验证的机器人执行数据。** 人类 EGO 的子技能伪标签要经过几何过滤、可行性验证或仿真验证，并保存生成者、版本和置信度。

## 6. 五项优先实验与可验收结果

| P | 实验 | 核心指标 | Fail 判据 |
| --- | --- | --- | --- |
| P0 | 双鱼眼/IMU 曝光与外参核查 | 时间偏差、重投影、漏帧率 | 错时或未标定视角进入融合 |
| P0 | 头部定位：VIO、Tag+VIO、离线优化 | ATE/RPE、静止手世界系漂移、完整率 | 失锁后仍输出正常 valid=true |
| P0 | 手部：POEM-v2、EgoHand、HaWoR | root mm、MPJPE、PA-MPJPE、遮挡成功率 | PA 很低却假称绝对5mm |
| P1 | EGO 片段→Skill Registry | 原子技能 F1、边界时差、成功状态准确率 | 工序标签泄漏执行后结果 |
| P1 | Agent 技能调用对照：A/B/C | 任务成功率、时延、恢复率、人工介入 | 每组机器人配置/数据拆分不一致 |

**判断次序**：先确认世界系几何可信，再追求动作标注覆盖率，最后验证 Agent 调度收益；不能反过来用 Agent 演示成功的视频遮盖手部位置误差。

## 7. 继续阅读

[时空标定](/Embodied-AI-Roadmap/02-data-engineering/ego-umi-spatiotemporal-calibration/) · [双手及遮挡基线](/Embodied-AI-Roadmap/03-perception/ego-hands/) · [POEM-v2 源码排错](/Embodied-AI-Roadmap/03-perception/poem-v2-multiview-hand-source-debug/) · [Fast-RUA 深度教程](/Embodied-AI-Roadmap/04-human-to-robot/fast-rua-robot-use-agent/) · [EGO 专题入口](/Embodied-AI-Roadmap/ego/)。
