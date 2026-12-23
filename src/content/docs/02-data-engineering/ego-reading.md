---
title: "EGO 与 UMI 选读 · 数据、触觉与动作迁移"
description: "从已有采集方式出发选择手部监督、触觉、重定向和世界模型资料。"
sidebar:
  order: 3
---

基础路线可对照 [HiFi-UMI](/Embodied-AI-Roadmap/02-data-engineering/hifi-umi-deep/)、[Ego-OSCAR](/Embodied-AI-Roadmap/02-data-engineering/ego-oscar-deep/)、[Ego2Robot](/Embodied-AI-Roadmap/04-human-to-robot/ego2robot/)、[EgoEngine](/Embodied-AI-Roadmap/04-human-to-robot/egoengine-deep/) 和 [HumanEgo](/Embodied-AI-Roadmap/04-human-to-robot/humanego/)。[重定向实操](/Embodied-AI-Roadmap/04-human-to-robot/ego-retargeting/) 衔接 Open-AoE、RealDexUMI、C2Dex、UniDex 等工作。

如果眼下只有头戴多鱼眼和 IMU，先读 EgoVerse 和 EgoSmith，复查手腕坐标与观测来源，再读 DO AS I DO 和 SiMDex。手套、触觉与策略论文各自解决不同问题。下表把论文或作者实现中的方法与建议做的迁移检查分列。所有条目均为公开资料研读，尚未在自采设备上复现。

## 数据处理、筛选与动作重建

| 原始资料 | 重点读什么 | 换到自采数据时怎么检验 |
| --- | --- | --- |
| [EgoVerse](https://arxiv.org/abs/2604.07607) · [处理代码](https://github.com/GaTech-RL2/EgoVerse) | 作者曾修正 Aria 左右腕和末端朝向，统一采用 `T_ROT_CAM` 约定，并要求每段记录内参。 | 用同一段左右手摊掌数据回放坐标轴。混用新旧处理结果前，重算受影响的腕姿并记录转换版本。 |
| [EgoSteer](https://arxiv.org/abs/2607.09701) · [EgoSmith 管线](https://github.com/egosteer/egosmith) | 读 `hand_frame` 和 `source_frame_observed`。相机系表述时，下一帧手动作表达在当前帧的头相机系。 | 发布的标注不含 RGB 和深度。先用原视频索引恢复图像，分别统计直接观测与插值，再查转头时是否混用两帧相机系。 |
| [DO AS I DO](https://arxiv.org/abs/2606.19333) | 从单目第一或第三人称 RGB 重建手物交互，再重定向到多指机器人。 | 按重建和重定向两段验收。分别检查接触时刻、指尖穿透和目标手关节可达性，避免把视觉贴合当成可执行证明。 |
| [SiMDex](https://lin-nie.github.io/SiMDex/) | 用目标示范召回候选，按腕轨迹、腕旋转和手指动作排序，另用光流复核。作者说明光流复核没有改变训练子集。 | 固定样本量，对照随机采样。另查动作相似但操作目标不同的误匹配，例如拧紧与拧松。 |
| [Data Pyramid for Embodied Manipulation](https://arxiv.org/abs/2607.24744) | 用综述中的五类来源梳理真机、UMI、人类视频、仿真及通用视觉语言数据的监督差异。 | 同为 LeRobot 容器仍需标明动作来源、坐标系和可靠性。按任务验证混合比例，综述不提供通用最优配方。 |

## 手部采集、力反馈与触觉

| 原始资料 | 重点读什么 | 换到自采数据时怎么检验 |
| --- | --- | --- |
| [FSGlove](https://arxiv.org/abs/2509.21242) · [代码](https://github.com/davidliyutong/fsglove) | 手背与手指 IMU 配合 DiffHCal，在 MANO 模型上联合估计手形、关节运动与传感器安装偏差。 | 同一人重戴后复测对指和握拳。手指关节角误差与工位腕部绝对位置误差分开验收。 |
| [DOGlove](https://arxiv.org/abs/2502.07730) | 区分 21 自由度动作采集、线驱动力反馈与指尖振动反馈，追踪命令从哪一端发出。 | 分开保存操作者姿态、机器人接触读数和反馈命令。执行器命令量无法直接作为接触力真值。 |
| [TAG](https://arxiv.org/abs/2603.28542) · [重定向代码](https://github.com/Sage-PhysicalAI/TAG) | 磁感知跟踪手指关节，每指 32 个执行器将机器人末端接触映射为触觉图样。 | 用单点按压逐指核对空间映射和反馈延迟。区分触觉阵列的输出单元数与传感器的独立测量点数。 |
| [H-Tac 数据与 TTP 预训练](https://github.com/BeingBeyond/TTP) · [论文](https://arxiv.org/abs/2607.01067) | H-Tac 提供人类触觉与动作数据，TTP 研究如何将人类触觉预训练迁移到灵巧操作。 | 作者仓库核查时只列出小样本下载。先验证接触时间、通道排列和幅值标定，完整数据可得性需另核。 |
| [CAAT](https://mrjiangjm.github.io/caat/) | 用接触状态调节视觉和触觉注意力，比较当前触觉与无接触参考，屏蔽静态背景。 | 保留空载基线并检查温漂。分别测试接近、接触、滑移和释放，避免硬阈值抹掉弱接触。 |

## 从人类动作迁移到机器人

| 原始资料 | 重点读什么 | 换到自采数据时怎么检验 |
| --- | --- | --- |
| [Human-as-Humanoid](https://zgc-embodyai.github.io/Human-as-Humanoid/) | 用同步第一、第三人称视频生成与 PrimeU 控制器对齐的 60 自由度动作片段。 | 只有头戴视角时，先测全臂遮挡和关节可观测性。换本体还需重做动作接口和关节约束。 |
| [HoMMI](https://arxiv.org/abs/2603.03243) | 结合 UMI 与头戴视觉，用宽松的头部动作表达和全身控制器协调视线、移动与双手。 | 分开记录观察方向和末端目标。检查机器人底盘与颈部能否保持操作区域可见。 |
| [TWINS](https://mmurooka.github.io/twins-project-page/) | 穿戴双臂与执行机器人共享关节构型和外形尺寸，同步采集胸部、手臂及夹爪的接触。 | 异构双臂不能沿用关节直传。先检查连杆尺寸、身体接触位置与末端路径偏差。 |
| [EgoScale](https://arxiv.org/abs/2602.16710) | 先在人类动作标注视频上做大规模预训练，再用对齐的人机样本做中间训练。 | 固定机器人数据预算，分开测人类预训练和对齐训练的贡献。验证损失下降需要用目标任务成功率复核。 |
| [Xiaomi-Robotics-1](https://arxiv.org/abs/2607.15330) | 用 UMI 轨迹片段的场景状态变化生成语言标注，再通过后训练对齐机器人及祈使式指令。 | 裸手视频缺少夹爪读数。先验证抓取和释放时刻，再决定哪些片段能提供动作监督。 |

## 世界模型、空间记忆与腕部视角

| 原始资料 | 重点读什么 | 换到自采数据时怎么检验 |
| --- | --- | --- |
| [Dyna-2 技术报告](https://www.dyna.co/dyna-2) | 区分视频和动作联合生成，以及共享主干、分别训练两种预测的规模实验。后者推理时无须生成未来视频。 | 同一训练预算分别测动作成功率与部署时延。厂商报告里的数据规模曲线不能直接外推到其他设备。 |
| [Being-H0.7](https://arxiv.org/abs/2605.00078) | 用未来观测训练后验分支，与仅见当前上下文的先验分支对齐。部署时移除后验分支。 | 以完整录制划分数据集，推理时截断未来帧，检查时序插值是否泄露未来信息。 |
| [AtlasVLA 论文摘要](https://arxiv.org/abs/2608.06729) | 摘要描述了体素哈希的持续空间记忆与记录自身历史和任务进度的工作记忆。 | 先测物体离开视野再返回时的重定位。当前只核到原始摘要索引，完整实现、位姿依赖与漂移处理待核。 |
| [World-to-Wrist · W²-VLA](https://yyyyu120.github.io/W2-VLA/) | 利用全局视图、指令和腕部历史预测未来腕部相机的潜在特征，用于动作生成。 | 这里的腕部指机器人腕部视角。若只有头戴图像，需另测手部裁剪能否替代腕相机，输出也不能当作人腕 6DoF。 |

## 读完做一次回放

选一个“伸手、抓住、转头、放下”的片段，保存原视频索引、相机内外参、手腕参考系、左右手身份、直接观测掩码和接触时刻。先只重投影直接观测点，再开启插值，最后加上机器人约束。每一步记录新增的可用帧数与新增的错误类型，便能区分数据处理、视觉补全和动作重定向各自的影响。

---

[专题路线](/Embodied-AI-Roadmap/ego/) · [下一课 · 从原始数据到 LeRobot](/Embodied-AI-Roadmap/02-data-engineering/ego-pipeline/)
