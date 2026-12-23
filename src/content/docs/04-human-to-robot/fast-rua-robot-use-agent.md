---
title: "Fast-RUA：三维工具调用、短推理 SFT 与在线 GRPO"
description: "机器人 Agent、VLA 技能接口、3D Harness、训练配方、EGO/UMI 数据回流与复现指南"
sidebar:
  order: 20
---

> 来源：[论文 arXiv:2612.06021](https://arxiv.org/abs/2612.06021)、[官方代码](https://github.com/roboterax/Fast-RUA)、[SFT 文档](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md)、[RL 文档](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md)、[安装文档](https://github.com/roboterax/Fast-RUA/blob/main/docs/getting_started/installation.md)。核查于2026-12-23。**本站未运行原版 GPU / 真机复现。**

# 1. 模型到底输出什么？

Fast-RUA 不直接预测连续关节动作，而是让 VLM 生成简短 Python 工具调用，通过 3D 感知和机器人控制 Harness 执行，并读取反馈决定下一轮动作。它属于 **Agent + 几何工具 + 控制器** 路线，和 π₀.₅ 的 Flow Matching 动作专家是互补关系。

![Fast-RUA 系统](/Embodied-AI-Roadmap/diagrams/fast-rua-system.svg)

*图1：依据论文与官方工程重绘。*

| 环节 | 输入 | 输出 | 主要失败因素 |
| --- | --- | --- | --- |
| 视觉 | 外部/腕部 RGB-D、任务指令 | 场景与候选物体 | 遮挡、深度孔洞 |
| 3D Harness | mask、K、相机外参 | 物体 3D 点/抓取目标 | 坐标变换、相机错时 |
| Agent | 历史、工具反馈、当前观测 | 工具调用代码 | 语法、对象混淆、循环 |
| 规划控制 | 目标位姿、限位、当前 TCP | 轨迹、执行回执 | IK 不可达、碰撞 |
| 重规划 | 新观测、失败码 | 重试或切换技能 | 缺乏状态闭环 |

形式化表示：

$$
c_t\sim\pi_\theta(c\mid h_t),\qquad
(s_{t+1},o_{t+1})=\operatorname{Harness}(s_t,c_t).
$$

其中生成的 $c_t$ 是代码/工具调用，不是物理伺服级动作。Harness 回执不属于模型生成 token。

## 2. 3D Harness 的坐标链

相机的像素 $(u,v)$ 和深度 $z$：

$$
p_C=zK^{-1}[u,v,1]^\top,\qquad
p_W=T_{WC}\begin{bmatrix}p_C\\1\end{bmatrix}.
$$

上式齐次坐标变换后取前三维。若要接入头戴 EGO，应增加 $T_{WH}(t)$ 与 $T_{HC}$：

$$
T_{WC}(t)=T_{WH}(t)T_{HC}.
$$

这要求准确曝光时间、IMU 对齐、头姿追踪；**这是工业 EGO 集成扩展，并不是 Fast-RUA 论文声称已经实现的头部定位算法**。

## 3. 短推理 SFT：为什么不是越长越好？

Fast-RUA 使用多仿真环境专家成功轨迹训练模型每轮直接调用正确工具；长 CoT 会在高频任务中增加推理时间和无意义循环。作者同时混入约 50% 带思考的 VQA 教师样本，尽量保留原本视觉语言能力。按数据源分别计算 token 平均交叉熵：

$$
L=0.5L_{\rm robot}+0.5L_{\rm VQA}.
$$

官方 SFT 说明给出学习率 $10^{-5}$、2 epoch、global batch 64、冻结视觉编码器，提供 4B、9B、27B 不同配置。源码路径：[train.py](https://github.com/roboterax/Fast-RUA/blob/main/sft/train.py)、[cotrain.py](https://github.com/roboterax/Fast-RUA/blob/main/sft/cotrain.py)。

## 4. 多轮 GRPO：同初始状态采 8 条轨迹

作者从 SFT 初始化，训练配置中每初始状态采 $N=8$ 条完整 rollout，episode 成功奖励 1、失败 0；按组计算优势：

$$
A_i=\frac{R_i-\bar R_g}{\operatorname{std}(R_g)+\epsilon}.
$$

只对 **Agent 生成的 token** 求策略梯度，不对工具返回和环境观察求梯度。全成功和全失败组相对优势接近零，作者实现有初始状态自适应采样减少重复简单题。官方 [RL README](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md)给出 GRPO 组大小 8、batch 128、默认非 thinking 模式、max_turns=60、LIBERO 多套场景。

![Fast-RUA SFT 和 GRPO](/Embodied-AI-Roadmap/diagrams/fast-rua-detail.svg)

*图2：作者训练原则示意，非本站训练结果。*

## 5. 哪些实验结论可以成立？

论文报告 RoboLab-120 未见任务成功率从工具基线 20.0% 提升到 SFT 42.1%，再到 SFT+RL 50.8%。五项 FR3 真机任务合计从 9/50（18%）提升到 35/50（70%）。这些是作者协议、模型、工具和任务集绑定的数字；不能拿来证明在你们工业插接任务上达到 70%。亚秒级模型工具调用响应也不等于机器人动作执行耗时。

| 指标 | 必须分别记录 |
| --- | --- |
| 感知耗时 | RGB-D 获取、分割、三维估计 |
| Agent 耗时 | prefill、decode、工具代码生成 |
| 工具耗时 | Python 执行、IK、碰撞检查 |
| 实际动作耗时 | 运动轨迹及末端执行 |
| 整体成功率 | 成功/总任务数、超时、恢复次数 |

## 6. 可复现步骤

~~~bash
git clone https://github.com/roboterax/Fast-RUA.git
cd Fast-RUA
pip install -r harness/requirements.txt
export WORK_DIR=/path/to/fast-rua-work
bash scripts/install.sh libero_run
~~~

这是作者公开的环境入口；需要 Linux、CUDA 和模型权重。SFT/GRPO 对 27B 使用多 GPU/多节点。先跑官方单任务仿真并打印每轮代码与工具回执，再执行基准对照，最后才投入 RL 训练。务必保存 git SHA、模型 checkpoint、prompt、场景 seed、工具版本、标定、所有失败 episode。

## 7. 让 Agent 直接调用 VLA 技能的工业扩展

建议建立 Skill Registry，将外部算法及 VLA 作为同级工具：

~~~json
{
  "skill_id": "insert_part_v1",
  "version": "1.0",
  "input": {"target_pose_frame": "base", "object_id": "part-A"},
  "preconditions": ["object_pose_valid", "gripper_holding"],
  "timeout_s": 15,
  "outputs": ["success", "failure_reason", "final_pose"],
  "fallback": "visual_relocalize"
}
~~~

工具生命周期：`perceive → validate → execute → verify → recover`。Agent 选择技能，技能动作由 VLA 或运动学控制器产生，独立安全控制器校验限位。切换设备时先改坐标/工具 adapter，不应重训整套模型。

## 8. EGO/UMI 数据如何生产 Agent 样本？

不要把人类手部轨迹直接伪装成已验证的机器人工具调用。应在同一 episode 中关联：原始视频和 IMU 时间、头/双手世界系位姿及其有效性、工序阶段、接触/抓取状态、工具调用、执行结果、失败原因和纠正片段。真实执行成功标注与模拟生成指令应分开保存 provenance。

**建议的对照实验：** A 纯 VLA；B Agent+传统几何工具；C Agent+VLA 技能；D 加世界状态预测和恢复。固定相机条件、任务布局和成功分母，分别记录成功率、时延、人工工时、恢复效率。

相关阅读：[EGO 头部与手部定位专题](/Embodied-AI-Roadmap/ego/) · [POEM-v2 多目手部重建](/Embodied-AI-Roadmap/03-perception/poem-v2-multiview-hand-source-debug/)。
