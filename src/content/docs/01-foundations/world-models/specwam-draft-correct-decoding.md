---
title: "SpecWAM：缓存感知草稿与单次批量纠正解码"
description: "从 Flow Matching 反向积分、LoRA 蒸馏、双噪声分支到可复现实验与延迟审计"
sidebar:
  order: 43
---

> 2026-12-07 核查：[SpecWAM v1](https://arxiv.org/html/2612.05210v1)（2026-12-03）、[FastWAM 官方工程](https://github.com/yuantianyuan01/FastWAM)、[FasterWAM 官方工程](https://github.com/TeamFasterwam/FasterWAM)、[openpi](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)。未找到可验证的 SpecWAM 专用代码或权重；下文数学契约、CPU 测试及 π₀.₅ 移植计划是本站独立实现设计，不是作者源码或复测结果。

## 1. 为什么十步采样慢，而一步采样又不够？

世界动作模型训练时学习未来视觉与控制的关系。FastWAM 的部署路径可以复用当前观测的视觉特征，不必在每个动作去噪步重新生成未来视频。此时动作专家的串行调用成为瓶颈。若直接将十步 Euler 积分改为一步，大步长会在非线性速度场中产生很大截断误差。另一个方向是以廉价学生给出的结构化动作作为积分起点，而不是纯高斯噪声。

![系统：冻结教师、缓存与双分支](/Embodied-AI-Roadmap/diagrams/specwam-system.svg)

三种流程需要分开理解：直接十步教师；传统猜测后验证（接受原草稿、拒绝则重跑）；本文方法（无论通过与否均执行教师更新后的动作）。本文的检查是连续动作残差启发式，不是语言模型中依据概率比率实现的无偏 speculative sampling。

## 2. Flow Matching 的数学接口

约定动作块 $A\in\mathbb R^{H\times J}$，噪声 $E$ 同形状，条件缓存 $M$ 来自当前观测、语言和状态。训练常用直线路径

$$
X_\sigma=(1-\sigma)A+\sigma E,\qquad
u_\sigma=E-A.
$$

教师学的是条件速度场 $v_\theta(X_\sigma,\sigma;M)$，不是直接输出干净动作。时间从噪声端 1 积分到干净端 0：

$$
X_{\sigma'}=X_\sigma+(\sigma'-\sigma)v_\theta(X_\sigma,\sigma;M).
$$

注意负号和步长使用实际 scheduler 的 sigma，而非未经转换的离散 timestep。举例：干净动作 2、噪声 -1，$\sigma=0.8$ 时 $X=-0.4$，理想速度 -3；一步回到 2。若反向积分写成加号，则会得到 -2.8。

对学生草稿 $D$，保留同一个噪声样本构造两种起点：

$$
X^{D}_s=(1-s)D+sE,\quad
C_s=X^D_s-sv_\theta(X^D_s,s;M).
$$

独立推导：$C_s-D=s(E-D-v_\theta)$。小噪声分支的修改量反映草稿与教师速度的一致性，但不是环境成功概率。速度有误差 $\epsilon$ 时，若理想速度对应真实目标，更新误差为 $(1-s)(D-A)-s\epsilon$；提高噪声可减弱草稿偏差，也会放大教师速度误差。这是教学用局部假设，不是对所有神经网络速度场的保证。

## 3. 学生 Transformer：如何只读最后一层 KV？

论文从已有专家抽取轻量草稿模块，复用最后条件层的缓存。如下是实现时应显式记录的维度（B 为 batch）。

| 张量 | 形状 | 含义 |
| --- | --- | --- |
| K, V | B×S×Dk | 已完成视觉预填充的键值 |
| Z | B×H×d | 可学习动作 query |
| q | B×Jq | 归一化本体状态 |
| Zp | B×(H+1)×d | 动作 query 与状态 token |
| Q | B×nhead×(H+1)×dh | 注意力查询 |
| KVcat | B×nhead×(S+H+1)×dh | 视觉缓存与学生自身 KV 拼接 |
| draft | B×H×J | 一次输出完整动作 |

论文学生宽度 $d=1024$，注意力宽度 $D_k=24\times128=3072$。抽象计算可写作：

$$
Q=Z_pW_Q,\quad K'=[K;Z_pW_K],\quad V'=[V;Z_pW_V].
$$

$$
Y=\operatorname{softmax}(QK'^{\top}/\sqrt{d_h}+B_{\rm mask})V'.
$$

输出需投影回 $d$ 再加残差，经过文本条件与前馈层，最后只读动作 query。实现时位置编码、缓存布局、可见性 mask 和 dtype 都属于 ABI；不能从一层 K 直接推断另一层 V。缓存失效键至少包含教师版本、预处理版本、观察 ID、指令版本和设备状态。不要跨不同观察复用当前帧缓存。

LoRA 将冻结权重的改变量分解为

$$
W'=W+\frac{\alpha}{r}BA,\quad
A\in\mathbb R^{r\times d_{\rm in}},\quad
B\in\mathbb R^{d_{\rm out}\times r}.
$$

论文 Appendix A 给出 rank 64，约 3.3M 可训练参数；这不是总显存或整个模型参数量。训练后可合并 adapter，减少单独矩阵运算。

## 4. 蒸馏数据与训练成本

先冻结教师，离线采样十步教师目标，保存最后条件层 KV、文本、状态和最终动作。不能把人工示教标签悄悄替换为教师标签或反过来。教师生成目标有噪声种子依赖；论文使用固定种子 42。若改成多种子训练，需要设计学生噪声条件，否则相同观察会对应多个目标，简单回归可能平均掉模式。

建议的记录键：episode_id、source_recording_id、obs_index、teacher_sha、scheduler_config、noise_seed、action_schema、norm_stats_hash、cache_layer、dtype、mask 和目标。训练/验证按原始 episode 分组，并单列测试校准数据，避免近邻帧泄漏。

执行前缀权重高于块尾。本站采用下式表达论文的加权回归：

$$
L=\sum_{i=1}^{H}w_i\frac1J\sum_j \rho(D_{ij}-A_{ij}),
\quad \sum_i w_i=1.
$$

$$
\rho(x)=\begin{cases}x^2/2& |x|\le1\\ |x|-1/2& |x|>1.\end{cases}
$$

论文使用 AdamW、学习率 0.0005、batch 16、10 epochs。教师标签生成阶段和学生训练阶段应分别计时；“不足一 GPU 小时”不能理解为从原始数据开始训练全量 WAM。缓存容量也应测算：以 $S=294,D_k=3072$、BF16 为例，单观察单层 K/V 共 $2SD_k\times2=3612672$ bytes（约 3.45 MiB），8 万观察约 269 GiB，尚不含文本和元信息。独立工程建议分 shard 流式加载，保存校验和，避免把所有缓存放进内存。

## 5. 单次教师调用：双分支批处理

![双噪声、检查与回退](/Embodied-AI-Roadmap/diagrams/specwam-detail.svg)

采用论文的低、高噪声 $s_l=0.2,s_h=0.8$。将两种噪声状态沿 batch 轴拼接成 $2B\times H\times J$，同步复制时间与条件，不沿时间或 token 轴拼接，否则两分支会互相注意。教师一次前向返回两份速度，再分别积分到零。对动作维度集合 $\mathcal J$ 排除夹爪，前 $R$ 步取逐步 RMS 的最大值：

$$
g=\max_{i<R}\sqrt{\frac1{|\mathcal J|}\sum_{j\in\mathcal J}(C_{s_l,ij}-D_{ij})^2}.
$$

$$
A^*=\begin{cases}C_{s_l}&g\le\tau\\C_{s_h}&g>\tau.\end{cases}
$$

两分支都不是原草稿。等号走低噪声分支。论文默认用校准分数的 75 分位阈值，但在线重绘率不必等于 25%，因为执行了纠正后状态分布发生变化。在线门控不应读取真实未来或 rollout 终局；夹爪虽不参与上述分数，却必须参与训练、物理限位和独立控制审核。

具体例子：$H=32,R=10$。某动作维度在第 3 步纠正 0.4、第 28 步纠正 1.5，只有第 3 步进入检查。若 3 个运动维度中仅此一维非零，分数为 $0.4/\sqrt3$，而非全块均值。归一化统计改变后阈值也必须重新标定。若实际执行长度改为 24，需要重做校准。

## 6. 工程移植与最小接口

先实现纯函数，不直接修改控制器。输入 draft、noise、cache、两种 sigma、motion_mask、R、tau，输出 selected、branch、score、两份候选及调用计数。参考本仓库 examples/specwam_dual_branch_cpu.py 的标准库实验。

对 FastWAM，先按照官方 README 安装其固定版本环境，下载官方 LIBERO checkpoint 和数据，运行原始评测并保存版本与成功率；在动作专家前增加 cache 导出、草稿训练和 dual-row wrapper。官方工程存在优化后的推理路径，测速必须同时比较同版本、同优化级别。对 openpi，先核对 pi0.py 的 sample_actions 中 prefix cache、后缀 token 和时间条件；移植应复用同一份 prefix KV，对两个后缀行批量计算，不假设 WAM 与 π₀.₅ 的 KV 层、状态输入、scheduler 或 action ABI 完全相同。论文未在 π₀.₅ 上验证。

伪代码：

~~~python
cache = teacher.prefill(observation)
draft = student(cache, state)
x_low = 0.8 * draft + 0.2 * noise
x_high = 0.2 * draft + 0.8 * noise
# batch rows, not sequence tokens
u_low, u_high = teacher.velocity_batch(
    [x_low, x_high], [0.2, 0.8], cache)
low = x_low - 0.2 * u_low
high = x_high - 0.8 * u_high
score = prefix_motion_rms_max(low - draft, R, motion_mask)
chunk = low if score <= tau else high
# Unnormalize and check limits before executing only the prefix.
~~~

对 GPU tensor 使用显式 batch 轴与 per-request where；不能使用 Python 全 batch 的 if，也不能从 GPU 每个去噪步同步到 CPU。固定形状可以使用 CUDA Graph，但缓存、随机数和动作 mask 更新必须保留请求隔离。比较 eager 与 graph 时要冻结同一输入、随机数、dtype、权重及调度器，再比对 draft、score、branch、chunk；不能拿不同 seed 比特比较。

## 7. 延迟与可执行性

独立估算：

$$
T_{\rm old}=T_{\rm prefill}+NT_v+T_{\rm other},\quad
T_{\rm new}=T_{\rm prefill}+T_d+T_{v,2B}+T_{\rm other}'.
$$

单次调用不等于单个样本 FLOPs；两行批次对显存与设备利用率有影响，低端嵌入式设备不保证有同样收益。若前缀计算已经占 70% 延迟，即使动作计算免费，理论上限也只有 $1/0.7\approx1.43$ 倍。必须分别报告预处理、文本、视觉预填充、草稿、批量专家及后处理，测试 warm-up 后 p50/p95/p99，并标注端到端还是仅神经网络。缓存文本限于同一指令；更换子任务要失效。

论文表 1、2 中 FastWAM 在 RoboTwin 2.0 的十步基线 91.30%、SpecWAM 91.24%，直接一步仅 69.35%。与官方教师的最高 23.7 倍加速包含运行时优化，并非纯算法收益；论文 Appendix B 的 FasterWAM eager 分解约为 305.52 到 101.71 ms。全部为论文仿真数据，本站未复测。

## 8. 可复现实验路线

CPU：从仓库根运行 python3 examples/specwam_dual_branch_cpu.py。该脚本验证反向符号、共享噪声、前缀维度、门控边界、单次批量调用及非有限值拒绝。理想速度 oracle 只是数学检查，不是神经网络。

GPU 试验（独立设计）：先选择 LIBERO-Spatial 的两个任务、同一冻结 checkpoint，按 episode 划分教师缓存和验证集；每任务先做 50 个配对 rollout，以至少 3 个学生训练种子重复。第一轮先生成约 2000 条观察缓存，检查 normalized action RMSE、夹爪准确率、p95 延迟和严格最终成功率，若误差无下降先检查时间符号和缓存层，再扩大数据量。随后逐步扩大到 4 套件。

| 对照 | 要隔离的因素 |
| --- | --- |
| 教师 10 步 / 教师 1 步 | 积分步数 |
| 单独草稿 | 学生自身能力 |
| 固定低噪声 / 固定高噪声 | 双分支的必要性 |
| 随机门控（匹配重绘比例） | 分数是否有预测价值 |
| 基于分数双分支 | 完整算法 |
| eager / CUDA Graph（同样输入） | 运行时优化 |
| π₀.₅ 探索 | 跨架构移植，不混入原论文复现 |

对每个场景保存结果配对表，计算成功率差及配对 bootstrap 区间；对长流程按任务而不是动作帧统计。四张 RTX 6000 Ada 可用于独立教师标签 shard 或多个种子，先测单卡显存与缓存容量再决定并行方案，不预设复现论文速度。

## 9. 工业落地边界

草稿修正量低不代表路径无碰撞、抓取已成功或力控安全。对精密压装、抓取滑落、工件遮挡等场景，必须有独立状态观测、接触/速度约束、过期动作拒绝机制。只执行确认可行的前缀；保留安全停止以及基线教师切换能力，后者会改变固定延迟假设，应单独记录。日志需包含教师版本、动作坐标和归一化、门控分数、分支、延迟、执行结果，以便与失败纠正数据回流结合。不能把高噪声重绘当作已经解决接触控制。

## 10. 学习检查题

1. 为什么双分支必须共用同一个噪声？更换噪声会混淆起点与随机性的作用。
2. 为什么 gate 必须以实际执行前缀计算？尾部动作会在重新观察后被丢弃。
3. 为什么保持调用次数恒定仍可能产生延迟尾部？输入形状、队列、设备负载和同步开销仍有波动。
4. 怎样把门控分数变成可靠的失败监测？需要独立标注和校准实验，不能直接把分数解释成概率。
5. 为什么不直接把十步教师替换成一个 LoRA 学生？学生误差会在闭环分布偏移下积累；教师纠正是本文设计的关键。

延伸阅读：[Fast-WAM 原论文](https://arxiv.org/abs/2603.16666)、[SpecWAM §3 与 Appendix A–D](https://arxiv.org/html/2612.05210v1)、[openpi 官方工程](https://github.com/Physical-Intelligence/openpi)。本站 PICES 与 Euler 稳定性教程分别讨论重规划长度与积分误差；它们解决的不是同一个瓶颈。
