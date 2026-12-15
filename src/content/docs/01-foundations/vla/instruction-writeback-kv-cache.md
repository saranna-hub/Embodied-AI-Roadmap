---
title: "Instruction Write-Back：冻结 π₀.₅ 的视觉指令回写"
description: "从联合注意力和 KV Cache 出发理解无需训练的指令跟随增强、闭环评测及失效边界"
sidebar:
  order: 54
---

> 2026-12-15 来源核查：[论文 v1（2026-12-09）](https://arxiv.org/html/2612.14234v1)、[作者项目与实验](https://vanlinlin.github.io/instruction-writeback/)、[openpi pi0.py](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)、[gemma.py](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/gemma.py)。作者专用补丁未核实；下述接口、图、算例与 CPU 测试均为独立教学设计，不是作者源码或 GPU 复现。论文仅报告仿真实验。

## 1. 为什么语言理解正确，动作仍然错误？

把两种颜色的工件放入同一工位，保持相机、设备状态与空间位置不变，只改变指令中的目标颜色。若初始动作向指定工件移动、闭环却最终抓取另一工件，问题不一定出在视觉识别；也可能是动作专家在持续反馈中优先使用训练集中的位置先验。单步离线动作误差无法揭示这种问题。

![双前缀、视觉回写和动作解码链路](/Embodied-AI-Roadmap/diagrams/instruction-writeback-system.svg)

定义观察 $o_j$（图像、状态等）、指令 $l$、第 $j$ 次重规划的动作块 $A_j$：

$$
A_j=\pi_\theta(o_j,l,\epsilon_j),\quad A_j\in\mathbb R^{H\times D_a}.
$$

每个块只执行前 $E\le H$ 步，随后重新观测。若工位有两个目标，需分别记录选择准确率和完整任务成功率。

$$
p_{\rm named}=\frac{N_{\rm named}}{N},\qquad p_{\rm wrong}+p_{\rm empty}+p_{\rm named}=1.
$$

选择正确并不表示最终装配完成；空抓不能计入成功。论文把指令影响到达图像缓存的模型称为 Type A，影响局限于文本流的称为 Type B。两种分类均需实测，不能仅凭模型架构名称推断。

## 2. KV Cache 到底缓存了什么？

单层单头注意力的教学写法如下：

$$
q_i=x_iW_Q,\quad k_s=x_sW_K,\quad v_s=x_sW_V.
$$

$$
\alpha_{is}=\frac{\exp(q_i^\top k_s/\sqrt{d}+M_{is})}
{\sum_u\exp(q_i^\top k_u/\sqrt{d}+M_{iu})},\quad y_i=\sum_s\alpha_{is}v_s.
$$

$M$ 在有效位置为零，在不可见位置取负无穷。Key 决定注意力分配，Value 决定被读取的内容。文本与图像共同进入双向前缀后，后续层的视觉隐藏状态可以包含任务语义。

openpi 的 JAX Gemma 使用跨层缓存元组 $(K,V)$，每项教学轴顺序为 $[L,B,S,N_{\rm kv},d]$。单层实现先对 Key 应用 RoPE，再拼接缓存；因此不能把未旋转的 Key 与已旋转的 Key 直接相减。需以固定代码版本为准检查 token 顺序及形状。

$$
K,V\in\mathbb R^{L\times B\times S\times N_{\rm kv}\times d}.
$$

默认的 18 层 Gemma 配置包含 8 个查询头、1 个 KV 头、256 维 head。GQA 的查询头不能当作缓存的 KV 头。图像 patch 行数、摄像头顺序及有效性掩码来自实际前缀，不应写死。

## 3. 两份前缀与中性指令

固定同一帧和同一状态，用原始指令 $l$ 与去除指代属性的中性指令 $l_0$ 分别进行前缀计算：

$$
(K^+,V^+)=F_{\rm prefix}(o,l),\quad
(K^0,V^0)=F_{\rm prefix}(o,l_0).
$$

例如“将红色衬套放入周转盒”与“将衬套放入周转盒”。此例是工业迁移建议，不是论文训练任务。保留操作动词及目的地，仅删除想诊断的指代属性。中性指令规则必须在评估前确定，不能读测试成功标签或真实目标 mask。

图像行集合记为 $\mathcal I$，只在同相机同 patch、相同 RoPE 位置、有效 token 上计算差值：

$$
\Delta K_{\ell,\mathcal I}=K^+_{\ell,\mathcal I}-K^0_{\ell,\mathcal I}.
$$

$$
\Delta V_{\ell,\mathcal I}=V^+_{\ell,\mathcal I}-V^0_{\ell,\mathcal I}.
$$

注意：文本长度不同可能改变后续状态 token 或 suffix 的位置。运行解码时，应使用中性前缀自己的 mask 和 position；不能混用原始指令的文本行。如果图像 token 的位置、有效性或前处理发生变化，应拒绝本次回写。两个前缀必须使用同一观察预处理结果。

## 4. 固定幅度，而不是固定放大倍数

论文使用第 1 至 17 层的图像 Key 差值（第 0 层不改），求各层有效图像元素的均方根，再取中位数。这里将单样本公式展开：

$$
u_\ell=\sqrt{\frac{1}{|\mathcal I|N_{\rm kv}d}
\sum_{s\in\mathcal I,h,c}(\Delta K_{\ell,s,h,c})^2}.
$$

$$
m_j=\operatorname{median}_{\ell=1}^{17}u_\ell,\qquad s_j=\frac{r}{m_j}.
$$

$$
\widetilde K_{\ell,\mathcal I}=K^0_{\ell,\mathcal I}+s_j\Delta K_{\ell,\mathcal I},
\quad
\widetilde V_{\ell,\mathcal I}=V^0_{\ell,\mathcal I}+s_j\Delta V_{\ell,\mathcal I}.
$$

文本和无效图像行保持中性缓存；Key 与 Value 使用同一个系数，而非分别归一化。论文 $r=0.45$ 为经验幅度，不是跨模型通用超参数，也不是相对于原缓存范数的百分比。

![回写位置、归一化和不变量](/Embodied-AI-Roadmap/diagrams/instruction-writeback-detail.svg)

若三层 RMS 为 0.06、0.09、0.15，则中位数为 0.09，放大系数为 5。修改后 RMS 分别为 0.30、0.45、0.75，只有中位数固定，而非每层都是 0.45。

$$
\operatorname{median}_{\ell}\operatorname{RMS}(s_j\Delta K_\ell)=r
\quad (m_j>0,\ r\ge0).
$$

工程保护建议：若 $m_j$ 近零、非有限或系数过大，回退到**原始指令**的未修改基线；论文正常路径使用未限幅系数。保护逻辑不是论文算法，需单独消融。特别注意 $r=0$ 对应中性指令基线，而非原始指令基线。

## 5. 从 Key 回写到动作变化：一个可算的例子

设动作 query 对两个候选图像 patch 的原始 logits 为 0.2 和 0.5，目标是第一个。初始注意力权重：

$$
\alpha_1=\frac{1}{1+\exp(0.5-0.2)}\approx0.426.
$$

回写使目标 logit 增加 0.8，另一位置不变，则 $\alpha_1'=1/(1+\exp(-0.5))\approx0.622$。这是单头教学算例，不代表模型必然选择正确工件。

在 Value 同时变化时，对固定 query 的一阶输出近似：

$$
\delta z_s=\frac{q^\top \delta k_s}{\sqrt d},\qquad
\delta\alpha_s=\alpha_s\left(\delta z_s-\sum_u\alpha_u\delta z_u\right).
$$

$$
\delta y\approx\sum_s(\delta\alpha_s)v_s+\sum_s\alpha_s\delta v_s.
$$

第一项是读取位置变化，第二项是读取内容变化；更深层 query 也会随残差流变化，因此实际系统不是单层线性叠加。放大过度可能改变对背景或其他工序的信息读取，从而出现停滞。

## 6. openpi 推理接口改造（独立方案）

阅读上方源码中的 embed_prefix、sample_actions 和 Gemma Attention。实现顺序为：

1. 共享图像前处理及状态编码，构造两份 tokenized prompt。
2. 分别运行原生前缀计算，保存缓存、prefix mask、positions 和图像 row map。
3. 以 FP32 求差值与 RMS，再转回原缓存 dtype；不可重复对已修改缓存继续放大。
4. 保持中性前缀的 text/position/mask 不变，仅替换对应图像缓存。
5. 使用同一份初始噪声，在原生 suffix 解码循环中读取修改后的缓存。不要把第一步生成的 suffix K/V 永久追加到下一去噪步的 prefix。
6. 新观察到达时重新执行双前缀。模型参数、动作投影及反归一化均不改变。

原生流匹配约定（时间从噪声端 1 积分到动作端 0）：

$$
x_t=t\epsilon+(1-t)A,\quad u=\epsilon-A.
$$

$$
x_{t-\Delta t}=x_t-\Delta t\,v_\theta(x_t,t;\widetilde K,\widetilde V).
$$

论文仍用一次十步动作求解，而非两次动作求解。设前缀耗时 $T_p$、每步动作耗时 $T_s$，忽略其它开销：

$$
T_{\rm base}=T_p+10T_s,\quad T_{\rm wb}=2T_p+10T_s+T_{\rm edit}.
$$

若 $T_p=40$ ms、$T_s=6$ ms、$T_{\rm edit}=2$ ms，则 100 ms 变为 142 ms（纯教学预算，非硬件实测）。峰值显存也需考虑两份前缀缓存及临时 FP32 差值。

## 7. 如何复现并验证数学契约

在 handbook 仓库根目录运行：

    python3 examples/instruction_writeback_contract_cpu.py

脚本仅依赖 Python 标准库，检验固定中位数 RMS、K/V 共享系数、文本和第 0 层不变、零信号拒绝、注意力方向变化。它不加载 VLA 权重。

GPU 复现建议：使用 openpi README 的安装和 LIBERO 示例，锁定 Git commit 与 π₀.₅ LIBERO checkpoint，先跑原生基线。第一阶段只进行缓存观测，记录逐层图像和文本差值分布；第二阶段实现上述回写；第三阶段才进行闭环实验。若 r=0 时与独立中性指令运行不一致，应检查 mask、RoPE、随机种子、dtype 和状态编码，不进入闭环评测。

在仿真中先固定 10 个开发初态，另外保留互不重叠的测试初态，左右位置、颜色组合对称随机化。每个初态和噪声种子配对运行原始、neutral、随机方向匹配 RMS、仅第一块回写、每块回写。将 Key-only、Value-only 和 K/V 共写作为额外消融。开发集选择 r，测试集不重新调参。

## 8. 论文实验与阅读口径

论文表 2、3、6 给出的仿真结果：两色杯配对测试由 61/120 增至 113/120；错误选择从 59 变为 0，但有 7 次未抓取。LIBERO-CF 三套件平均为 11.4% 到 22.8%；原始 LIBERO 四套件均值由 96.65% 降至 92.60%。这不是同一任务或同一分母，不能合并为一个总提升。作者项目也指出该干预不能使冻结策略掌握原本未学会的操作技能。

配对置信区间建议对同一场景、初态和种子的一对结果共同重采样：

$$
\widehat{\Delta}=\frac1N\sum_{i=1}^N(y_i^{\rm wb}-y_i^{\rm base}).
$$

对于多任务，应先确定是任务宏平均还是按 episode 加权，报告两者并区分。若一个原始片段生成多个变体，应按原始来源分组切分，避免信息泄漏。

## 9. 工业 UMI/EGO 的实验价值与局限

| 问题 | 建议实验 | 关键记录 |
|---|---|---|
| 同类工件易混 | 互换颜色或标识、位置反平衡 | 首次趋向、实际抓取对象、完整成功 |
| 工位背景变化 | 同指令在不同背景复测 | 差值 RMS、目标误选、空抓 |
| 精密装配 | 位置选择与接触阶段分别评估 | TCP 误差、碰撞、插装成功 |
| 多目输入 | 单路/多路视觉回写消融 | 每相机有效 token 与延迟 |
| 长流程任务 | 保留全部工序语义的中性指令 | 原始任务成功下降与时延 |

把该方法作为指令跟随诊断和推理侧实验，不要当成后训练替代品。EGO 视频不自带可执行动作、动作专家尚未学到的接触技能也无法由缓存放大创造。若需新技能仍须有效动作监督或交互后训练。仿真验收不能直接视为生产现场的安全证明。

## 10. 最小验收清单

- 同一图像行及位置对齐；第 0 层、文本行、无效行完全不改。
- 统计逐层 RMS、每次系数、回退次数，警惕极小差值。
- 未回写原始指令与 r=0 中性指令为两种不同对照。
- 固定权重、同一噪声和同一物理动作单位，记录缓存显存及完整控制延迟。
- 不只统计选对对象，也统计空抓、任务完成及原始任务回归。
- 首次上线仅在仿真环境验证，禁止直接将论文的经验幅度用于生产控制。
