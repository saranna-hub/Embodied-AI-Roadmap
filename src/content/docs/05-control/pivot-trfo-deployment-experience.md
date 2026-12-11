---
title: "PIVOT：部署经验与信任域流匹配后训练"
description: "π₀.₅ 失败轨迹、分布式 TD、带符号优势、冻结参考流匹配和仿真复现"
sidebar:
  order: 49
---

> 核查日期 2026-12-11。主来源：[PIVOT v1，2026-12-08](https://arxiv.org/html/2612.13002v1)，重点为 §2、§3、附录 6.1–6.10；[作者项目页](https://linshey.com/pivot/) 本次访问失败。[openpi 原始实现](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) 已读取 compute_loss（文件 blob ae7c4590f330f160aa9baa713d5b77fc060120de）。未获得 PIVOT 专用源码或权重。下文数学算例、插桩方案、两张图和 CPU 测试均为独立教学实现，不是作者复现结果。

## 1. 问题：错误经验为什么不应该直接丢弃

在工业装配中，一条失败轨迹可能先正确定位，再错误接近，最后被人工接管。整条轨迹如果作为正样本会模仿错误；全部丢弃又损失有效接近和纠正数据。与只训练残差控制器的 DC-HIL 不同，本方法直接修改流匹配动作专家的训练目标，推理仍使用原动作生成接口。

![部署经验循环](/Embodied-AI-Roadmap/diagrams/pivot-trfo-system.svg)

把现场反馈分成三个层次：episode 终点判定、局部转移优势、策略更新。不要把成功/失败的二值标签直接广播成每帧的正负监督。也不要把负优势理解为把动作向量取反；它只改变当前样本的损失梯度方向。

## 2. 数据契约：动作预测和真正执行并不是一回事

建议记录下列独立字段（本教程设计）：

| 字段 | 形状或类型 | 含义 |
| --- | --- | --- |
| episode_id, policy_version | string | 回放溯源、按 episode 划分训练测试 |
| observation, instruction | RGB 三路、状态、文本 | 动作块起点的条件 |
| commanded_action, executed_action | [H,D] | 模型/人命令与实际下发命令 |
| owner, valid_mask | [H] | 人工/自主、有效动作步 |
| timestamp_ns, done, success | int / bool | 时间、终止、任务判定 |
| norm_id, frame_id | string | 归一化与控制坐标版本 |

论文的控制接口使用块起点关节状态，而非逐帧差分：

$$
a'_{t+j}=a_{t+j}-s_t,\qquad a_{t+j}=s_t+a'_{t+j}.
$$

例如起点 0.2 rad，两个绝对目标 0.25、0.28 rad，对应 0.05、0.08 rad，不是 0.05、0.03 rad。跨本体 UMI 数据必须经过动作语义适配，不能未经转换直接与关节控制量混训。人工接管边界若切过动作块，建议拆分或屏蔽混合来源，不能把未执行的模型建议当成真实转移。

## 3. 稀疏奖励如何变成局部学习信号

设折扣因子为 gamma，非终止步惩罚为 -1，成功终止为 0，失败终止取固定下界。用这种定义既惩罚失败也鼓励更快完成。

$$
V_{\min}=-\frac{1}{1-\gamma},\quad V_{\max}=0.
$$

若有效窗口内有 m 个非终止步，则几何级数为：

$$
\sum_{j=0}^{m-1}(-1)\gamma^j=-\frac{1-\gamma^m}{1-\gamma}.
$$

论文使用块级 bootstrap；实际实现必须在终止时停止累加，不能读取下一条轨迹的初始观测。定义 d 表示窗口内是否已终止，m 为实际有效步数：

$$
y_t=\sum_{j=0}^{m-1}\gamma^j r_{t+j}+(1-d)\gamma^m V_{\phi^-}(o_{t+m}).
$$

例如 gamma=0.998，则下界 -500；40 步非终止惩罚约 -38.48，未来价值 -100 时目标约 -130.78。若终点是失败，不能继续 bootstrap。若 episode 因基础设施故障退出而结果未知，应单独标为截断，不要污染失败标签。

## 4. Value expert：共享视觉语言条件，输出价值分布

论文附录 6.4 的结构可理解为：VLM 编码图像和文本得到 prefix KV；独立 Gemma 价值解码器以一个学习 token 读取该前缀，经残差 MLP 输出 512 个类别。值头不需要动作块作为输入，所以估计的是 V(o)，不是 Q(o,a)。

$$
c_k=V_{\min}+\frac{k}{K-1}(V_{\max}-V_{\min}),\quad k=0,\ldots,K-1.
$$

$$
p_k=\operatorname{softmax}(z)_k,\qquad \hat V=\sum_k p_kc_k.
$$

将标量目标 y 映射到相邻格点 c_i 与 c_{i+1}，令 q 为训练目标：

$$
q_i=\frac{c_{i+1}-y}{c_{i+1}-c_i},\qquad q_{i+1}=1-q_i.
$$

$$
\mathcal L_V=-\sum_k q_k\log p_k.
$$

这个投影保持概率和为 1、均值等于 y。若 y 恰好位于最右端，直接 one-hot，避免访问第 K 个索引。这里是标量 bootstrap 后的分类回归，并非直接传播完整的下一时刻回报分布。目标网络用 EMA 更新：

$$
\phi^-\leftarrow (1-\rho)\phi^-+\rho\phi.
$$

冻结目标分支梯度；类别宽度约 0.978 个价值单位。记录 held-out episode 的值误差、分位数和过估计程度，不能只看训练 CE。论文报告高 UTD 会使价值训练过拟合；独立复现先按每轮累计有效转移数除以全局 batch 估算更新次数，而非每个 episode 更新一次。

## 5. 优势计算：时间尺度必须和动作块一致

对完整历史 episode 的价值做离线平滑，随后用局部 TD 差构建权重：

$$
\hat A_t=\operatorname{clip}\left(\alpha(y_t-\widetilde V(o_t)+b),-1,1\right).
$$

这里 y 同样使用平滑后的后继价值。示教来源的优势按论文约定设为 1。论文正文将纠正描述为模仿信号，但 Algorithm 1 的判断条件写作 expert demonstration；没有专用代码确认纠正边界的精确分类，因此复现要显式定义 expert_mask，并单独消融“仅示教置 1”和“示教及人工纠正置 1”。混合轨迹中的自主片段不能因为 episode 被称为 correction 就全部置 1。

平滑是离线标注操作，不应把未来观察作为在线策略输入；不能跨 episode、终止或数据缺口平滑。H=40、30Hz 时窗口约 1.33 秒，sigma=15 帧约 0.5 秒。换为 10Hz 的数据后若照抄帧数，时间意义将完全变化。

## 6. TRFO：用停止梯度约束负样本排斥

流匹配的训练坐标：

$$
x_\tau=(1-\tau)a+\tau\epsilon,\quad u=\epsilon-a.
$$

$$
\ell_\theta=\|f_\theta(o,x_\tau,\tau)-u\|^2.
$$

当前模型和上一轮冻结模型使用相同观察、动作、噪声和时间；参考损失不反传。逐样本的权重为：

$$
w=\begin{cases}
\hat A,&\hat A>0,\\
\hat A\max(0,1-\ell_\theta/(\eta\ell_{\rm ref}+\epsilon_{\rm num})),&\hat A\le0.
\end{cases}
$$

$$
\mathcal L=\mathbb E[\operatorname{sg}(w)\ell_\theta],\qquad \nabla_\theta\mathcal L=\mathbb E[w\nabla_\theta\ell_\theta].
$$

![负优势权重与梯度](/Embodied-AI-Roadmap/diagrams/pivot-trfo-detail.svg)

独立数值例子：负优势 -0.8，参考损失 1，eta=1.1。当当前损失为 0.55，w=-0.4；为 1.1 时 w=0。正优势 0.8 则不受该阈值影响。

如果错误地让权重参与梯度，在负分支有效区间内会得到：

$$
\frac{\partial(w\ell)}{\partial\ell}=\hat A(1-2\ell/C),\qquad C=\eta\ell_{\rm ref}+\epsilon_{\rm num}.
$$

当 ell/C=0.75，错误梯度反号，会把本来应排斥的样本重新吸引回来。这是必须写单元测试的关键。阈值只约束负样本自身的损失空间更新，不是参数范数或全局 KL 保证；共享参数仍可能被其他样本推过阈值。

## 7. 对接 openpi：原始接口要改在哪里

openpi 的 JAX compute_loss 先进行观测预处理，再抽取噪声与 Beta 时间，调用 embed_prefix、embed_suffix 和动作输出投影，返回逐时间步的动作维均方误差 [B,H]。论文 Algorithm 1 使用均匀时间采样，不应假称与原仓库完全相同。建议先保持 baseline 时间采样做对照，再增加 Uniform 组。

原函数内部不暴露 noise/time，因此不能对两个模型简单分别调用 compute_loss 并假定噪声相同。抽取公共的 preprocess、noise、time 到训练器，改造 loss_from_inputs；当前与参考模型使用同一个显式输入。若有无效动作维或末尾 padding，使用相同掩码归一化：

$$
\ell_b=\frac{\sum_{h,d}m_{bhd}(v_{bhd}-u_{bhd})^2}{\max(1,\sum_{h,d}m_{bhd})}.
$$

独立 PyTorch 风格伪代码（接口需自行实现）：

```python
# obs/xt/t/u are shared between the two branches
loss = masked_mse(policy(obs, xt, t), u, mask)   # [B]
with torch.no_grad():
    ref = masked_mse(frozen_ref(obs, xt, t), u, mask)
    weight = torch.where(adv > 0, adv,
        adv * (1 - loss / (eta * ref + eps)).clamp_min(0))
    valid = mask.flatten(1).any(1)
objective = (weight * loss)[valid].mean()
# Skip batch explicitly if no valid sample.
```

禁止把 [B] 的权重直接乘 [B,H] 而不检查广播；B=H 时可能静默对错轴。参考策略必须在每一轮开始复制并保持冻结，不能每步随 optimizer 更新。参数冻结与 no_grad 都要检查；如果 value 和 actor 共用可训练 VLM，注意其更新导致参考特征漂移，初版建议固定 VLM、训练独立 value expert，再更新动作专家。

## 8. 部署端：异步块的时间对齐与混合

论文还独立改进了控制器侧的 chunk stitching。在新块到达时，网络时延会令它的条件观测滞后。先在有限候选偏移内比较旧块与新块的有效重叠，再做 QP 平滑。一个简化的教学目标：

$$
k^*=\arg\min_{k\in[-K,K]}\sum_{j\in I_k}\|a^{old}_j-a^{new}_{j+k}\|^2/|I_k|.
$$

该公式为本教程的归一化重叠设计，论文附录 6.2 有具体实现；工程中限制最短重叠和最大偏移，避免只剩一帧的候选获胜。动作绝对化之后再比对，不要直接比较两个不同起点的 delta。接触、夹爪切换等离散事件不能盲目插值；超时、速度越限应触发独立安全策略。由于控制器也影响闭环结果，评测时要固定 blending 版本才能隔离 TRFO 收益。

## 9. 复现：先 CPU，再仿真，最后才考虑部署

仓库根目录执行：

```bash
python3 examples/pivot_trfo_cpu.py
```

测试包括块起点增量、终止掩码、分类投影边界、优势符号、排斥截止、停止梯度反号负例、共享噪声。这些测试不包含视觉模型训练。

建议四张 48GB 显卡的仿真实验按下面阶段推进，非论文配置或已运行结果：

1. LIBERO 两个任务各自训练 SFT，固定动作接口、归一化、评测种子；训练/测试按场景与 episode 隔离。
2. 采样成功、失败、自主恢复以及人工或脚本 oracle 纠正轨迹，保留来源和策略版本；脚本 oracle 需与人工纠正明确区分。
3. 冻结视觉语言骨干先训练 value expert；比较 MC return 监督与 chunk TD，并测 held-out calibration。
4. 在完全相同 replay buffer 上对比 BC demo+correction、正优势、TRFO、无截止负优势（仅仿真且梯度监控）。
5. 记录正负样本比例、截止比例、loss/ref_loss 分位数、有效批量、梯度范数、每任务成功率和耗时；参考分支可 no_grad 或预先缓存固定采样的 reference loss（不能用不匹配噪声的缓存）。
6. 先测单卡峰值显存，再决定 FSDP 或梯度累积。若 LoRA 只调 action expert，应称为资源受限变体，不当作原文全量实验。

论文超参见 Table 2：H=40，K=512，gamma=0.998，eta=1.1，alpha=0.2，b 在 -5 至 5，Polyak 0.005，batch 64，10 步生成。先分别验证参数敏感性而非整组机械照搬。

## 10. 论文结果、限制与工业价值

论文 Fig.4 报告：扎带穿孔成功率 49%→86%，纸盒 60%→82%，香囊 32%→76%；折衣吞吐 56.2→70.9 件/小时。Table 1 给出扎带累计约 727 条、7.2 小时。以上是原论文报告，非本站复测。作者比较了相同数据流下的 HG-DAgger 与 RECAP，并报告无负样本和无截止消融的劣化。不能由这几个任务推导任何任务都单调提升。

建议面向工业精密插装做 0/100/300/500 条纠正数据分档对照，固定评测种子与控制器，统计完全自主成功率、人工介入率、P95 周期、约束违规次数，以及跨工件保留率。价值估计受观测遮挡、历史数据混合及人为结果标注影响；局部 TD 并不是严格反事实因果归因。负优势也不提供安全约束保证。EGO/UMI 可以为 SFT 提供先验，部署 RL 的奖励和转移则必须来自目标控制环境及可校验的实际执行记录。两类数据不可直接混称为在线 RL 样本。
