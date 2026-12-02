---
title: "π₀.₅ 推理求解器：Euler 精度与局部稳定性"
description: "从反向 Flow Matching、Jacobian 谱、非正规瞬态放大到 LIBERO 求解器复现实验"
sidebar:
  order: 37
---

> 核查日期：2026-12-02。参考 Mahindra Rautela 的 [One Trajectory, Two Requirements（arXiv:2611.13311 v1，稿件日期 2026-11-09）](https://arxiv.org/abs/2611.13311)、[全文镜像](https://arxiv.cnoctave.top/pdf/2611.13311#page=1) 与 [OpenPI 的 JAX Pi0 源码](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)。原站抓取失败，已核查镜像文本；截图获取超时。未定位作者独立复现仓库。以下推导、图示、CPU 算例和部署方案为独立教学设计，不代表执行了作者 GPU 实验。

## 1. 为什么减少去噪次数不只是速度优化

上一节 VLA-MOPD 讨论如何训练更好的速度场；本节冻结参数，研究怎样更可靠地积分同一个场。相同模型、观测和随机噪声，只修改求解器步数，输出就可能发生变化。动作生成误差、模型学习误差和闭环控制误差必须分开测量。

![固定模型的两条数值评估路径](/Embodied-AI-Roadmap/diagrams/euler-stability-system.svg)

一次重规划的条件 $c$ 包括当前观测、任务指令和状态。内部动作张量 $X$ 的形状为 $B\times H\times D$。本文所讨论的论文检查点使用 $H=10,D=32$，单条样本有 320 个内部坐标；不要把这当作所有 π₀.₅ 检查点的统一配置，更不是 320 个真实自由度。后处理会将内部表示转为环境需要的物理命令。

区分三个时间轴：

| 量 | 含义 | 单位 |
|---|---|---|
| $t$ | 生成过程的归一化 ODE 时间 | 无量纲 |
| $H$ | 一个动作块中的物理动作位置数 | 帧 |
| $K$ | 本次实际执行的动作位置数 | 帧 |

求解器迭代 10 次，不等于机械臂执行 10 帧。各次迭代都更新完整的动作块。

## 2. 从训练目标得到推理方程

按 OpenPI JAX 实现，训练数据动作 $A$ 和高斯噪声 $\xi$ 构成直线路径：

$$
X_t=(1-t)A+t\xi,\qquad U_t=\xi-A.
$$

模型以视觉语言前缀、带噪动作后缀及时间为条件拟合速度：

$$
\mathcal L=\mathbb E\|v_\theta(t,X_t;c)-U_t\|_2^2.
$$

训练时看到的单个配对速度不等于推理时的条件速度场必然恒定；模型在不同状态上的输出可能随时间弯曲。冻结条件和初始噪声，推理从 $t=1$ 向 $t=0$：

$$
\frac{dX}{dt}=v_\theta(t,X;c),\quad h=1/N,\quad X_{k+1}=X_k-hv_\theta(t_k,X_k;c).
$$

反向积分的减号非常重要。若改用正向生成时间 $s=1-t$，则 $dX/ds=-v_\theta(1-s,X;c)$；不能同时翻转时间而保留原速度符号。

### 源码阅读顺序

| OpenPI JAX 入口 | 核查点 |
|---|---|
| compute_loss | 训练噪声插值方向及速度标签 |
| embed_prefix | 图像与文本 token，掩码 |
| embed_suffix | 动作投影与时间条件；π₀.₅ 使用 adaRMS 条件 |
| sample_actions | 默认 num_steps=10；可显式传入 noise |
| 内部 step | 复用 prefix KV cache，生成后缀注意力及速度，执行负时间步 |
| while_loop | 在最后一个非零时间位置求速度，返回最终动作张量 |

为了研究采样器，不必重新训练 VLM 或动作专家。固定预处理、权重、精度、缓存和条件；暴露单次速度函数，替换其外层积分循环。不能把训练 loss 的梯度误当作推理速度对动作的 Jacobian。

## 3. 精度：名义路径为何产生误差

固定条件，沿精确轨迹对速度取全导数：

$$
\frac{dv}{dt}=\partial_t v+J_vv,\qquad J_v=\partial_Xv.
$$

Taylor 展开反向一步：

$$
X(t-h)=X(t)-hv(t,X)+\tfrac12h^2(\partial_tv+J_vv)+O(h^3).
$$

Euler 忽略二阶项，因此在足够光滑且误差传播受控时全局误差通常为一阶。注意局部曲率大不意味着最终误差必然单调增减。工程评测应直接比较同噪声、同条件的参考终点。

$$
E_N=\frac{\|X_N-X_{\rm ref}\|_2}{\max(\|X_{\rm ref}\|_2,\epsilon_0)}.
$$

分母下限是本站建议的防零保护；论文使用参考范数。扫描有限步数集合 $\mathcal B$，要求达到容差后所有更大已测预算仍达标：

$$
N_{\rm acc}=\min\{N\in\mathcal B:\ \forall n\in\mathcal B,\ n\ge N,\ E_n\le\varepsilon\}.
$$

若集合为空，报告未达标；不能拿最小一次偶然命中冒充可靠阈值。参考解使用 RK4 加密网格并检查两次终点差距；差距变小不是严格的真解误差上界。

## 4. 稳定性：扰动在反向积分中怎样传播

扰动是内部动作张量的小变化，不是传感器位置直接偏移。局部线性化：

$$
\delta_{k+1}\approx(I-hJ_v)\delta_k.
$$

设 $J_vq=\mu q$。在冻结 Jacobian 的假设下，连续反向一步放大因子为 $\exp(-h\mu)$，而 Euler 为 $1-h\mu$。只有 $\operatorname{Re}\mu>0$ 才是反向连续收缩模态。对这种模态，要求离散步不放大：

$$
|1-h\mu|^2=1-2h\operatorname{Re}\mu+h^2|\mu|^2\le1.
$$

代入 $h=1/N$ 得到：

$$
N\ge\frac{|\mu|^2}{2\operatorname{Re}\mu}.
$$

例如实数 $\mu=50$ 时，至少 25 步才满足不放大；$\mu=2+10i$ 时，需要至少 26 步。只看实部或谱半径均可能误判。等号处仅不放大而非严格收缩，实际控制应用可增加余量。

![Euler 稳定域与非正规矩阵反例](/Embodied-AI-Roadmap/diagrams/euler-stability-detail.svg)

定义 $\chi(t,X)$ 为上述比值在收缩模态上的最大值，没有收缩模态时置零。它是局部、冻结线性化的模态诊断，不是所有方向的全局稳定证书。

## 5. 为什么不能用终点 Jacobian 直接决定步数

Euler 取样点为 $t_k=(N-k)/N$，最后一次场计算在 $t=1/N$，不会从 $t=0$ 再走一步。因此用终点处很大的 $\chi$ 直接推断预算，可能把一个不存在的积分步骤也算进去。

实际网格的检查可以写为：

$$
R_N=\max_{k=0,\ldots,N-1}\frac{\chi(t_k,X_{\rm ref}(t_k))}{N}.
$$

当 $R_N\le1$ 时，参考轨迹上所有已测模态符合该判据。若对所有非零时间均有 $t\chi(t)\le1$，则对每个均匀 Euler 网格有 $\chi(t_k)/N\le1/(Nt_k)\le1$。

有限采样只能给经验支持，不能证明全时间和所有谱模态均满足。若参考路径与粗 Euler 路径偏离较多，应两者都检查，并做直接扰动试验；参考网格上的判据不能替代粗路径本身。

## 6. 一个无需 GPU 的精确反例

用正向生成时间构造两个独立坐标：

$$
\dot x_1=1+\beta s,\qquad \dot x_2=-\kappa x_2.
$$

初始 $x_1=x_2=0$，则第一坐标的精确终值是 $1+\beta/2$；Euler 左端 Riemann 和给出：

$$
\hat x_{1,N}=1+\frac{\beta(N-1)}{2N},\quad |e_N|=\frac{\beta}{2N}.
$$

第二坐标名义路径始终为零；如果加入微扰 $\delta_0$，则：

$$
\delta_N=(1-\kappa/N)^N\delta_0,\quad
\delta(1)=e^{-\kappa}\delta_0.
$$

取独立教学例 $\beta=0.2,\kappa=40,\varepsilon=0.1$。名义精度 1 步即可达标，但不放大阈值是 20 步。10 步时扰动因子为 $(-3)^{10}$，并非连续系统应有的收缩。这说明只测一个精确落在名义轨迹上的初值会漏掉不稳定性。反之取 $\beta=8,\kappa=2$，精度要求 40 步，稳定只需 1 步。

## 7. 非正规 Jacobian：特征值通过也不是万事大吉

考虑本站独立反例：

$$
J=\begin{pmatrix}2&40\\0&2\end{pmatrix},\quad
M=I-0.1J=\begin{pmatrix}0.8&-4\\0&0.8\end{pmatrix}.
$$

两个特征值均为 0.8，然而单位扰动 $(0,1)^T$ 经一步变成 $(-4,0.8)^T$，范数超过 4。耦合矩阵的特征向量可能不正交，瞬态放大并不违反其渐近谱性质。

如果要评价任意方向一步欧氏范数不放大，需要检查最大奇异值 $\sigma_{\max}(M)\le1$；这比逐特征值检查严格。连续流也可能出现瞬态增长，因此应将 Euler 和相同条件的细步参考扰动响应对比，而不是把所有放大归咎于离散化。

## 8. 论文实验能说明什么

该稿件考察冻结 π₀.₅-LIBERO，在十个任务上采样 30 个早期重规划输入，使用共同初始噪声；其中五个输入做配对精度扫描。参考解采用 RK4，稳定性用 JVP 和 Arnoldi 在有限时间网格估计部分谱，并用四个完整 Jacobian 对照。

| 配对样本的相对终点容差 | 论文报告的持续达标步数范围 |
|---|---:|
| 5% | 4–9 |
| 2% | 27–39 |
| 1% | 87–112 |

在该有限检查中没有发现收缩模态违反 Euler 非放大条件。不能据此宣称模型普遍不刚性，也不能说 112 步能使任务成功率提高到 99%。上述百分比是内部动作张量相对数值误差，与真实动作毫米误差、抓取成功率都不同。

其局限还包括单一共同噪声、早期状态、有限谱及时间覆盖，接近终点的部分区间没有被覆盖。尚需考察接触、遮挡、失败恢复和模型分布外状态。本文没有复测论文数字。

## 9. 从 CPU 算例走到真实 OpenPI 检查点

本站 CPU 脚本位于 [examples/pi05_euler_stability_cpu.py](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/pi05_euler_stability_cpu.py)。只使用 Python 标准库：

~~~bash
python3 examples/pi05_euler_stability_cpu.py
~~~

验证精确误差、复特征值条件、网格时间、持续达标阈值、非正规反例和反向 RK4。它不下载模型，不会运行机器人，也不代替 GPU 评估。

GPU 实验建议使用原始 OpenPI 环境及对应 LIBERO checkpoint，先记录源码 SHA、模型配置、数据归一化统计、JAX 精度、GPU 型号。用官方策略的 preprocess 与 output transforms 保证观测和动作 ABI 一致；独立拆出固定 prefix cache 的 velocity 函数，避免对预处理重新采样。以下为接口级伪代码，需要按所锁定版本实现，并非官方可直接调用函数：

~~~python
# velocity(t, x, cache) is the extracted suffix forward, not sample_actions
# x is [1,H,D], noise is saved and reused.
def reverse_euler(velocity, x, cache, n):
    h = 1.0 / n
    for k in range(n):
        t = (n-k)/n
        x = x - h * velocity(t, x, cache)
    return x

# JVP at a single fixed reference state:
# jax.jvp(lambda y: velocity(t,y,cache), (x,), (q,))[1]
~~~

JVP 计算矩阵与向量乘积，不必立即物化整个 Jacobian。320 维全矩阵可作为小样本校验；对更长动作块，Arnoldi 或其他 Krylov 方法只估计部分谱。应记录特征残差、计算精度和失败次数，尤其注意小正实部与较大虚部的组合可能被单一排序遗漏。

### 最小实验矩阵

1. 固定 10 个任务，每任务选择接近、接触、完成/失败状态，多个随机噪声。保存原始条件及预处理版本，按任务/episode 分组。
2. 每个样本扫描 1、2、4、8、10、16、32、64、128 步；对不单调区域补测整数。对参考解做 256/512/1024 步 RK4 一致性检查，先验证小样本开销。
3. 在候选 Euler 网格及实际粗路径上记录场计算次数、数值误差、谱诊断、有限扰动误差。分母接近零时另外报告绝对误差。
4. 通过官方动作后处理，分维度统计米、弧度及夹爪命令，严格区分内部 padding 坐标与真实有效动作坐标。
5. 独立闭环 rollout：相同任务和初始状态，对比基线固定 10 步、精度筛选预算、带扰动诊断的预算。报告最终成功率、接管率、P50/P95 推理延时和控制超时。GPU 同步后计时，分离 JIT 热启动。

## 10. 工业部署决策：预算是受约束优化而不是无限加步

以动作执行频率 $f$、本次可执行长度 $K$ 和固定预处理/通讯开销 $L_0$ 估算规划截止时间。若每次模型场调用耗时 $L_v$，简单串行估算：

$$
L(N)\approx L_0+NL_v,\qquad L(N)+L_{\rm margin}\le K/f.
$$

这是教学预算模型，异步流水线需实测队列与重叠时间。若所需数值预算超过截止时间，不能默认无限加步；可先停在安全状态、缩短规划工作负载、离线训练蒸馏更少步求解器，或换用经过同条件验证的积分方法。接触控制仍由独立硬约束和监控承担。

生产记录建议包括 condition_id、noise_id、model_sha、solver、N、H、K、reference_error、physical_action_error、spectral_coverage、latency、final_success、intervention。高数值误差与模型策略失败应分标签，避免把求解器误差混入后训练负样本。

**学习检验：** 为什么一个精度很好但不稳定的 Euler 求解器可能在小扰动下失败？为什么仅从终点 Jacobian 读出最大特征值会夸大步数需求？如何在相同噪声与真实有效动作维上区分求解器差异和模型差异？完成 CPU 反例后再开始 GPU 实验。
