---
title: "PICES：噪声扰动、动作块筛选与自适应重规划"
description: "从方向导数到 π₀.₅ JAX 源码：无需重训练的动作执行长度选择、论文与实现差异及闭环复现"
sidebar:
  order: 35
---

> 核查日期 2026-12-03。论文 [Accelerating VLA Inference with Perturbation Informed Execution](https://arxiv.org/abs/2610.19656)，2026-10-14；[论文全文镜像](https://hub.valency.io/works/W_usenkdcr)。官方 [PICES_VLA](https://github.com/JHLee2314/PICES_VLA) 已读取 README、multi_method.py、multi_policy.py、multi_config.py、INTEGRATION 与 SETUP。原 arXiv HTML 不可访问；本文独立推导与示意图不是作者实验复测。

## 1. 为什么动作块不应该总是执行固定长度

上一讲讨论固定噪声下的 Euler 数值误差。本讲改变初始噪声以估计动作对微扰的敏感性，并决定下一次观察何时发生。搬运阶段通常可以执行较长前缀，接触、对准、释放阶段更需要反馈。两者不应直接混为一谈：一个是生成求解器内部时间，一个是物理控制时间。

![从观测到扰动筛选与闭环执行](/Embodied-AI-Roadmap/diagrams/pices-system.svg)

设动作生成器为 $F_\theta(c,Z)$，条件 $c$ 为视觉、语言、状态。生成步数 $L$、预测长度 $H$、实际执行长度 $h$：

$$
1\le h\le H,\qquad T_{\rm open}=h/f_c.
$$

例如控制频率 20 Hz，执行 5 帧就是 250 ms 开环窗口，与去噪次数无关。若执行器低层闭环更快，也不等于视觉已经重新进入策略。

## 2. 不训练的多候选探针

使用相同观测，在归一化动作空间生成 $N$ 个初始噪声，每个噪声拥有 $R$ 个独立的单边探针：

$$
Z_i,E_{ri}\sim\mathcal N(0,I),\quad Z'_{ri}=Z_i+\sigma E_{ri}.
$$

$$
A_i=F_\theta(c,Z_i),\qquad A'_{ri}=F_\theta(c,Z'_{ri}).
$$

π₀.₅ LIBERO 官方适配默认 $N=3,R=1,H=10,D=32,L=10,W=5,\sigma=0.25$。32 是内部动作宽度而非环境控制维度。输入按 nominal block 在前、各方向 probe block 在后排列：

$$
Z_{\rm all}\in\mathbb R^{(R+1)N\times H\times D}
$$

默认张量为 6×10×32，输出 reshape 为 2×3×10×32。不要按交错的 [base0,probe0,base1,probe1] 解包。只执行 nominal，probe 只是诊断输入。

Flow Matching 仍然从噪声积分到动作：

$$
X_{l+1}=X_l-\frac1L v_\theta(1-l/L,X_l;c).
$$

不改变权重，不需要价值网络，也不需要真实未来动作。批处理未必降低 FLOPs；若 GPU 已饱和，六个样本可能反而更慢。

## 3. 敏感度的数学意义

将整个初始噪声展平为维度 $P=HD$ 的向量。对第 $k$ 个动作位置定义映射 $F_k$，Jacobian 为 $J_k\in\mathbb R^{D\times P}$。设 $u=E/\|E\|$，半径 $\rho=\sigma\|E\|$。一阶展开：

$$
F_k(Z+\rho u)-F_k(Z)=\rho J_k u+O(\rho^2).
$$

论文式 (3) 的分数（单探针）：

$$
q_{ik}=\frac{\|A'_{ik}-A_{ik}\|_2^2}{\sigma^2\|E_i\|_F^2}\approx\|J_k u_i\|_2^2.
$$

在各向同性、无穷小方向极限下：

$$
\mathbb E_u[uu^\top]=I/P,\qquad \mathbb E_u\|J_k u\|^2=\|J_k\|_F^2/P.
$$

因此可以用很少的方向探针估计局部灵敏度，不显式构造 Jacobian。单方向并不能给出最大奇异值；高维中危险方向可能恰好未被采样。有限步长也不是严格导数。低敏感度不等于任务正确：一个恒定输出错误动作的网络，其分数仍为零。

## 4. 论文与开源实现不完全等价

[核心源码 multi_method.py](https://github.com/JHLee2314/PICES_VLA/blob/main/backends/pi05_libero/src/multi_method.py)（读取的 blob a1995cde2d7bc07d294eaee178b9a7b037b0f1ea）实现的是半径校准后的 RMS：

$$
g_{ik}=\sqrt{\frac{P}{R}\sum_{r=1}^R\frac{\|A'_{rik}-A_{ik}\|_2^2}{\sigma^2\|E_{ri}\|_F^2}}.
$$

单探针时 $g=\sqrt{Pq}$。平方根严格单调，但 **先逐步开根再做时间平均** 不等价于先平均平方。例：A 的两步分数为 0、9；B 为 4、4。论文平均为 4.5 与 4，偏好 B；源码的均方根形式在每步只有一个探针时，平均为 1.5 与 2（忽略公共常数），偏好 A。

此外论文保留不高于中位数的所有候选；源码按 (prefix_mean,index) 排序，只保留恰好 $\lceil N/2\rceil$ 个。并列时有差异。源码要求 $1\le W<h_{\max}$，论文可定义 $W=H$ 的退化情况。复现实验必须标注采用哪个版本。

GR00T 的动作通道不必与 π₀.₅ 相同。作者集成文档说明 N1.7 模型空间 40×132，实际输出 8×7，评分在 BF16 量化后的有效区域采用实际 probe-base 半径。不能将某个后端的维度和归一化套到另一后端。

## 5. 筛选与首越界

![分数、首越界和实际执行帧](/Embodied-AI-Roadmap/diagrams/pices-detail.svg)

以源码 $g$ 为例，先算共同初始窗口均值：

$$
s_i=\frac1W\sum_{k=0}^{W-1}g_{ik},\qquad M=\lceil N/2\rceil.
$$

保留前 M 个低分候选，对每个保留项寻找第一次严格超过自身初始均值的后续位置：

$$
h_i=\min\left(\{k: W\le k<h_{\max},g_{ik}>s_i\}\cup\{h_{\max}\}\right).
$$

$$
i^*=\arg\min_{i\in K}(-h_i,s_i,i).
$$

这里最后的字典序是源码 tie-break。若首越界索引 k=5，则只执行索引 0…4 的五个动作；等于阈值不是越界。源码不会自发缩到 W 以下，精细装配若需更短反馈，必须额外设计上限或接管，不能把它称为原论文行为。

手算 W=2，H=6：

| 候选 | g 序列 | 均值 | h | 保留 |
|---|---|---:|---:|---|
| A | 4,4,1,1,1,1 | 4 | 6 | 否 |
| B | 1,1,0.8,1,1.1,0.5 | 1 | 4 | 是 |
| C | 2,2,1,2,1,1 | 2 | 6 | 是 |

最终选 C 而非最低分 B，也不会选被过滤的 A。可执行长度是前缀，不是从中挑若干不连续动作。

## 6. π₀.₅ 源码调用链和输入输出

[适配器 multi_policy.py](https://github.com/JHLee2314/PICES_VLA/blob/main/backends/pi05_libero/src/multi_policy.py)（blob 713cca969c0fd9dbdfd30a088348f9f58c26baa7）调用顺序：

1. 原始 LIBERO RGB 主相机、腕部相机、8D 状态（xyz/轴角/双夹爪状态）、语言进入原生 OpenPI input transform。
2. split PRNG，生成 probe batch；将单个 observation tensor repeat 到批维。
3. 调原生 JAX _sample_actions，显式传入 noise 和 num_steps；注意这里是重复观测的批调用，不可仅凭论文示意图声称该适配器一定只算一次视觉主干。
4. split、计算 g 和首越界；把选中 nominal 交给原生 output transform。
5. 返回 actions (n_exec,7)、n_exec、selected_candidate_index。外层只执行已截断序列，下一次重新取图。不要重复归一化或解码夹爪。

[配置](https://github.com/JHLee2314/PICES_VLA/blob/main/backends/pi05_libero/src/multi_config.py) 支持 R=1…4。R 加大有统计收益也增加成本。配置变化可能触发 JIT 编译，应将冷启动和热推理分别记录。

## 7. 如何计算真正的加速

假设固定前缀平均需 $C_0$ 次策略调用，每次热推理耗时 $\tau_0$；PICES 对应 $C_1,\tau_1$。累计推理时间比：

$$
S_{\rm infer}=\frac{C_0\tau_0}{C_1\tau_1}.
$$

在总执行帧数近似相等时，平均窗口增大比必须超过单次耗时增大比，才有推理收益。端到端还包含：

$$
T_{\rm episode}=T_{\rm inference}+T_{\rm motion}+T_{\rm transport}+T_{\rm wait}-T_{\rm overlap}.
$$

异步系统中 overlap 不能重复扣减。每次调用记录 GPU 同步时间、网络时间、队列等待及实际执行帧数，不能只报模型 FPS。

论文表 5 的 π₀.₅ LIBERO 固定 h=5 对比 PICES：平均成功率 96.5% / 97.3%，平均调用 30.2 / 19.9，Orin 单次 297.2 / 311.4 ms。按四舍五入均值计算：

$$
30.2\times297.2/(19.9\times311.4)\approx1.45.
$$

论文另报告跨配置最高 2.3 倍累计推理加速；不是所有任务都加速 2.3 倍，也不是整条产线周期缩短 2.3 倍。成功率差异需要多随机种子和置信区间。不同任务的平均值不能替代原始 episode 配对分析。

## 8. 逐层复现

先运行本站独立标准库 CPU 算例（与作者 GPU 推理无关）：

    python3 examples/pices_horizon_contract_cpu.py

接着按 [SETUP](https://github.com/JHLee2314/PICES_VLA/blob/main/docs/SETUP.md) 固定 OpenPI 来源 revision 40972b37e2f38cc3a65d7034c4e2f0a8113423bc，JAX/jaxlib 0.5.3、Python 3.11.15，权重来自 gs://openpi-assets/checkpoints/pi05_libero，保留 params 与 assets。作者说明原环境含局部改动，无完整锁文件，不保证上述 revision 就能复刻全部结果。

按 [INTEGRATION](https://github.com/JHLee2314/PICES_VLA/blob/main/docs/INTEGRATION.md) 安装适配器，在已工作的原生评测器中替换策略构造。保留官方 LIBERO 图像旋转、状态与动作转换、成功判据。

    from openpi.policies import policy_config
    from backends.pi05_libero.src.model_config import make_pi05_libero_config
    from backends.pi05_libero.src.multi_config import JAXPerturbMultiIidConfig
    from backends.pi05_libero.src.multi_policy import apply_jax_perturb_multi_iid_to_openpi_policy

    base = policy_config.create_trained_policy(make_pi05_libero_config(), checkpoint_dir)
    policy = apply_jax_perturb_multi_iid_to_openpi_policy(
        base, JAXPerturbMultiIidConfig(sigma=0.25, N=3, window_size=5))
    response = policy.infer(observation)
    assert response["actions"].shape == (response["n_exec"], 7)
    # evaluator 执行该前缀后重新观察，episode 结束清空队列。

该片段依赖现有 evaluator 中的 checkpoint_dir 与 observation，不是可独立执行的完整仿真程序。先做 N=1 的路径、手工噪声配对，再验证 N=3 输出。若设备显存不足，测试小 N 或分批，分批仍应固定同一观测、配对索引、噪声及解码条件。

## 9. 工业任务实验设计（建议，不是论文结论）

| 组别 | 目的 |
|---|---|
| 固定 h=5，N=1 | 原始基线 |
| 固定 h=5，N=3，随机 nominal | 隔离批成本 |
| 最低初始分数、动态 h | 隔离候选筛选 |
| PICES 源码规则 | 完整方法 |
| 论文平方分数规则 | 论文与源码消融 |
| PICES + 接触阶段上限 | 独立工业扩展 |

固定 checkpoint、任务初态、控制频率、成功判据、最大 episode 帧数。比较成功率、接管率、最终状态保持率、动作抖动、重规划调用次数、p50/p95 延迟、显存峰值及碰撞/超限次数。成功率用 episode 为统计单位，避免把相关的动作帧当成独立样本。报告每种初始种子的配对结果和失败案例。

用于抓高、抓早问题时，局部噪声敏感度只能作为重规划线索，不能替代抓取状态估计。独立的接触监测、几何约束、工作空间限位和执行中止优先于任何选出的 h；失败接管时清除陈旧动作，记录真实执行而非未执行的预测。

## 10. 学习检查

- 能否解释方向导数、Frobenius 范数期望和最大奇异值的区别？
- 为什么平方分数与开根后的时间均值会改变候选排序？
- W=5 时为何不可能单靠默认算法选出 h=2？
- 为什么批处理不保证视觉只编码一次？为什么 GPU 延迟加速不等于端到端加速？

本页连接上一讲数值稳定性与后续控制调度。当前仅核查论文及公开源码，未执行作者 JAX/GPU 检查点、仿真或真实设备实验。