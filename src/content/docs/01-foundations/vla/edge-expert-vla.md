---
title: "EE-VLA：多相机边缘视觉专家与动作侧融合"
description: "从单视角到多视角，拆解视觉 token 压缩、MoT 掩码、计算复杂度、缓存与边缘部署"
sidebar:
  order: 51
---

> 核查日期：2026-12-13。主来源：[Edge-Expert VLA v1，2026-12-10](https://arxiv.org/html/2612.15996v1)，第 3–4 节及附录 H、I。迁移参考：[openpi pi0.py](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)、[DINOv3](https://github.com/facebookresearch/dinov3)。本次未取得 EE-VLA 专用源码和权重。以下接口、算例、图、CPU 测试及小规模实验均为独立教学设计，不是作者代码复现。

## 1. 问题：增加相机为什么会拖慢策略？

例如在压装工位，头部视角能看清工装，却可能被手遮挡；腕部相机看见接触点，却不一定看得到下一工件。增设相机可以补齐信息，但如果每路图像都转化为数百个 token 再进入大模型，视觉编码器、VLM 和动作专家都要付出代价。

EE-VLA 的思想是将主要相机和任务语言留在原 VLM，辅助相机由独立小网络编码，在动作侧融合。与上一节 Gaia-VLA 的显式射线不同，本节关注视觉信息压缩与计算路径，不需要为每个 token 添加空间射线，也不因此获得严格的几何等变性。

![独立重绘的双路架构](/Embodied-AI-Roadmap/diagrams/edge-expert-vla-system.svg)

## 2. 输入输出：从像素到紧凑条件

以下统一记号：批大小 N，额外相机数 K，原 prefix 长度 L，动作 token 数 A，动作维度 D。主相机及语言得到上下文 H：

$$
H=F_{\mathrm{VLM}}(I_0,\ell).
$$

论文采用每路独立的 DINOv3 ViT-B/16（86M 参数），输入 256×256，选择 768 维 CLS 表征，再经 MLP 与 LayerNorm 映射到动作侧宽度：

$$
h_k=E_k(I_k)_{\mathrm{CLS}},\qquad z_k=P_k(h_k),\quad Z=\operatorname{Concat}(z_1,\ldots,z_K).
$$

| 张量 | 教学接口形状 | 备注 |
| --- | --- | --- |
| 主图像 | [N,3,h,w] | 保留原 VLM 预处理 |
| 辅助图像 | [N,K,3,256,256] | 按设备 ID 固定排序 |
| 辅助有效性 | [N,K] | 掉帧、过期、遮挡可区分 |
| 原始 CLS | [N,K,768] | 各相机编码器独立 |
| Z | [N,K,d_a] | 每路一个 token |
| 噪声动作 | [N,A,D] | 保持原 action ABI |
| 速度输出 | [N,A,D] | 不输出辅助 token 对应的动作 |

不能把 CLS 当成直接可解码的 6DoF 末端位姿。单 token 是对特征的汇聚，丢失细节的程度依赖任务监督；例如针孔对接可做 1、4、16 token 的消融。

各相机参数独立也意味着新增四路约增加 344M 编码器参数（不计 projection）。这不等于共享一个 86M 网络；是否共享权重需单独验证。

## 3. 两种动作侧集成方式

**交叉注意力型**（如 GR00T）：将辅助 token 作为条件记忆，与原 VLM 输出合并；动作 query 数量不变。

$$
C=[H;Z],\quad Q=XW_Q,\quad K_c=CW_K,\quad V_c=CW_V.
$$

$$
Y=\operatorname{softmax}(QK_c^\top/\sqrt{d}+M)V_c.
$$

这里先要保证 H 和 Z 在拼接维度兼容；若分支宽度不同，在投影处解决，而不是直接拼接不同特征宽度。

**MoT 型**（如 π₀.₅）：辅助 token 是完整的 action-expert suffix token，放在动作之前，并与原 prefix 逐层交互。

$$
X_{\rm suffix}=[Z;X_{\rm act}].
$$

注意这里不是仅添加 K/V；辅助 token 在每个去噪步都经过动作专家层的投影、注意力与 FFN。主 VLM 不读取它们，因此主 prefix cache 仍可以单独构建。

## 4. 掩码：为什么不能让边缘 token 看见噪声动作？

设 P 为原 prefix，E 为辅助相机 token，A 为动作 token。以下是布尔允许矩阵，行是 query、列是 key：

| query / key | P | E | A |
| --- | --- | --- | --- |
| P | 1 | 0 | 0 |
| E | 1 | 1 | 0 |
| A | 1 | 1 | 1 |

![注意力矩阵和计算量](/Embodied-AI-Roadmap/diagrams/edge-expert-vla-detail.svg)

可将 openpi 的累积 block ID 扩展为 P=0、E=1、A=2。令有效掩码为 m，块索引为 g：

$$
M_{ij}=[g_j\le g_i]\land m_i\land m_j.
$$

P 内原本可能有更复杂的掩码；应保留基线实现，而非覆盖成全双向。对于 π₀.₅ 的教学例，E 首 token 的 ar 标记为 True，其余 False；A 同理。K=0 时不得生成虚假的 E 起始标记。

注意遮挡或掉帧时，不能仅把无效 token 特征置零：线性层偏置和 softmax 分母仍会改变输出。还要屏蔽对应 key，处理全无效 query 的输出，避免 NaN。训练时和部署时使用相同的掩码与 position id 策略。

## 5. 计算量推导：为什么单 token 并不意味着动作侧永远更省？

设常规每路辅助相机产生 T 个视觉 token，B=KT。仅计算注意力 score 的矩阵元素（不是整个模型 FLOPs）：

$$
\Delta S_{\rm VLM}=(L+B)^2-L^2=2LB+B^2.
$$

在 MoT 中，常规方案增加 prefix key，但动作 query 数不变：

$$
\Delta S_{\rm conv}=A(L+B+A)-A(L+A)=AB.
$$

EE-VLA 则增加 suffix query 和 key：

$$
\Delta S_{\rm EE}=(A+K)(L+A+K)-A(L+A)=K(L+2A+K).
$$

再加入每层辅助 token 的投影、FFN 量级，设动作侧宽度 d、层数 n、去噪步数 R，得到粗略增量：

$$
\Delta C_{\rm conv}=O(RndKAT),\qquad
\Delta C_{\rm EE}=O(RndK(d+L+2A+K)).
$$

教学例 L=300、A=50、K=4、T=256、d=1024：

- 主 VLM score 新增 1,662,976 个元素（常规），EE 不增加；
- 动作侧 score 新增 51,200 vs 1,616 个元素；
- 加入近似 token 处理后，比较系数 12,800 vs 1,428。

上述是数量级估算，不能将比值当作实测加速。如果 A=1、T=8、d=1024，动作侧可能反而更贵。密集 attention 即使有 mask 也通常计算被屏蔽的位置；除非 kernel 真正跳过对应块，不能按照允许矩阵中 1 的个数报告 FLOPs。

## 6. Flow Matching 训练及 openpi 迁移

论文使用从噪声到数据的正时间。openpi 源码用相反时间方向，因此本文独立实现采用：

$$
x_t=(1-t)a+t\epsilon,\quad u_t=\epsilon-a.
$$

$$
\mathcal L=\mathbb E_{a,t,\epsilon}\|v_\theta(x_t,t;H,Z)-u_t\|^2.
$$

$$
x_{t-\delta}=x_t-\delta v_\theta(x_t,t;H,Z).
$$

原始模型的动作标签、归一化和 horizon 不变。改造时按下列源码路径操作：

1. 数据 transform 区分主图与 edge 图。不要将 edge 图继续放进原 obs.images，否则 embed_prefix 会再次处理它们。
2. 增加 encode_edge(observation)，返回 Z 和有效性；训练每个观测调用一次，推理在 Euler 循环外调用一次。
3. 修改 embed_suffix：在原动作 token 前插入 Z，扩展 input_mask、ar_mask。保留 π₀.₅ 时间 adaRMS 条件；不同分支 width 必须通过 projection 对齐。
4. compute_loss 中联合构造 prefix/suffix 的 mask 和 position；sample_actions 中使用相同 suffix 边界，并将 prefix mask 扩展到新 suffix 长度。保留最后 A 个 token 的 action_out_proj 切片。
5. 新观测到来后刷新 edge embedding 与 prefix cache；在同一动作块的各去噪步复用输入 Z，但不得直接假设各层 E 的 KV 可跨步缓存（时间调制及上下文可能改变其隐状态）。

最小伪代码（接口示意，并非可直接运行的 openpi patch）：

    z, edge_valid = encode_edge(obs.edge_images, obs.edge_valid)
    prefix = encode_host(obs.main_images, obs.prompt)
    cache = prefill(prefix)
    x = initial_noise
    for step in range(R):
        a_tokens, time_cond = embed_noisy_actions(x, t)
        suffix = concat(z, a_tokens)
        mask, pos = make_suffix_contract(prefix, edge_valid, A)
        hidden = action_expert(suffix, cache, mask, pos, time_cond)
        velocity = action_out_proj(hidden[:, -A:])
        x = x - velocity / R
        t -= 1/R

零新增相机和同噪声全屏蔽辅助 token 两种退化情况都应做比较；后者需要确认 position id 不偏移、无效 query 不污染输出。以固定输入和相同噪声比较训练完整前向与缓存推理的 velocity，排除路径不一致。

## 7. 从单机到边缘分布式

辅助编码器可以放在同 GPU 并行执行，也可在相机附近的处理器执行。若传输 FP16、768 维 CLS，每路 payload 为 1536 字节。四路 20Hz 的纯特征负载：

$$
D=4\cdot768\cdot2\cdot20=122880\ {\rm bytes/s}.
$$

对比未压缩 RGB 256×256×3 uint8、四路 20Hz 为 15,728,640 字节/s，理论纯 payload 相差 128 倍。实际网络还存在压缩视频、协议头、时间戳、队列延迟和重传；不能据此推断实际链路加速。

每条 token 消息建议包含 camera_id、capture_ts_ns、encoder_version、projection_version、dtype、shape、valid、特征。同步按曝光时间而非收到消息的时间；过期 token 按业务阈值屏蔽，不用无声复制旧值。

并行耗时下界近似：

$$
T_{\rm total}\gtrsim \max(T_{\rm host},\max_k(T_{E_k}+T_{{\rm tx},k}))+T_{\rm action}.
$$

还要计入排队、GPU 争用、同步屏障与网络尾延迟。论文的 offboard 中央板时延不等于整个分布式系统端到端时延。

## 8. 论文结果与复现边界

论文 RoboCasa-GR1 24 任务、每任务 50 episode 的结果：五相机 EE-VLA 在 π₀.₅ 为 59.2%，传统五相机为 45.2%，单相机为 30.7%；GR00T N1.7 为 66.3%、66.1%、51.2%。在 GR00T 上从单路扩展到五路的推理计算增量，作者报告 EE 25.0%、常规 214.5%。不能把该 FLOPs 数字直接套用到 π₀.₅。

论文训练预算很大（π₀.₅ 的表 S10 使用 64 张 H100）；无作者权重时，小规模独立实现只能验证路线，而不是复现上述成功率。

## 9. 可执行实验：从 CPU 合同到 4×48GB

仓库根目录执行：

    python3 examples/edge_expert_vla_cpu.py

脚本检查 mask 方向、缺失视角、score 计数、复杂度反例、payload 与反向时间 Euler；不需要 GPU。

小规模仿真建议：

- 从同一工位采集头部、双腕及外部相机的同步 RGB 与动作，保留 raw 数据。按 episode/工位划分，避免相邻帧泄漏。
- A 组单相机、B 组常规多相机、C 组边缘 CLS、D 组多 token（4/16）；同样任务、初始状态、数据量及训练步数。
- 初始仅训练 projection 和 action expert LoRA；先测显存，再逐步开放辅助编码器层。论文为 fine-tuned experts，不是冻结 DINOv3 的实验；冻结只作为资源约束的对照。
- 在腕部遮挡、主相机黑屏、辅助相机延迟、外参变动条件下测成功率和工序完成率。按相同噪声做单路消融；报告 p50/p95 端到端延迟、峰值显存、每次策略调用的 FLOPs、网络吞吐。
- 两个任务各 3 个种子，独立报告每任务结果与置信区间；不要拿少量任务结果直接对标论文全量 benchmark。

## 10. 对工业 EGO/UMI 的意义与限制

多目头戴鱼眼、腕部 UMI 和工位固定相机提供的视觉信息具有互补性。EE-VLA 使其不必全部进入大 VLM，但动态视角及鱼眼畸变带来的域差异仍需训练覆盖。对精密装配，先比较原图 patch 与 CLS 的接触点可辨性；若单 token 不足，采用局部 ROI 或多 token 不是失败，而是正确的精度–算力取舍。边缘特征不能替代原始采集视频，训练数据生产仍应保留时间戳、标定、编码器版本和原始帧。

检查题：为什么 MoT 中辅助 token 比 cross-attention memory 更贵？为什么仅将无效特征置零不等价于屏蔽？为什么中央板推理耗时不能代表闭环延迟？如何在固定训练预算下验证单 CLS 是否丢失毫米级接触信息？

延伸阅读：[Gaia-VLA](../gaia-vla-end-effector-rays/)、[π₀](../pi0/)。