---
title: "GLA / MVP-LAM v2：从多视角人类视频学习通用潜在动作"
description: "两阶段干扰分解、可变视角聚合、离散动作监督与连续动作联合预训练"
sidebar:
  order: 53
---

> 2026-12-15 核查：[GLA 论文 v1（12月11日）](https://arxiv.org/html/2612.18079v1)，[MVP-LAM v1 ICML 2026](https://proceedings.mlr.press/v306/lee26am.html)，[v1 作者项目](https://jm-this.github.io/mvp_lam/)，[v1 官方代码与训练说明](https://github.com/jmSNU/mvp_lam)。未找到可核实的 GLA/v2 专用源码和权重。下文的算例、接口设计、图及 CPU 验证均为独立教学设计，不是作者实现或 GPU 复测。

## 1. 为什么普通 RGB 视频也有训练价值

只有两张相隔一定时间的 RGB 图像时，直接输出关节动作存在多解：人手与不同机械臂可以完成相同的物体状态变化，而相机移动也能造成图像变化。潜在动作模型（LAM）学习压缩后的变化描述，而非直接拟合某个机械臂的控制量。GLA 将这种描述用于 VLM 的语言式预测，再用有控制标签的数据学习真正可执行的动作。

![GLA 双阶段数据与训练链路，独立绘制](/Embodied-AI-Roadmap/diagrams/gla-mvp-system.svg)

假设一个工件在世界系中移动 20 mm，同时头部移动 40 mm，单目图像中工件相对于相机的位移可能为 -20 mm；固定相机却看到 +20 mm。把两个原始视觉变化都当作动作，产生互相冲突的标签。跨视角的共享码可以鼓励模型识别共同的操作事件，但不能保证恢复真实毫米尺度。

## 2. 第一阶段：干扰分支不是动作标签

为每段视频保留同一物理时间的视角集合。冻结 DINOv2，得到特征张量（以下 B、P、F 是教学接口维度）：

$$
o_t^{(v)}=f_{\rm DINO}(I_t^{(v)}),\quad o\in\mathbb R^{B\times V\times P\times F}.
$$

论文 §3.1 用任务文本的 T5 表征 $e_\ell$、当前及未来特征生成干扰码 $\xi^{(v)}$。这个阶段只学习重建，并非有真实的干扰标注。最邻近向量量化可写为：

$$
k^*=\arg\min_k\|h-c_k\|_2^2,\quad q(h)=c_{k^*}.
$$

$$
\hat o_{t+1}^{(v)}=D_\theta(o_t^{(v)},\xi_t^{(v)},e_\ell).
$$

$$
L_1=\mathbb E_{v}\|\hat o_{t+1}^{(v)}-o_{t+1}^{(v)}\|^2+L_{\rm VQ}.
$$

典型 VQ 损失的教学展开（具体系数以实现为准）：

$$
L_{\rm VQ}=\|\operatorname{sg}(h)-c_k\|^2+\beta\|h-\operatorname{sg}(c_k)\|^2.
$$

sg 是停止梯度。前一项更新码本，后一项约束编码器。直通估计器把量化输出的梯度近似传给编码器。这里的语言条件有助于模型利用任务描述，但仅凭重建损失不能数学上保证干扰码与任务无关；需要后续探针和消融检验。

## 3. 第二阶段：一个共享动作、多个视角解码

论文 §3.2 冻结第一阶段的干扰 query 与码本，重置其他模型参数（不是冻结整个第一阶段编码器继续训练）。新编码器产生各视角表征，然后由带可学习 query 的 View-Summarizing 层聚合为共享码。

$$
h_v=E(o_t^{(v)},o_{t+1}^{(v)}),\quad
z=Q(S_\phi([q;h_1;\ldots;h_V])).
$$

$$
\hat o_{t+1}^{(v)}=D(o_t^{(v)},z,\xi^{(v)}).
$$

$$
L_2=\mathbb E_v\|\hat o_{t+1}^{(v)}-o_{t+1}^{(v)}\|^2+L_{\rm VQ}.
$$

相比 v1 将某路动作码交换到另一路解码，v2 明确输出一个统一的动作序列，而且视角数可变。若采用 padding 批处理，必须给聚合器传入有效视角掩码。下面是独立的单头注意力教学简化，实际 VS 层为自注意力结构：

$$
\alpha_v=\frac{m_v\exp(q^\top k_v/\sqrt d)}{\sum_j m_j\exp(q^\top k_j/\sqrt d)},\quad s=\sum_v\alpha_v u_v.
$$

全无有效视角时直接拒绝样本，而不是除零或生成全零标签。若多个视角存在相关干扰，聚合仍可能学到共同背景而非操作；建议加入静态工件、仅头动、仅背景运动等负例。

![共享潜在码和有效视角掩码，独立绘制](/Embodied-AI-Roadmap/diagrams/gla-mvp-detail.svg)

## 4. 离散潜在动作如何进入 VLM

GLA 使用 Qwen3.5-4B + DiT 动作专家。冻结 v2 教师，每次视频转移产生四个离散索引，码本大小 16。它们的组合空间上限为：

$$
z\in\{0,\ldots,15\}^4,\qquad 16^4=65536.
$$

这不代表 65536 种已验证的操作技能；有效容量受码本使用率和相关性制约。VLM 增加 16 个专用 token，而不是为全部组合增加词表。

$$
L_{\rm LA}=-\frac14\sum_{j=1}^{4}\log p_\omega(z_j\mid I_t,\ell,q_t,z_{<j}).
$$

训练标签可由未来图像生成，但是 VLM 输入只允许当前观测、指令、可用状态和自回归前缀。未来图像不能进入策略上下文。独立移植时还应检查动作专家所用隐藏层是否可见 teacher-forced 的真值动作 token；如果训练可以看到而上线不可以，模型就可能产生目标泄漏。论文没有提供足够源码确认该 attention mask 的全部细节。

## 5. 连续动作专家：与 openpi 相反的流时间方向

论文使用 H=16，统一动作 D=60，状态维度 66。动作空间的两臂各占 26 维，另外 8 维供躯干、升降和头部。按 Appendix B 的类别构造独立索引映射，每臂为 6D 末端增量、1D 夹爪、7D 绝对关节、12D 手指关节。原文未给出的坐标约定、旋转编码及同一控制模式下是否双重监督，应从原始数据和未来源码另行核实。

$$
A^\tau=\tau A+(1-\tau)\epsilon,\quad u=A-\epsilon.
$$

$$
L_{\rm FM}=\frac{\sum_{h,d}M_{hd}(v_\psi(A^\tau,\tau\mid\Phi)-u)_{hd}^2}{\sum_{h,d}M_{hd}}.
$$

有效动作元素决定分母，不是固定 960。举例：单臂 7 个有效维度、16 帧，每个有效元素误差为 2，则正确损失 4，若用 960 作分母会错误地降至 0.467。

推理从噪声端 0 走到数据端 1，共四个 Euler 步：

$$
A^{\tau+1/4}=A^\tau+\tfrac14 v_\psi(A^\tau,\tau\mid\Phi).
$$

openpi 常用相反的时间约定；移植时必须同时改变插值、速度符号和积分方向，不能只把步数设为 4。

## 6. 联合训练：数据规模不等于有效控制标签规模

论文 Table 7 的总数据为 14130.8 小时；潜在教师与 GLA 的人类样本比例分别约 44% 和 30%。这是抽样比例，不是视频小时比例。人类视频参与离散监督，有有效控制标签的机器人样本另参与 FM。

$$
L=L_{\rm LA}+\mathbf 1_{\rm has\ action}L_{\rm FM}.
$$

实践中的混合批需明确归约：独立按有效样本数求 FM 平均与按全 batch 平均，两者会让人类数据比例改变时产生不同的有效梯度权重。论文未给出这项跨数据源的完整实现细节。建议记录每源采样概率、有效动作元素数、两项损失和对 VLM 的梯度范数。

论文报告 64 张 B200、10 万优化步、每卡 batch 24。按其全局 batch 1536 推算约 1.536 亿次样本曝光（非独立视频数）。四卡仅适宜做小规模验证、适配或蒸馏，不宜宣称等价复现。

## 7. 从 MCAP / EGO / UMI 构建统一样本

独立接口建议：

| 字段 | 含义 |
| --- | --- |
| episode_id, source_clip_id | 防止跨段取样和训练测试泄漏 |
| t_ns, next_t_ns, views[] | 同一物理时刻与预测间隔，保存每路采集时间 |
| valid_view[] | 遮挡、丢帧、不同设备的有效性 |
| instruction, state, state_mask | 状态缺失不能假装测得了零 |
| latent_ids[4], teacher_version | 离线伪标签及可追踪版本 |
| action[16,60], action_mask | 有控制标签时才填写有效槽位 |

固定相机、EGO 头戴、UMI 腕部应按统一时间基准同步，而不是按视频序号盲目配对。VLA 的预测间隔应使用物理时间：例如 30 Hz 的 6 帧间隔约 0.2 s，15 Hz 的 3 帧才是同一时间尺度。

$$
|t_{\rm camera}^{(v)}-t_{\rm ref}|\le\delta,\qquad t_{\rm next}>t_{\rm ref}.
$$

这里的同步阈值由设备测定，不是论文指标。取 $\delta=10$ ms、物体速度 0.5 m/s，仅时差就可能引入 5 mm 偏差。因此 LAM 可作为动作语义补充，却不能代替工业 6DoF 测量、夹爪状态及力控标签。

## 8. 如何从开源 v1 起步

先复现 v1 的公开路径，不把它冒充 v2。官方 README 给出了 Python 3.10、PyTorch 2.2 / CUDA 12.1、FlashAttention 2.5.5、OXE 与 Ego-Exo4D 数据准备。Bridge V2 的单视角轨迹在 v1 被过滤；v2 的动机之一正是解除这一限制。

~~~bash
git clone https://github.com/jmSNU/mvp_lam.git
cd mvp_lam
git rev-parse HEAD
# 按 README 建立环境、数据目录，检查许可与依赖兼容性
cd latent_action_model
torchrun --standalone --nnodes 1 --nproc-per-node 4 main.py fit --config config/lam.yaml
~~~

上述是 v1 官方启动入口，本站未执行 GPU 命令。先选小量 Bridge 双视角、Ego-Exo 同步片段，检查解码张量和码本占用，再进行如下独立 v2 移植：

1. 冻结 DINOv2，构建按 episode 对齐的转移索引。
2. 实现第一阶段语言条件 VQ 重建，保存 nuisance query/codebook。
3. 初始化第二阶段模型，实现 padding mask、共享码重建与单视角退化；检查冻结参数梯度。
4. 离线生成四个 token，固定教师版本；将 latent token head 接到 VLM，再接入连续 FM 动作专家。
5. 小批量过拟合和未来帧隔离检查通过后，才尝试四卡 LoRA / gradient accumulation。

CPU 合成测试入口：[gla_mvp_lam_contract_cpu.py](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/gla_mvp_lam_contract_cpu.py)。不需要 GPU、数据下载或网络；测试语义与真实权重无关。

## 9. 结果如何解读

论文 Table 1 的部分仿真成功率：

| 评测 | GLA | π₀.₅ | 评测性质 |
| --- | ---: | ---: | --- |
| LIBERO | 99.2% | 96.9% | 任务适配 |
| LIBERO-Plus | 92.9% | 85.7% | LIBERO 微调后分布外 |
| MolmoSpaces | 43.1% | 34.1% | 无目标 benchmark 微调 |

真实平台报告的是子目标完成比例；不能当成严格成功率。真实 held-out 任务的结果还经过约 300 小时目标平台多任务后训练。因此 zero-shot 表示未针对目标任务微调，不代表从未接触目标本体。论文消融提示仅动作监督可能损伤零样本能力；这并不能证明所有人类视频均有益。

工业实验建议：固定初始 VLM、训练步数、目标数据与评测种子，做四组：控制标签 FM 基线、FM+机器人 latent、FM+机器人及人类 latent、再增加多视角一致性。按工位、人员、源片段划分，报告真实成功率和视觉扰动下的退化；不能把相邻视频帧随机分入训练测试。

## 10. 质量闸门与局限

可用线性探针测量冻结码对真实 UMI 动作的预测力，报告平移和旋转误差；另比较同一事件跨视角码一致率、码本困惑度、只移动头部时的假动作率。

$$
{\rm perplexity}=\exp(-\sum_k p_k\log p_k),\quad
{\rm agreement}=\frac{1}{4}\sum_j\mathbf 1[z_j^{(a)}=z_j^{(b)}].
$$

高一致率可能来自码本坍塌，必须结合动作探针。无本体 RGB 不含力矩、接触力、精确轨迹和安全限位；语义正确不等于操作可达，必须保留本体适配与闭环评测。原论文也指出潜在标签质量与语言覆盖不足是限制。中文指令、动态头戴、镜面工件、精密装配均需独立验证。

下一步可先做 1/2/3 视角与 0/20/50 ms 人工时偏对照，并保持相同视频事件、教师版本、采样数量，判断多目硬件的增量价值是否真实存在。
