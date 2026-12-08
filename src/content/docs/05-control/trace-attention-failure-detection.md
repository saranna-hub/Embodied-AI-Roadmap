---
title: "TRACE：从动作注意力到在线失败预警"
description: "动作块内部关系、跨块因果时序、失败检测标注与校准、openpi 插桩及工业纠正数据回流"
sidebar:
  order: 44
---

> 2026-12-08 核查：[TRACE v1](https://arxiv.org/html/2612.06941v1)（2026-12-04 提交）、[openpi 的 gemma.py](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/gemma.py)、[pi0.py](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)。未定位可验证的作者专用检测器源码和权重。下文代码接口、数学例子、CPU契约与工业实验是本站独立设计，非作者实现或复测。

## 1. 为什么策略不知道自己失败了？

一次 VLA 推理产生未来多个控制指令，但并不保证未来一定发生。夹取过早、工件滑落、动作振荡都可能让策略在错误状态反复生成类似轨迹。直接观察最终动作，未必能区分有意等待与卡住；仅将专家隐藏状态平均成一个向量，也可能丢掉块内时序关系。

TRACE 的核心是监控动作 token 间的注意力结构如何随重新规划变化，而不是额外运行一个大模型来评价图像。检测器不改变冻结策略的权重，不产生新的动作。前序 CREST 教程关注完成与停止监督，本篇关注在线预警，二者并不互相替代。

![系统流程：冻结策略、注意力记录、时序预测及纠正数据](/Embodied-AI-Roadmap/diagrams/trace-system.svg)

## 2. 从 Flow Matching 到注意力张量

设第 $r$ 次重新规划输入为观测 $o_r$、语言 $g$，输出动作块 $A_r\in\mathbb R^{H\times d_a}$。为对齐 openpi 源码，令噪声端时间为 1，干净端为 0：

$$
X_s=(1-s)A+sE,\quad v^*=E-A.
$$

$$
X_{s-\delta}=X_s-\delta v_\theta(X_s,s;o_r,g).
$$

TRACE 论文采用另一时间方向的符号；实现必须按具体 scheduler 转换，不能照搬积分正负号。一次策略调用可包含多次去噪网络调用，不是单次速度场求值。

在某层某去噪步，动作 query 与视觉、语言、状态、动作 key 一起计算注意力。令 $S$ 为所有可访问 key 的个数：

$$
P_{b,h,i,j}=\operatorname{softmax}_{j}
\left(\frac{q_{b,h,i}k_{b,h,j}^{\top}}{\sqrt{d_h}}+B_{b,i,j}\right).
$$

设动作索引集合为 $\mathcal I_Q,\mathcal I_K$（在缓存存在时二者绝对位置不同），裁剪：

$$
M_{r,n,h,i,j}=P_{r,n,h,\mathcal I_Q(i),\mathcal I_K(j)}.
$$

关键：必须先在全部合法 key 上 softmax，再取子矩阵。例：一行视觉、动作、动作的概率为 (0.6,0.3,0.1)，提取后是 (0.3,0.1)，行和 0.4，而不是重新归一化的 (0.75,0.25)。后者丢失了动作 query 分配给视觉上下文的概率质量。该例是独立数学说明。

| 层级 | 形状 | 语义 |
| --- | --- | --- |
| 一次专家调用概率 | B×Nh×Q×K | query 和 key 可能不同长度 |
| 动作子块 | B×Nh×H×H | 只取真实动作 token |
| N 次积分均值 | B×Nh×H×H | 一次重新规划 |
| 多次重新规划 | B×R×Nh×H×H | R 是外部时序 |
| CNN 后 | B×R×192 | 论文特征宽度 |
| 因果预测 | B×R×1 | 每次重规划的风险 |

不要把去噪时间与重规划时间拼成同一个时序轴。前者是在同一观测下修正随机动作，后者包含真实环境反馈。

## 3. 空间结构与层选择

![块内注意力示意及跨块变化](/Embodied-AI-Roadmap/diagrams/trace-detail.svg)

论文对比注意力的强响应位置在多次规划中的变化。以下为独立可视化统计量，不是最终检测器：

$$
c_x(M)=\frac{\sum_{ij} jM_{ij}}{\sum_{ij}M_{ij}},
\qquad c_y(M)=\frac{\sum_{ij} iM_{ij}}{\sum_{ij}M_{ij}}.
$$

两维位置均以动作块索引定义，而非世界坐标。若四个动作位置中高权重区域由 (3,3) 逐步移动到 (0,0)，中心将向左上移动；停在同一位置可能提示停滞，但也可能是合理的等待。注意力不是因果解释，不能用单一热图判定碰撞。

论文 Appendix A 给出零起点层号12、18层专家、8头、80动作 token、10步去噪、每5个环境步重规划。选择层时可在训练成功轨迹统计注意力中心及前三强响应的移动趋势，用秩相关和首尾位移衡量。不同 checkpoint 或动作 horizon 需重新选择，不能强制套用第12层。层选择、归一化、阈值必须仅使用训练或验证数据。

$$
\bar M_r=\frac1N\sum_{n=1}^{N}M_{r,n},\quad
z_{r,h}=\frac{\bar M_{r,h}-\mu_h}{\max(\sigma_h,\epsilon)}.
$$

归一化统计固定于训练集；标准差近零时用 epsilon 防止除零。使用 FP32 累加；若 B=1,N=10,Nh=8,H=80，全部子块以 FP32 保存约 1.95 MiB，流式求和只需约 0.195 MiB，尚不含完整注意力、缓存和模型显存。实际高速 attention 内核可能不显式产生完整矩阵。

## 4. CNN 与因果时序网络

独立最小 PyTorch 设计：将头作为输入通道，三个 stride=2 的 3×3 卷积（8→32→64→128），空间尺寸 80→40→20→10；全局池化，再投影至192维。此为可实现的示例，不声称是作者卷积宽度。对小 horizon，可使用自适应池化；如果任务需要绝对位置，改为多格池化并做消融。

$$
e_r=W_e\operatorname{Pool}(\operatorname{CNN}(z_r))+b_e.
$$

接着使用三层因果 Transformer（论文使用 RoPE），在第 $r$ 次规划只允许读过去和当前：

$$
C_{ij}=\begin{cases}0&j\le i\\-\infty&j>i.\end{cases}
$$

$$
u_r=\operatorname{CausalTransformer}(e_{1:r})_r,\quad
p_r=\sigma(W_fu_r+b_f),\quad \hat\rho_r=h_p(u_r).
$$

训练 batch 使用 padding mask 与 causal mask 两者交集，padding 不参与 loss。线上可用递增 KV cache；需在 episode、策略版本、指令或 schema 切换时重置。最大历史窗口要在训练和推理一致，否则长期停滞可能被截断。RoPE 减弱直接读取绝对步数的捷径，但不能保证时长不泄漏。

## 5. 训练目标：失败标签不是失败发生时刻

终局失败标签 $y=1$ 施加在整条失败轨迹上，成功为0。失败轨迹开头也会被标为1，这是弱监督而非真正的逐帧故障标注。以平衡权重的二元交叉熵为例：

$$
L_f=-\frac1{\sum m_r}\sum_r m_r
[w_1y\log p_r+w_0(1-y)\log(1-p_r)].
$$

进度头仅在成功轨迹监督：

$$
L_p=\frac{\sum_r m_r(1-y)\operatorname{Huber}(\hat\rho_r-r/R)}
{\max(1,\sum_r m_r(1-y))}.
$$

$$
L_m=\sum_{r=2}^{R}\max(0,\hat\rho_{r-1}-\hat\rho_r),\qquad
L=L_f+L_p+0.5L_m.
$$

论文的单调正则按相邻有效位置计算；批处理时明确归一化方式并固定。进度是相对执行时间的代理，不是精确工序百分比；遇到返工时真实进度可能下降。论文 Appendix A 显示进度辅助并非在所有拆分都提升 AUC。因此要分别测试 failure-only 与双头模型。

建议每个 episode 记录：checkpoint、task_id、场景/对象、初始状态、重规划序号、采样时间、实际执行长度、去噪配置、注意力层/头、终局标签、独立人工故障区间（若有）、人工接管标记。一个 episode 的帧不能跨训练验证测试；同源重复轨迹也要分组。禁止将终局结果当作在线输入。

## 6. 报警逻辑与延迟推导

$$
s_1=p_1,\qquad s_r=\alpha p_r+(1-\alpha)s_{r-1}.
$$

$$
c_r=\begin{cases}c_{r-1}+1&s_r>\tau\\0&s_r\le\tau.\end{cases}
$$

报警条件 $c_r\ge k$，记录第一次触发。例：原始分数 0.2,0.9,0.9,0.9,0.9，$\alpha=0.5$ 时平滑为 0.2,0.55,0.725,0.8125,0.85625。阈值0.8、连续2次时在第5次规划报警。若每次执行5个动作、25 Hz，重规划间隔约0.2 s；从第2次高分到第5次报警约0.6 s（未计排队和额外延迟）。因此推理开销小不等于报警足够及时。

当分数从 $s_0$ 跳至稳定的 $p$，独立推导：

$$
s_n=p+(s_0-p)(1-\alpha)^n.
$$

只要 $p>\tau>s_0$，首次超过阈值所需步数满足

$$
n>\frac{\log((p-\tau)/(p-s_0))}{\log(1-\alpha)}
$$

（$0<\alpha<1$）。再等待 $k-1$ 次才能确认。若 $p\le\tau$，可能永不触发。必须使用严格大于而非大于等于；CPU 脚本覆盖这些边界。

## 7. 如何改造 openpi，而不改变动作输出？

已核查官方 JAX 实现：gemma.py 的 Block / Module 返回隐藏状态和 KV，层通过 nn.scan 扫描；pi0.py 的 sample_actions 先预填充 prefix cache，后续迭代处理 suffix 并从末尾 action_horizon 个 token 投影速度。它没有直接提供 TRACE 的注意力返回接口。不能仅凭缓存 K/V 恢复概率，还需要对应 query、位置编码、mask。

独立插桩步骤：

1. 固定官方 checkpoint、代码 commit、action_horizon、dtype；先保存固定噪声的原始动作输出与延迟。
2. 在 Attention 内部计算概率处保留选定层的动作子块。注意 grouped-query attention 的 head/group 维度，应还原为实际 query heads，不能把 KV head 数当 query head 数。
3. 将辅助张量通过 Block 返回值和 nn.scan 传递；可先实现所有层调试版本，再优化为选层采集。预填充阶段没有动作 query，应跳过。静态 shape 保证 JIT 可编译。
4. 迭代 carry 中用 FP32 累加 N 张子图，结束后除以真实计数。不要每个积分步 device_get 或 Python 日志打印。
5. 用原始与插桩版同输入、同噪声比较动作误差；单独统计捕获开销、显存和检测器延迟。若更换融合 attention 内核，比较数值漂移与控制表现。

伪代码（接口需自行实现）：

~~~python
cache = policy.prefill(obs)
x = fixed_noise
total = zeros((B, heads, H, H), dtype="float32")
for s in schedule:
    velocity, probs = policy.velocity_with_attention(x, s, cache)
    total += crop_action_queries_and_keys(probs, token_layout)
    x = x - delta * velocity
z = normalize(total / len(schedule), train_stats)
risk, memory = detector.step(z, memory)
alarm = rule.update(risk)
# If alarm: hand off to an independent recovery controller.
~~~

对实时部署，动作队列必须携带 obs_id 与 policy_version；迟到的风险不得套到后续无关请求。检测信号仅提供建议停机/接管，不直接证明下一条动作安全。

## 8. 评测指标：不要被高 AUC 误导

以 episode 最大发电风险作为阈值无关排序分数，报告 ROC-AUC；报警分类用

$$
\operatorname{bACC}=\frac12\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right).
$$

归一化报警时刻 $t_i/T$ 越早越好，论文 TWA 形式为

$$
\operatorname{TWA}=\frac12\left[
\frac1{|\mathcal P|}\sum_{i\in TP}(1-t_i/T)+\frac{TN}{|\mathcal N|}\right].
$$

未报警失败不贡献正类得分；分母为全部失败，不能只平均 TP。若 2 条失败一条在半程报警、一条漏报，2 条成功均未报警，则 bACC=0.75，TWA=0.625。必须固定评价 horizon 与索引约定。

论文 Table 2 的配对实验（200条 LIBERO-10，30失败）：TRACE TP/FP/TN/FN=27/5/165/3，Robometer=26/13/157/4；对应 AUC 0.982 与 0.968，bACC 0.935 与 0.895。Appendix A 报告检测开销0.28 ms/重规划（RTX 5090），并非策略整体耗时。所有数字为作者结果。

重要的反例：Table 11 中 π₀.₅ 未见任务的完整轨迹 AUC 为0.964，按任务最短长度截断后仅0.598。说明长度捷径及晚期证据不可忽视，不能把完整轨迹 AUC 等同于早期预警能力。工业评测建议同时报告固定时长、固定前缀和故障前提前量，另加每小时误报及漏报成本。

## 9. 从 CPU 到小规模 GPU 复现

先运行仓库根目录下的 python3 examples/trace_attention_alarm_cpu.py，检查裁剪不重归一化、积分平均、中心移动、因果前缀、报警阈值和评测公式。这不是训练好的模型。

建议使用 openpi 官方 LIBERO 权重先跑两项任务，各收集约100条成功/失败混合轨迹；故障不足时加入受控物体位移、遮挡或初始姿态变化，并保留扰动类型。收集到足够自然失败后，再按任务拆分为训练、验证和未见任务；四卡可并行采集不同 seed，冻结 VLA 后在单卡训练小检测器。实际显存以 profiler 测量。

| 消融 | 检查目的 |
| --- | --- |
| 时间步/轨迹长度基线 | 排除时间泄漏 |
| hidden mean + 同样 Transformer | 隔离注意力结构贡献 |
| attention + 单块 MLP | 隔离跨块时序 |
| attention CNN + causal Transformer | 完整检测器 |
| failure-only / 双头 | 进度监督价值 |
| 固定 horizon / 按任务截断 | 早期有效性 |
| 不同层、头、去噪步 | checkpoint 迁移与开销 |
| 预警但不干预 / 允许纠正 | 区分检测性能与闭环改进 |

用验证集选择阈值、连续长度和 EMA；按误报上限最大化 TWA 或最小化预定义成本，固定后评估测试集，报告三种种子和 episode 级置信区间。观察干预后会改变状态分布，应与不干预的离线检测基线分开评估。

## 10. 工业闭环应用

报警服务可触发暂停、独立状态确认、人工接管或安全退回。原始未干预轨迹与纠正轨迹应保留关联，不把接管成功直接当作自主成功。将报警前数秒观测、执行指令、实际状态和接管动作分别入库。失败轨迹可以训练检测器和价值模型，但不应作为成功动作的行为克隆目标。

对压装、柔性线束等任务，纯视觉与注意力可能缺失接触力、材料状态和不可逆损伤信息。必须与限位、力控和物理安全控制独立组合。TRACE 的输出不能替代功能安全认证。未进行真实设备复测。

学习检查：为什么动作子块行和小于1？为什么 N 次去噪不能当作 N 次环境交互？为什么进度头可能学会计时而非状态？如何区分预警准确率与实际恢复成功率？建议先用上述 CPU 算例回答，再实现 openpi 插桩。

参考：[TRACE §4–5 与 Appendix A](https://arxiv.org/html/2612.06941v1)、[openpi](https://github.com/Physical-Intelligence/openpi)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。
