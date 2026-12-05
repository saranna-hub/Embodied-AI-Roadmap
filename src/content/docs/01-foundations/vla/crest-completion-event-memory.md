---
title: "CREST：完成事件监督、因果记忆与 VLA 停止策略"
description: "从执行失败中构造正确停止标签，事件分段记忆的概率推导、π₀.₅ 后训练和 EGO 工序质检"
sidebar:
  order: 38
---

> 核查日期：2026-12-05。[论文 v1](https://arxiv.org/html/2612.05789v1)（2026-12-03 提交），重点核查第 3 节、表 2/5、附录 A/C。[作者项目页](https://showlab.github.io/CREST/) 和 [作者仓库](https://github.com/showlab/CREST) 本次未能访问，论文标注训练代码待发布。下文实现是独立教学方案，不是作者代码；报告数值是论文结果而非本站复测。基础 VLA 实现参见 [openpi JAX pi0.py](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)。

## 1. 为什么做完了还会重复抓取？

以三次装配为例，末端每次返回相同观察位置，图像相似但历史已完成数量可能分别为 0、1、2 或 3。只用当前帧时，最优动作仍然可能不唯一。这是观测混淆而非单纯视觉检测误差。若只增加停止标签，不约束记忆，模型也可能提前停止。

![CREST 两条学习路径与推理边界](/Embodied-AI-Roadmap/diagrams/crest-completion-system.svg)

将任务写成部分可观测控制问题。观测为 $o_t$、目标为 $q(K)$，因果记忆 $h_t=M_\phi(o_{0:t})$。动作条件分布为

$$
p_\theta(a_t\mid o_t,q(K),h_t).
$$

若两个不同完成状态映射成同一个 $h_t$，任何确定性动作头都无法同时满足两者的正确动作。故需要改变监督的内容，而不是仅增加动作头容量。

本讲与 PICES 的执行长度选择互补：低敏感度并不意味着任务已完成；与 MOPD 不同，CREST 可以直接利用经验证的完成后失败前缀构造新监督，不需要每个失败状态都有动作专家。

## 2. 数据契约：尝试、完成、控制时钟

设第 $j$ 个真实完成事件发生在执行动作索引 $s_j$，下一观察才看到其结果。论文的完成计数为

$$
c_t=\sum_{j=1}^{K}\mathbf{1}[s_j<t].
$$

**不能写成小于等于**，否则在尚未执行的动作上泄漏完成真值。完成事件必须是经验证的任务里程碑，例如工件正确落位且释放稳定，而不是夹爪合拢或视觉相似度达到阈值。

| 字段 | 形状/类型 | 契约 |
|---|---|---|
| episode_id, parent_id | string | 回流及切片共享父源，按父源划分 |
| obs, timestamp | T 帧 | 观察时间与动作应用时间区分 |
| action | T×7 | 6DoF 增量及夹爪命令，单位与控制器绑定 |
| event_steps | J 个整数 | 严格递增、经独立验证 |
| goal_count | integer | 当前指令的目标，不是实际完成值 |
| valid_action | T×D bool | 未观测的动作和不支持的维度为 false |
| valid_event | T bool | 未知状态不强行标为零 |
| source_type | enum | demo / rollout / aligned / failed / ego |

例：动作 3 完成第一次，动作 8 尝试失败，动作 11 完成第二次。索引 3 的观察计数仍为 0，索引 4 为 1，失败后的索引 9 仍为 1，索引 12 为 2。若数据只有成功/失败 episode 标签，不能凭空恢复这些时刻；先建立事件审阅与时间戳接口。

## 3. 停止动作重标注：不把失败动作教回去

假设一次失败 rollout 曾经全部完成，之后再次闭合夹爪破坏成果。设最终完成索引 $s_K$，后续首次从非正变为正的夹爪命令索引为 $b$。作者在 LIBERO-Mem 使用六维零位移与打开夹爪的目标。

$$
a_{\mathrm{stop}}=(0,0,0,0,0,0,-1).
$$

论文把从完成索引到再次闭合之前的动作替换为停止，并舍弃闭合以后的观察。对更小目标 $m$，同一历史可以切片为新的指令 $q(m)$，但仅限同物体、场景和技能的合法兄弟任务。

![完成时间轴、闭合边界与有效动作掩码](/Embodied-AI-Roadmap/diagrams/crest-completion-detail.svg)

独立实现需注意一处时序边界：论文公式以 $s_m$ 为 STOP 起点，而事件标签在 $s_m+1$ 才增加。如果本地数据的 action[s_m] 正是使物体落位的动作，则直接覆盖它可能抹掉完成动作。必须先核对日志动作/观察约定；本站示例显式保留该动作，选择下一观察作为停止起点。两种约定不能混用。

$$
\widetilde a_t=\begin{cases}a_t&t<b_{\mathrm{stop}}\\a_{\mathrm{stop}}&b_{\mathrm{stop}}\le t<b\\\text{invalid}&t\ge b.\end{cases}
$$

注意这里的 STOP 是一个控制动作，不是结束 episode 的布尔信号。对负载悬挂、吸盘、压装等，打开夹爪可能危险。实际应用要定义位置保持、力控卸载或保持夹持等控制器专用终止动作，再由独立安全条件约束。不能照抄 LIBERO 的符号和单位。

对于 50 步动作块，切片末端不足 50 步时，不能把缺失的未来观察对应动作一律当 STOP。有效掩码区分“确实可监督的 hold”与“未知尾部”。被截断后绝不能拼接另一个 episode。

## 4. 事件监督：如何让记忆可读出完成量

单状态记忆使用线性分类器产生 0 至最大计数的分布：

$$
p_t=\operatorname{softmax}(Wh_t+b),\quad L_e=-\log p_t[c_t].
$$

这不是把实际计数作为推理输入。目标只用于训练，推理仍然需要从历史本身推断进度。若计数类别不均衡，本站建议先用不加权基线，再报告按计数分层准确率及早停混淆矩阵，不直接拿全局准确率作结论。

对多个候选记忆，令归一化权重为 $w_b$、预测真实类别的概率为 $p_b[c_t]$，边缘化后

$$
L_{\mathrm{mix}}=-\log\left(\sum_b w_bp_b[c_t]\right).
$$

不能把它替换为逐分支交叉熵均值。例：两分支权重相等，对真实类的概率为 0.9 与 0.1；边缘 NLL 为 0.693，平均 NLL 为 1.204。由 Jensen 不等式，

$$
-\log\sum_b w_bp_b\leq-\sum_b w_b\log p_b.
$$

论文失败反例模式另用 pooled memory 再分类。这也不等价于混合概率，因为 softmax 是非线性的。

$$
\bar h_t=\sum_b w_bh_t^b,\qquad p_{\mathrm{pool}}=\operatorname{softmax}(W\bar h_t+b_0).
$$

## 5. ESM：从分段隐变量到在线 beam 更新

论文的 ESM 保持 4 个分段假设；每个包含当前段状态、已关闭段的循环归档、段数、段龄以及概率权重。每一帧从每个假设扩展 stay/switch 两个候选，形成 8 个候选。当前段切换时先写入历史归档，再开启新段。

独立教学推导：令候选在看到新特征之前预测 $\hat e$，采用各向同性高斯观测模型（仅作解释），则负对数似然与平方预测误差成正比。先验 hazard 决定是否切换：

$$
\ell_{b,z}=\log w_b+\log p(z\mid h_b)-\gamma\|\hat e_{b,z}-e_t\|^2.
$$

取最高的四个候选，再以 log-sum-exp 稳定归一化：

$$
w_i=\frac{\exp(\ell_i-\ell_{\max})}{\sum_{j\in\mathrm{TopB}}\exp(\ell_j-\ell_{\max})}.
$$

之后才用当前特征更新候选的活动状态。先吸收当前特征再预测当前特征会破坏创新误差的含义。实现伪代码：

    for each history frame:
        candidates = []
        for hypothesis in beam:
            for transition in (stay, switch):
                proposal = transition_prior(hypothesis)
                predicted = predict_before_observation(proposal)
                score = log_prior + log_hazard - gamma * squared_error(predicted, feature)
                candidates.append((proposal, score))
        beam = normalize_and_prune(candidates, B=4)
        beam = update_active_states(beam, feature)
        output_memory = readout(argmax_weight(beam))

段数 $n_b$ 不是物理完成计数 $c_t$。同一次操作可能包含多个视觉段，失败也可能触发段切换。不能用达到内部计数 cap 作为完成判据。诊断时可报告

$$
\mathbb E[n]=\sum_b w_bn_b,\qquad H(w)=-\sum_b w_b\log w_b.
$$

4 分支均匀时熵为 $\log 4$；熵低表示假设集中，不一定意味着模型正确。实际 beam pruning 对梯度如何处理必须在实现时明确；原始训练代码尚未取得。

## 6. 失败数据只教记忆，不教坏动作

论文将失败反例与正常数据分开处理。正常数据有动作/视频任务监督与事件监督；失败反例不进入动作损失，且其视觉编码梯度被切断。辅助头与共享记忆仍获得梯度。

本站建议把以下逻辑做成独立 dataloader 路由：

    clean_feat = encoder(clean_obs)
    clean_h = memory(clean_feat)
    fail_h = memory(encoder(fail_obs).detach())
    task_loss = action_loss(clean_h, clean_action, clean_mask)
    event_loss = event_ce(clean_h, clean_count) + event_ce(fail_h, fail_count)
    # compute gradients separately; clip before addition

如果共享参数的任务梯度 $g_a$ 与事件梯度 $g_e$ 采用分别裁剪（论文阈值 1.0），则教学实现写成

$$
g=\frac{g_a}{\max(1,\|g_a\|/C)}+\frac{\lambda g_e}{\max(1,\|\lambda g_e\|/C)}.
$$

不能先合成再裁剪，两个更新不同。例：$g_a=(10,0)$、$\lambda g_e=(0,1)$，分别裁剪得到 (1,1)，合成后裁剪接近 (0.995,0.100)。这不是保证两损失不冲突；若希望监测冲突，可记录余弦相似度，不默认引入额外优化算法。

关键验收：只用失败 microbatch 反向传播时，动作头无梯度，视觉编码器无梯度，记忆与事件头可以有梯度。不要仅凭 loss 数值为零判断，检查 optimizer 参数组、weight decay 与动量是否仍会移动不应更新的参数。

## 7. 与 π₀.₅/openpi 对接的源码边界

核对 openpi 基础源码的 compute_loss、embed_prefix、embed_suffix、sample_actions：默认损失对动作维求均值；若需屏蔽无效时间/动作维，应在该归约之前处理。推理前缀 KV cache 只构建一次，故可将因果记忆投影为条件 token，再随观测更新；这属于本站建议，并非 CREST 作者代码已验证的注入点。

令归一化动作块 $A\in\mathbb R^{B\times H\times D}$，按 openpi 时间约定，噪声为 $\epsilon$：

$$
x_\tau=(1-\tau)A+\tau\epsilon,\qquad u_\tau=\epsilon-A.
$$

$\tau=1$ 为噪声，$\tau=0$ 为动作；采样沿负时间积分。具有有效位掩码 $M$ 的独立损失定义为

$$
L_a=\frac{\sum_{b,h,d}M_{bhd}(v_\theta(x_\tau,\tau,o,h)-u_\tau)^2}{\max(1,\sum_{b,h,d}M_{bhd})}.
$$

注意：无效维应填有限安全值且与有效位隔离；仅在 loss 中乘零不足以防止 NaN 或跨维条件污染。

论文附录 A2 的预训练模型实验使用冻结 ESM、512→1024 投影、全参数微调（并非 LoRA）、每轮 2000 步、有效 batch 32、预测 50 步执行 10 步。该实验只启用停止重标注，不是在 π₀.₅ 上同时训练两项 CREST 设计。不要将“辅助头零额外成本”误解成“在原始无记忆 π₀.₅ 中加入 ESM 也免费”。

本站建议四张 48GB Ada 先做冻结骨干或 LoRA 与小型 GRU 验证，而非承诺全量微调可装下。记录 GPU 峰值、吞吐与 batch；通过后再对齐论文。确保训练和推理都使用同一个因果记忆路径。

## 8. EGO 工序理解：没有控制动作也能监督进度

作者在两个视频数据集上用因果视频特征、循环记忆和二分类错误头。完成事件的定义随数据集改变，不能把人类视频伪造为机器控制标签。本站建议将 EGO 的任务监督定义成

$$
L_v=-y\log \hat y-(1-y)\log(1-\hat y),
$$

并附加已审阅步骤的计数交叉熵；EGO 源的控制动作掩码全部为 false。对有装配撤回的流程，不宜用永远增长的单计数代替真实状态，改用经过确认的工位/工件状态向量及撤销事件（工程扩展，论文未验证）。

训练、验证、测试按原始 recording 与操作者分组；切片共享 parent_id，绝不跨集合。流式错误检测阈值只在训练折上选择，测试时固定；视频 step-end 标签不应被直接视为线上已知边界，若要在线连续检测需另设因果边界估计。报告 AP、AUROC、每分钟误报和延迟，而不只报帧级准确率。

## 9. 实验应怎样阅读

下表为论文表 2 的 π₀.₅+冻结 ESM、官方 unseen、严格任务成功率；R1 起始模型为 R0（17.5%），后续为各轮 matched parent。每轮对比不同训练数据策略，不能把所有差值当同一个独立 A/B。

| 轮次 | 普通示教延续 | 完成对齐 | 差值 |
|---|---:|---:|---:|
| R1 | 17.8% | 27.8% | +10.0 pp |
| R2 | 22.7% | 44.5% | +21.8 pp |
| R3 | 32.0% | 48.7% | +16.7 pp |

最终仍有大量失败。论文在从头训练的 ESM 中报告 sealed unseen3 24.9%→40.3%。从头模型的受控同帧实验里，联合监督优于单独停止标签；但不能把从头训练结果与预训练 VLA 的结果混在一个曲线上。完整七次重复、可逆交换任务仍困难。结论应限于已测试的场景与指标。

严格成功率要求任务完成后一直保持到终点。本站建议同时记录 ever_success、strict_success、overact、premature_stop、timeout 与接管次数。设 N 次 rollout：

$$
R_{\mathrm{strict}}=N_{\mathrm{strict}}/N,\quad R_{\mathrm{over}}=N_{\mathrm{ever\ but\ not\ retained}}/N.
$$

后式是本站保持失败率的定义，不等同于论文专门的再次抓取计数；须按失败原因细分。还需统计达到完成后的 hold survival，区分真正事件与观察终止造成的右删失。

## 10. 可复现路线与工业回流设计

在仓库根目录运行纯 Python 独立契约验证：

    python3 examples/crest_completion_contract_cpu.py

覆盖事件索引、停止/切片边界、未知尾部掩码、混合 NLL、稳定 beam、严格成功率和梯度裁剪几何的合成反例。它不训练真实网络，也不重现作者实验。

最小训练路线（本站设计）：

1. 固定一个仿真任务族：同一工件放置 1/3/5 次，固定训练/测试初始状态集合。
2. 采集 demo 与 baseline rollout，保存动作、观测、完成事件、是否破坏成果和失败原因。
3. 建立仅正常示教、仅停止对齐、仅事件监督、两者同时训练四组；加计数打乱、随机暂停两个负对照。
4. 用冻结视觉编码器+GRU 先跑出因果记忆，再尝试 ESM；检查记忆可读出真实完成数而不是时间。
5. 冻结已验证的记忆，再接 openpi π₀.₅；从相同 checkpoint、相同数据预算开始每轮对比。
6. 预先锁定严格成功、过动作、少一步早停、延迟及保持失败指标；三种子并报告样本数与不确定性。

适合工业数据管线：把完成里程碑、事件来源及可信度、纠正前缀、坏动作隔离做成可版本化数据资产。成功后继续无效抓取和失败尝试应作为不同错误族。上线前必须保留独立安全监控、设备终止动作验证与异常处理；本方法不是安全认证，也不是自动纠正所有失败的强化学习算法。

### 源码与证据待补

- 作者 [CREST 仓库](https://github.com/showlab/CREST) 及 [项目页](https://showlab.github.io/CREST/) 本次访问失败，尚未核验论文附录 C 所述 CSV、权重与训练入口。
- 作者表 A2 与 openpi 基础源码已核查；上述张量契约、停止边界修正、掩码、实验指标与 CPU 脚本属于独立教学实现。
- 后续若取得官方数据，应逐 episode 比对事件索引、动作符号、分段归档及失败梯度路由，再运行完整闭环评测。
