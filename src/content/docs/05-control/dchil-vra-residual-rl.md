---
title: "DC-HIL + VRA：冻结 π₀.₅ 的双通道人类纠正与残差强化学习"
description: "动作候选、接管溯源、反事实 critic、分位数残差权限、SAC 熵校准及工业复现实验"
sidebar:
  order: 45
---

> 2026-12-09 核查：[原论文 v1，2026-12-03](https://arxiv.org/abs/2612.05206)、[PDF](https://arxiv.org/pdf/2612.05206)、[EXPO-FT 官方仓库](https://github.com/pd-perry/expo-ft)、[openpi policy 接口](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/policy.py)。未定位 DC-HIL 专用公开训练源码或权重。下文工程接口、算例、图与 CPU 测试为独立教学设计，不是作者代码，不代表完成模型复现。

## 1. 从失败检测到可执行纠正

上一节 [TRACE](../trace-attention-failure-detection/) 解决何时预警；本节解决接管后如何学习。普通行为克隆只看人执行了什么，无法识别哪条自主指令本应被拒绝。冻结基座后，错误可能发生在候选生成、候选排序、修正能力三个位置。因此日志需要保留被替换的模型输出，而不只是最终执行轨迹。

![双通道残差强化学习系统](/Embodied-AI-Roadmap/diagrams/dchil-system.svg)

## 2. 输入、输出和候选选择

论文 III 节的配置为前视与腕视 RGB、末端状态、夹爪状态、固定任务文本。每项任务先用 15 条示教 SFT，再冻结模型。每次生成 8 条基座候选和 8 条编辑候选。完整块 H=16，仅执行 R=8，控制 10 Hz。七维命令中关闭旋转，故每块输出 56 个残差槽位而实际有效 32 维。注意这不是所有 π₀.₅ checkpoint 的默认动作 ABI。

令动作块基座样本为 $b_j$，有效维掩码 $M$，残差界为 $\beta$。可用重参数化采样表示为

$$
u_j=\tanh(\mu_\theta(s,b_j)+\sigma_\theta(s,b_j)\epsilon),\quad
\delta_j=\beta M\odot u_j.
$$

$$
\mathcal A(s)=\{b_j\}_{j=1}^{N}\cup\{b_j+\delta_j\}_{j=1}^{n_e}.
$$

$$
a^*=\arg\max_{a\in\mathcal A(s)}\min_{k\in I}\bar Q_k(s,a).
$$

论文使用 10 个 critic head，随机抽两个目标 head 取最小值来选择。保留未经修改的候选意味着在编辑无益时可回退，但 Q 排序错误时仍可能选择坏动作。不能将残差界当作设备安全约束。

通常的块级 TD 目标（论文式 4）：

$$
y_t=r_t+\gamma^R m_t\min_{k\in I'}\bar Q_k(s_{t+1},a^*_{t+1}).
$$

$m_t$ 在终止时为零，下一候选同样由 Q 选出，$I'$ 独立抽样。若仿真改为可变执行长度，折扣应改用真实执行步数。以每控制步 0.99 为例，8 步折扣约 0.9227，而不是 0.99。

## 3. 三类数据：来源和时间比数量更关键

| 数据来源 | 基座参考 | actor 辅助监督 | critic 普通 replay |
| --- | --- | --- | --- |
| A 在线接管 | 被替换候选对应的历史基座 | 有，带 critic 权重 | 有 |
| B 初始纯示教 | 缓存的基座候选 | 有，权重为 1 | 有 |
| C 自主或被后续覆盖的块 | 不视为人类示教 | 无 | 按原算法处理 |

冻结随机生成器并不等于确定性生成器。在线样本必须记录历史基座 $b$ 或同时保存自主提案 $a^{own}$ 及历史残差 $\delta^{hist}$：

$$
b=a^{own}-\delta^{hist}.
$$

例：自主提案 0.3，历史残差 0.1，人类指令 0.7，则基座 0.2，纠正需求 0.5。若事后重新采样得到 0.8，标签会变成 -0.1，甚至翻转方向。不能拿当前权重和任意随机种子补算历史基座。

### 推荐数据契约（本站）

~~~text
episode_id, decision_id, proposal_id, control_tick, timestamp_ns
observation_ref, instruction_id, base_checkpoint_sha, norm_stats_sha
base_chunk[H,d], own_proposal[R,d], historical_delta[R,d]
human_action[R,d], authorship_mask[R,d], actuator_mask[R,d]
executed_action[R,d], valid_time_mask[R], intervention_onset
reward, terminated, truncated, executed_steps, failure_reason
~~~

控制时钟与相机时钟要对齐；人工接管发生在块中间时，前半段仍属于自主行为。未来未执行动作没有真实人类监督。被覆盖标记不等价于人工来源。应保存原始数值而不是仅保存经过限幅的控制器命令。

## 4. Actor 通道：可达投影与软权重

将人类动作映射到与历史基座相同的归一化空间。人类有效作者掩码 $W$ 与可执行掩码取交集：

$$
\delta_i^*=W_i\odot\operatorname{clip}(a_i^H-b_i,-\beta,\beta).
$$

该投影是欧氏距离意义下轴对齐盒子的最近点。不能直接回归完整人类动作，也不能对超界标签强迫残差学习不可达值。

$$
e_i=\sum_j W_{ij}(\tilde\delta_{ij}-\delta^*_{ij})^2.
$$

在线数据用反事实人类动作与原始自主动作的在线 critic 均值之差决定权重：

$$
a^{H,cf}=W\odot a^H+(1-W)\odot a^{own}.
$$

$$
\Delta Q_i=\widehat Q(s_i,a_i^{H,cf})-\widehat Q(s_i,a_i^{own}),
\quad \rho_i=\operatorname{sigmoid}(\kappa\Delta Q_i).
$$

$$
\kappa=\min(\lambda/\widehat{\operatorname{RMS}}(\Delta Q),\kappa_{\max}).
$$

论文算法 2 将 A、B 分组分别求均值，再对存在的组平均。它并非对所有样本直接平均；示教量增加不能自动压倒接管信号。实现建议 RMS 加极小正数防除零，权重 detach，单独记录两组 loss。权重反映当前 critic 偏好而非真值；早期 Q 误判会影响监督。

## 5. Critic 通道：接管前的错误信用分配

![接管时序与分位数更新](/Embodied-AI-Roadmap/diagrams/dchil-detail.svg)

在稀疏终点奖励下，人类救回的成功轨迹可能给此前错误动作过高评价。论文 IV-A 式 10–12 用拒绝提案与最小替换提案构造同状态对照，注意符号与 actor 通道相反：

$$
A^{cf}(h)=[\bar Q_{\min}(s_h,a_h^-)-\bar Q_{\min}(s_h,a_h^+)]_+.
$$

若 Q 已认为人工动作更好，则此项为零；若 Q 反而高估被拒绝动作才纠正。这里全体目标 head 取最小，不能混同执行的随机两个 head 或 actor 的在线均值。

设接管在 h，前序窗口为 $[h-W_p,h-C]$，论文取 16 和 8：

$$
w(t)=\exp\left(-\beta_p\frac{h-C-t}{W_p-C}\right).
$$

$$
\tilde y_t=y_t-\operatorname{clip}(\lambda_{cf}w(t)A^{cf}(h),0,c).
$$

仅完整自主的历史块参与，窗口重叠时最先标记者优先。拒绝提案保留 critic 原始空间的未掩码值，不能将旋转槽清零后送去做 Q 对比。禁止将反事实当成环境中真实执行过的 transition。工程建议保存事件关联，训练时重算目标差，而不是写死伪奖励。

例：Q 对原提案给 0.9、人类替换给 0.5，正差 0.4；若权重 0.8、系数 1、上限 0.25，则 TD 只下调 0.25。若 Q 的排序相反则无下调。接管可能出于采集员偏好或外部故障；应标记原因并做负对照，不应把所有接管都当作策略错误。

## 6. VRA：为什么残差权限是需求分位数

若每个有效人类纠正分量的幅度为 $d_j=|a_j^H-b_j|$，目标超界率为 q，定义（论文式 13）：

$$
L_\beta=\frac{1}{|W|}\sum_{j\in W}\big[(d_j-\beta)_++q\beta\big].
$$

令 $\ell=\log\beta$，在界内且不在折点时，

$$
\frac{\partial L_\beta}{\partial\beta}=q-\Pr(d>\beta),\quad
\frac{\partial L_\beta}{\partial\ell}=\beta(q-\Pr(d>\beta)).
$$

超界太多则梯度为负，梯度下降增大权限；太少则缩小。对连续分布，稳定点对应 $1-q$ 分位数。离散夹爪有概率原子，应用次梯度条件而非强求精确超界率。只用 A 类在线真实纠正估计需求；B 类靠近基座的示教会改变分位数。

论文将 exp 后的权限裁剪到 0.02–1.0，初始 0.2，q=0.1，学习率 0.2。直接 clamp 的梯度在界外为零，可能永久卡在边界。本站建议额外比较 log 参数投影 SGD（允许向内恢复），并报告为不同实现，不冒充论文方法。

## 7. SAC 熵：为什么 β 变化要同步目标

在有效连续维数 D 上，尺度变换 $\delta=\beta u$ 的密度满足：

$$
p_\delta(\delta)=\beta^{-D}p_u(\delta/\beta).
$$

$$
\mathcal H(\delta)=\mathcal H(u)+D\log\beta.
$$

因此论文设

$$
\mathcal H_t^*=-D/2+D\log\beta_t.
$$

从 0.2 变为 0.6，D=32 时，熵偏移为 $32\log 3\approx35.16$ nats。若只修改动作尺度而不修改目标，温度会把缩放误认为探索不足或过多。tanh 的 Jacobian 也应包含在 log-prob 中；掩码后无效维是退化分布，不能对 56 维一概求连续熵。若夹爪实际采用离散策略，应重新推导其熵项，不能直接套连续变换。

## 8. 论文实验怎么读

表 VI–IX 自主评测的部分结果（非本站复测，基线 EXPO-FT 同样冻结 VLA）：

| 任务 | π₀.₅ SFT | EXPO-FT | DC-HIL | DC-HIL + VRA |
| --- | ---: | ---: | ---: | ---: |
| 仿真抓方块 | 3/30 | 19/30 | 22/30 | 25/30 |
| 实物抓方块 | 15/35 | 12/35 | 20/35 | 23/35 |
| 实物插孔 | 0/30 | 6/30 | 未报 | 24/30 |
| 实物拨杆 | 0/30 | 2/30（β=1） | 未报 | 21/30 |

拨杆的等权限对照说明收益不是简单扩大残差界。抓方块训练尾段的人工辅助成功率排序与完全自主评测排序不同。在线训练过程不可用辅助成功率冒充自主成功率。每任务评测数较小、训练曲线单次运行；没有证据支持跨任意工序泛化。原实验使用单张 96GB RTX PRO 6000 Blackwell，不等于 48GB 卡可直接运行相同配置。

## 9. 复现路径：从 CPU 到仿真

先运行本站独立测试：

~~~bash
python3 examples/dchil_residual_contract_cpu.py
~~~

再阅读 EXPO-FT 官方 README：服务端 learner 与客户端 actor 两套 Python/uv 环境；OpenPI fork 位于 expo_ft/agents/vla/openpi，DROID fork 位于 client/droid；入口 train_pi_robo.py 和 train_pi_robo_async.py。以下是基线准备命令，不包含 DC-HIL 实现：

~~~bash
git clone https://github.com/pd-perry/expo-ft.git
cd expo-ft
git clone -b expo_ft https://github.com/pd-perry/openpi.git expo_ft/agents/vla/openpi
git clone https://github.com/pd-perry/droid.git client/droid
uv sync
~~~

固定主仓库及两个 fork 的 commit、环境锁文件和模型 checkpoint 后再运行。不要将 DROID 客户端直接接真实设备；先以 robosuite 或 LIBERO 仿真 adapter 替代执行与奖励接口。openpi 输出动作需核对 action transform、归一化和时间轴；状态与候选数据在 GPU/CPU 之间传输时也必须保留历史标识。

独立移植顺序：①基座 SFT 与冻结校验；②候选池与 Q 排序基线；③接管 replay 溯源；④ actor 投影监督；⑤前序 critic 下调；⑥ VRA 与温度耦合；⑦全自动评测。每阶段留 checkpoint 与独立单元测试。

### 学习循环伪代码（独立设计）

~~~python
# all tensors carry decision_id; base and historical proposal are immutable
with no_grad():
    base = frozen_vla.sample(obs, n=8)
    edits = residual_actor.sample(obs, base)
    proposal = rank_with_target_critic(base, edits)
transition = sim_execute_with_override(proposal)
replay.insert(transition, immutable_provenance=True)
batch = replay.sample()
td = ordinary_chunk_target(batch)
td = lower_eligible_precursor_targets(td, batch, target_critic)
update_critic(td)
update_residual_sac(batch)
update_aux_actor(sample_groups_A_B())
update_authority(sample_live_A_only())
sync_entropy_target()
polyak_update_target()
~~~

先用 1–2 个短任务、固定训练步与固定随机初态，比较 frozen baseline、普通 replay、actor-only、critic-only、双通道、双通道+VRA，以及固定大权限对照。建议每组至少 3 个训练种子，报告接管次数、接管步比例、纠正超界率、完全自主成功率、循环耗时及 Q 排序准确率。4×48GB 可尝试分卡部署基座推理与 learner，但必须先测显存和传输延迟；不能将四卡显存视为单卡连续空间。

## 10. 工业应用与失败边界

抓早、抓高、插入偏移均可能需要局部动作修正；但缺少正确候选、视觉遮挡、接触不可观测、任务指令歧义等可能超出残差能力。优先选取可重复重置且具备明确成功条件的工序。对 0/100/300/500 条接管片段做等预算曲线，按工件、工位、采集员分组隔离测试；不能用接管的同一片段作为测试起点。

部署须另设速度、位置、接触力、碰撞及工作空间约束，独立于 learned β，人工接管具有最高优先级。β 学的是数据需求而非安全保证。对高精度 6D 动作，旋转应使用适当的 SO(3) 增量与坐标变换，不直接对欧拉角做任意加法。论文关闭旋转，迁移到旋转和灵巧手仍需验证。

与 CREST 的停止学习、TRACE 的失败监测、SteerUMI 的主动采集构成互补关系：检测触发复核，接管日志保留提案对照，双通道训练局部纠正，评测验证是否能在无人介入时恢复。这里没有证明基础模型获得新通用能力；冻结残差方案首先是任务适配手段。
