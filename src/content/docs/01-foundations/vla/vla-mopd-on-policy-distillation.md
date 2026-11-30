---
title: "VLA-MOPD：多专家在线蒸馏与抗遗忘"
description: "π₀.₅ 的双层 on-policy 分布、ODE 局部转移蒸馏、专家路由和工业纠正数据闭环"
sidebar:
  order: 36
---

> 核查日期 2026-11-30。主来源：[论文 v1，2026-11-09](https://arxiv.org/html/2611.12286v1)、[作者仓库 libero-opd](https://github.com/yxuan1234/VLA-MOPD/tree/libero-opd)、[发布权重与评测说明](https://github.com/yxuan1234/VLA-MOPD/blob/libero-opd/docs/opd-gs500.md)、[保留能力配置](https://github.com/yxuan1234/VLA-MOPD/blob/libero-opd/examples/embodiment/config/opd/libero/spatial_opd_objkl.yaml)。已核对方法、发布说明和上述配置，不代表完成官方 GPU 训练或逐行核验 actor 源码。本站图、数学算例与工业方案均为独立教学设计。

## 1. 为什么单任务强化学习之后还需要整合

假设同一个工业操作基础策略分别针对抓放、定位和插装做了后训练，得到三个 checkpoint。直接把参数平均，不能保证三个策略的内部特征或动作分布相容；在线切换三个模型，又会引入显存、调度和切换边界问题。VLA-MOPD 将技能获取与技能整合分开：先获得有质量的专家，再让一个学生在自己的闭环访问状态上向专家学习。

普通离线 SFT 主要覆盖示教者访问的状态。当学生抓取偏高，下一时刻看到的是偏离正常轨迹的场景。若训练集从未包含这种场景，单纯增加正常轨迹重复数很难纠正它。DAgger 在学生访问的物理状态向专家询问动作；MOPD 更进一步，在生成每个动作块的中间噪声状态也询问专家。

![双层闭环与专家路由](/Embodied-AI-Roadmap/diagrams/vla-mopd-system.svg)

图1：本站原创架构图。外层闭环是环境交互，内层闭环是动作块的流积分；教师不控制学生采样轨迹，只在已访问状态提供局部训练标签。

## 2. 两个时间轴和张量契约

用 t 表示机器人重新规划时刻，k 表示 Flow Matching 数值积分步。两者不共享单位。设 H 是动作块长度，d 是模型内部动作维数，K 是积分步数，E 是实际执行前缀长度。论文实验中 LIBERO 的 H=10，RoboTwin 的 H=50，K=5。E 可以小于 H；生成的未来动作不等于实际已执行的动作。

| 字段 | 教学形状 | 含义 |
| --- | --- | --- |
| obs, instruction | B 个样本 | 当前图像、状态、任务语言 |
| teacher_id | B | 已知任务或 suite 对应专家 |
| x_chain | B × (K+1) × H × d | 学生快照的全部归一化 ODE 状态 |
| teacher_mean | B × K × H × d | 每个学生中间状态对应教师下一步均值 |
| valid | B × H | 已终止或 padding 的行无效 |
| executed | B × H | 真实执行前缀，仅用于追踪物理轨迹 |
| schedule | K+1 | 从 1 到 0 的单调 flow time |

注意 valid 和 executed 不必相同：规划得到的有效未来动作位置可以参与蒸馏，即使控制器只执行前缀。反过来，环境终止后的填充样本不能作为静止动作监督。论文的 d 是内部坐标维度，可能大于物理控制维度，官方目标匹配全部模型输出坐标；不要误把 7D 末端命令和模型内部 padded 维数混为一谈。

## 3. 从 π₀.₅ 的 Flow Matching 到局部转移

采用 openpi 常用的噪声在 s=1、数据在 s=0 的约定。线性插值训练目标可以写为：

$$
x_s=(1-s)a+s\epsilon
$$

$$
v^*(x_s,s,c)=\epsilon-a
$$

其中 a 为归一化动作块，条件 c 是观测和指令。生成时从高斯噪声开始，按递减时间积分。

$$
\delta_k=s_k-s_{k+1}>0
$$

$$
\mu_{\theta,k}(x,c)=x-\delta_k v_\theta(x,s_k,c)
$$

冻结当前学生为快照，使用它采样：

$$
x_0\sim\mathcal N(0,I)
$$

$$
x_{k+1}=\mu_{\bar\theta,k}(x_k,c)
$$

学生执行最终动作块的一部分得到新的物理观测。保存整个链，而不是只保存最后的动作。专家 i 在同一 x_k 上计算其期望转移：

$$
y_{i,k}=\operatorname{stopgrad}\left(x_k-\delta_k v_{\phi_i}(x_k,s_k,c)\right)
$$

关键：教师不需要从自己的噪声重新积分出一条独立轨迹。若用教师自己的中间状态去监督学生的不同中间状态，就不再是同一个条件下的局部场匹配。二者甚至可能处于不同的动作模式。

## 4. 为什么叫局部转移，而不是直接计算确定性 KL

在一个辅助的随机转移模型里，若学生与专家共享正定协方差，两个高斯的 KL 有解析式：

$$
D_{\mathrm{KL}}=\frac12(\mu_S-\mu_T)^T\Sigma^{-1}(\mu_S-\mu_T)
$$

取各向同性协方差，代入 Euler 转移：

$$
D_{\mathrm{KL}}=\frac{\delta_k^2}{2\sigma_k^2}\lVert v_S-v_T\rVert_F^2
$$

这是随机高斯模型的精确式。若两个确定性 ODE 输出不同，则对应的 Dirac 分布没有有限 KL；不能把无噪声 MSE 直接称作精确 KL。论文在实际确定性采样中使用代理目标：

$$
\ell_k=\frac12\lVert\mu_S-y_{i,k}\rVert_F^2
$$

$$
\ell_k=\frac{\delta_k^2}{2}\lVert v_S-v_T\rVert_F^2
$$

若 K=5 且均匀步长，速度差平方与转移差平方只差固定系数；但非均匀时间调度下，直接对速度求均值会改变优化权重。固定一个学生状态 x=0.8、步长 0.2，学生速度 1、教师速度 2，则学生下一状态 0.6、教师目标 0.4；半平方误差为 0.02。若步长减半，误差变为 0.005，不是 0.01。

![局部转移的数值例子](/Embodied-AI-Roadmap/diagrams/vla-mopd-detail.svg)

图2：本站原创。学生轨迹上的同一个 x 同时被两个速度场查询。教师箭头提供目标，而下一次采样仍由学生产生。

## 5. 梯度、mask 和缓存

定义一个 microbatch 的有效元素数：

$$
Z=\max(1,d\sum_{b,h}m_{b,h})
$$

对应论文附录的目标：

$$
L=\frac{1}{2KZ}\sum_{b,k,h,j}m_{b,h}(\mu_{S,bkhj}-y_{bkhj})^2
$$

若所有行无效，应该安全地得到零损失且不更新该 batch 的有效监督。真实工程需要先选出有效元素再计算，避免 NaN 乘零仍为 NaN；缓存落盘前记录 invalid 原因。对于 B=2、K=5、H=10、d=32 的教学例子，学生链共有 3840 个标量，标签 3200 个标量。FP32 下单是链和标签约 27.5 KiB，不含图像、语言和模型缓存；乘数万 observation 后要规划数据搬运和存储。

固定 x_k 和教师目标后的梯度：

$$
\nabla_\theta L_k=\delta_k^2 J_\theta^T(v_\theta-v_T)
$$

这里 J 是学生速度对参数的 Jacobian。无需反传穿过环境或整条采样轨迹，也不是 REINFORCE。分布由冻结快照提供，更新完再刷新。教师和学生的视觉语言前缀应分别编码；同一输入不意味着教师和学生的 KV cache 可共享。学生前缀在一个 microbatch 内跨所有 flow step 重用，因此要累加各步损失后统一 backward，否则可能重复释放共享计算图。

独立 PyTorch 伪实现（不是官方 API）：

~~~python
# chain: [B, K+1, H, d], target: [B, K, H, d]
# row_mask: [B, H], delta: [K]
def opd_loss(student, obs, chain, target, times, row_mask):
    x = chain.detach()
    y = target.detach()
    prefix = student.encode(obs)  # trainable student graph
    valid = row_mask[:, :, None].expand_as(x[:, 0])
    terms = []
    for k in range(len(times)-1):
        v = student.velocity(prefix, x[:, k], times[k])
        step = x[:, k] - (times[k]-times[k+1]) * v
        terms.append((step[valid]-y[:, k][valid]).float().square().sum())
    return sum(terms) / (2 * len(terms) * valid.sum().clamp(min=1))
~~~

实际分布式梯度累积中，各 microbatch 先独立归一化再平均，与全局有效元素均值不同。如果两批分别含 1、9 个有效元素且其均值损失是 4、0，则批均值为 2，全局元素均值为 0.4。对照实验必须固定统计方式；如果实现全局归一化，应明确这是变体。

## 6. 如何把错误访问状态变成数据资产

论文允许成功与失败 rollout 中的有效动作块都提供监督。失败是采样来源，不是自动的负标签；专家应在失败前后的可恢复状态生成合理的下一步。若物体掉出工作区、碰撞、传感器无效，专家本身也可能失效。工业部署不能把所有失败片段直接接入训练。

建议每条缓存记录至少有 policy_hash、teacher_hash、normalization_hash、episode_id、decision_time、task_id、flow_schedule、action_mode、frame_id、valid_mask、实际执行反馈、人工接管时间和专家可用性。一个教师无法解释其他本体的关节或坐标约定；在统一 TCP 表达后仍要经过运动学、可达性与控制约束验证。

下面是训练与数据闭环的伪代码：

~~~python
for iteration in range(num_updates):
    snapshot = freeze_copy(student)
    records = collect_rollouts(snapshot, envs, keep_flow_chain=True)
    for batch in group_by_teacher(records):
        teacher = bank[batch.teacher_id]
        assert batch.norm_hash == teacher.norm_hash
        with no_grad():
            batch.target = label_same_student_states(teacher, batch)
    for minibatch in iterate_valid_records(records):
        optimizer.zero_grad()
        loss = opd_loss_for_batch(student, minibatch)
        loss.backward()
        optimizer.step()
~~~

真实系统中采样、标签、更新可并行化，但要保证版本隔离，避免上一轮 teacher cache 被错误用于另一轮噪声链。实时控制路径只保留学生，不必部署所有教师。新技能若尚无专家，可先采集接管片段训练专门策略，验证后再加入教师库。仅靠失败结果不构成 MOPD 的监督。

## 7. 能力保留：同一学生如何避免灾难性遗忘

论文定义冻结初始模型作为参考教师：

$$
L_{\mathrm{total}}=L_{\mathrm{adapt}}+\beta L_{\mathrm{ref}}
$$

其中参考损失沿用相同中间状态匹配，只在保留任务上查询初始策略。它不是要求全部任务同时拟合两个教师。

公开的 spatial_opd_objkl.yaml 是一条具体实现：Spatial 路由 PPO 专家，Object 路由 Base SFT；每条记录只有一个教师目标，配置中的 kl_beta=0，并不是代码额外叠加一个显式 KL 惩罚。该配方通过两个任务的采样比例形成隐式保留权重。若改变任务比例，实际优化贡献也改变，不能只比较一个 beta。

建议维护一份独立的保留任务集合：工件抓放、不同尺寸工件、光照变化、空间位置变化。针对插装更新后，分别报告新任务增益与旧任务下降：

$$
F_i=S_i(\theta_{\mathrm{after}})-S_i(\theta_{\mathrm{before}})
$$

用相同初始状态、最大步数和成功定义测量，不能挑选不同难度测试集制造提升。

## 8. 公开实现核查与复现路径

官方仓库基于 RLinf，公开分支为 libero-opd。复现前固定源码 commit、仿真器版本、模型版本和归一化资产。已核对公开 README、gs500 评测文档、Spatial/Object 保留 YAML；主 actor 的具体函数与存储布局尚未逐行核验，不能把本站伪代码视为官方源码。

公开保留配置给出了 embodied_opd、flow_ode、语言模型 LoRA rank 32、teacher microbatch 4、actor microbatch 8、global batch 1024，以及不只筛选失败 episode 的开关。它使用两个 rollout epoch；四套件主实验另有四个 rollout epoch。配置中 actor 不限定只训练 action expert，结合论文可知学生语言 LoRA 与完整 action expert 更新，其他 VLM 参数冻结。教师共享初始学生的 normalization assets。

官方公开 gs500 是包含未合并 LoRA 的完整 checkpoint，并非仅下载 adapter 就能复现。发布说明中约 8.68 GB 权重需要 base SFT 和对应统计文件；评测加载器会在内存中合并 LoRA。建议先按官方 SHA-256 校验权重，再在隔离环境中加载可信权重。

复现顺序：

1. 从作者仓库 checkout libero-opd 并记录 git rev-parse HEAD，按其安装说明配置 RLinf、openpi、LIBERO、MuJoCo 和 Ray。
2. 先下载 Base SFT 与 gs500 Student；学生发布 revision 为 282d6ce8dd9c1ce34ea2bfe06fb88a40cee52cdf。只做评测不必下载两个专门教师。
3. 按 gs500 文档配置 PI05_SFT_MODEL_DIR、PI05_OPD_CHECKPOINT_DIR 等路径；在自己的 Ray 集群内运行四套件评测。先做少量 episode smoke test。
4. 再准备 S/O/G 与 LIBERO-10 两个公开教师，核对 normalization、H、d、K 和动作解码，使用官方主实验配置名 libero_sog_plus10_opd_ppo120_teacher_vlm_save50_x5lr。
5. 保留实验单独使用 spatial_opd_objkl 配置，不与四套件主实验混为一谈。运行 1 次更新，保存 teacher labels 和 mask，观察梯度有限性，然后才扩大 rollout 预算。
6. 主实验公开启动示例使用 8 GPU。四卡 48 GB 的独立试验应先减小并行环境、教师 microbatch 和 actor microbatch，检查 FSDP 与 offload，实际测量显存。不能承诺原预算在四卡无修改运行。

官网复现说明入口：[训练](https://github.com/yxuan1234/VLA-MOPD/tree/libero-opd)；[评测](https://github.com/yxuan1234/VLA-MOPD/blob/libero-opd/docs/opd-gs500.md)。CPU 契约脚本：[vla_mopd_contract_cpu.py](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/vla_mopd_contract_cpu.py)。它无需模型权重，检查数学和数据接口，不评估策略成功率。

## 9. 论文效果与真实性边界

论文报告的 LIBERO 四套件平均初始成功率为 75.4%，整合后约 98.9%；同样在学生访问观测上仅蒸馏最终动作的对照为 98.15%，所以中间转移监督的额外收益远小于整个 on-policy 整合的收益。RoboTwin 三任务中，学生从 73.0% 到 89.3%；Piper 三任务从 70.0% 到 90.0%。这些不是本站复测。

更值得警惕的是公开权重文档把成功曾经发生与最终仍成功分别列出：gs500 的四套件 success-once 为 98.85%，success-at-end 为 89.25%。Goal 和 LIBERO-10 的差距尤其大。前者可反映达成目标的能力，后者还涉及保持状态；装配到位后是否又被拔出是工业任务中特别重要的区别。官方也注明发布版加载器尚未重跑完整评测，训练时评测日志不能替代独立复测。

保留消融在近似新任务效果下，Object 下降 3.0 个百分点（参考路由），无参考下降 13.2 个百分点。该结果不能理解为零遗忘。原实验单个训练 seed，且预算以优化步数衡量；教师标签需要额外算力，不等同相同墙钟时间。专家获取成本也不能从比较中抹掉。对从每任务一条示教出发的实验，要同时说明专家已有的额外训练历史；不能宣称整套系统仅使用一条人类示教。

## 10. 工业小规模验证设计

优先挑一个易成功的抓放任务和一个误差敏感的定位任务。先用同一学生基础模型构建 baseline，分别验证两个专门教师是否真的有稳定纠错能力。以相同 reset、仿真步数、初始模型和评测协议比较五个方案：

| 组别 | 监督 | 作用 |
| --- | --- | --- |
| A | 普通混合 SFT | 静态数据基线 |
| B | 学生状态 + 教师最终动作 | 分离访问分布收益 |
| C | 学生状态 + 教师中间转移 | 测试内层蒸馏 |
| D | C + 旧任务参考路由 | 衡量遗忘 |
| E | 只使用失败记录的 C | 测试采样偏差 |

建议先做 16 个并行环境或更小规模 smoke run，每组至少三种随机种子，记录环境交互次数、教师前向次数、GPU 小时、成功率、接管率、终态保持率和任务耗时。不要在测试集上调 beta；独立留出工位布局或工件类别。教师不可靠时直接停止标签生成，增加人工纠正样本，而不是无限重试。

## 11. 读完应能回答

- 为什么教师必须看到学生的同一个 x_k，而不是自己的去噪链？
- 何时速度 MSE 与转移 MSE 等价到常数，何时不等价？
- 为什么教师和学生必须共享动作归一化但不能共享 VLM 前缀？
- 如何区分真实执行失败、数据缺失和动作块 padding？
- 为什么成功一次 98.85% 不等于最终成功率 98.85%？
- 若某任务尚无专家，先解决什么问题，再谈多专家整合？

下一步学习可结合本站 FlowDPG、RTC、视觉教师梯度几何和 InteractVLA 教程：分别处理专家获得、执行时延、梯度冲突与在线几何纠错；MOPD 的职责是将已获得的可靠技能整合到同一个可部署策略。
