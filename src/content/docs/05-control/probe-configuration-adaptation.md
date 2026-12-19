---
title: "ProBE：无目标示教的 VLA 工位配置适配"
description: "共享动作专家、逆动力学平均流匹配、神经元共享率与防遗忘正则"
sidebar:
  order: 59
---

> 2026-12-19 调研。原论文：[ProBE v1（2026-12-16），Shin 等](https://arxiv.org/html/2612.25949v1)，重点为 §3、表1–3、附录A。作者[项目页](https://donghyun1228.github.io/projects/probe/)本次访问失败；未取得专用训练代码或权重。[openpi 官方仓库](https://github.com/Physical-Intelligence/openpi)及[Pi0 源码](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)是基础模型参考。本文的图、梯度推导、CPU 检查与实验安排是独立教学，不是作者复现。

## 1. 为什么换工位会让同一技能失效

假设抓放任务没有变化，只改变固定相机外参或控制坐标轴。原策略在源配置学习了由像素到命令的映射；目标配置中，这个映射失效，但原本的抓取语义仍有价值。ProBE 将“如何在当前配置移动”和“做什么任务”分开：先在源配置建立双任务能力，再在新配置用简单自主运动更新同一动作专家。

![源配置训练与目标配置适配](/Embodied-AI-Roadmap/diagrams/probe-system.svg)

这不是从零训练 VLA，也不是无动作标签学习。它仍要求源任务示教、源与目标的探测动作日志，以及一套可安全执行自主移动的系统；节省的是目标配置的任务示教。

## 2. 坐标变更的可辨识性：先用解析基线

定义命令向量为 $u$，世界系位移为 $\Delta p$，简化为旋转加尺度：

$$
\Delta p=B u,\qquad B=\alpha R_z(\phi).
$$

当控制接口绕 z 轴旋转30度，要求世界 x 方向移动10 mm，则应发出的命令为

$$
u=B^{-1}\Delta p=\alpha^{-1}R_z(-\phi)\Delta p.
$$

若尺度为1，命令约为 (8.66, -5, 0) mm。如果仍发送 (10,0,0)，实际世界位移约为 (8.66,5,0) mm。这是工业场景中必须先排查的标定错误，不能一律交给网络吸收。

有已知世界位姿时，利用一组命令矩阵 $U$ 与测量位移矩阵 $Y$，可先拟合

$$
\hat B=YU^\top(UU^\top+\eta I)^{-1}.
$$

若命令仅沿一条直线，$UU^\top$ 退化，无法辨识完整映射。应以多个非共线方向采样，并比较解析标定、仅更新视觉编码器、共享动作专家三条路线。对于纯刚体外参变化，解析校正往往更可解释；对于未知图像表征与控制映射的联合变化，学习适配才更有意义。

## 3. 数据合同：两端观察与中间命令

独立建议使用下列记录接口，采样时以同一时钟的执行时刻和图像曝光时刻对齐。

| 字段 | 形状/类型 | 含义 |
|---|---|---|
| rgb_start, rgb_end | V×3×Himg×Wimg | 片段起点与终点的相机图像 |
| action | H×D | 两次观测之间真正执行的命令 |
| action_mask | H×D | 有效物理维度与时间步 |
| timestamp | H+1 | 严格递增的边界时间 |
| calibration_id, config_id | string | 相机标定与控制配置 |
| episode_id, split | string | 防止重叠窗口泄漏 |

论文探测运动保持夹爪打开、末端方向固定；IDM 不监督夹爪。仿真每配置约5万帧（20 Hz），真实实验约1.8万帧（30 Hz）。探测窗口长度分别为10、32步。工程上先用仿真验证，不允许随机目标越出已验证的安全区域；把碰撞、控制饱和、掉帧、跨轨迹窗口标为无效。仅有两端图像时，回到同一位置的往复运动可能不可辨识，不能作为强逐步监督。

## 4. 共享动作专家如何接收逆动力学任务

常规策略输入当前多视角图像与任务提示，输出连续动作块。IDM 输入同一相机起止图像的 token 序列，换成固定的逆动力学提示，但使用同一个视觉主干、语言主干和动作专家。两个分支在源阶段联合训练。

$$
A=(a_0,\ldots,a_{H-1})\in\mathbb R^{H\times D}.
$$

$$
\bar a=H^{-1}\sum_{h=0}^{H-1}a_h,\qquad \widetilde A_h=\bar a.
$$

这里均值不是实际路径，而是观测端点约束下的规范化目标。一般的 SO(3) 大角度旋转不能直接相加；此设计针对论文中的小增量命令与固定方向探测。归一化必须沿用源策略的动作统计量，不能把目标配置重新标准化后当作同一控制接口。

## 5. Flow Matching：先平均再平方的关键差别

![平均速度损失与共享率正则](/Embodied-AI-Roadmap/diagrams/probe-detail.svg)

沿用 openpi 的噪声时间约定，干净动作在时间0，噪声在时间1：

$$
x_\tau=(1-\tau)\widetilde A+\tau\epsilon,\qquad v^*=\epsilon-\widetilde A.
$$

设速度残差为 $e_h=v_{\theta,h}-v_h^*$，只对有效非夹爪物理维度进行监督。论文附录式 S1 的重点是：

$$
L_{\mathrm{IDM}}=\left\|\frac1H\sum_{h=1}^{H} e_h\right\|^2.
$$

普通动作训练则逐步监督，独立教学写为

$$
L_{\mathrm{task}}=\frac1H\sum_{h=1}^H\|e_h\|^2.
$$

两者的关系由方差分解得到：

$$
L_{\mathrm{task}}-L_{\mathrm{IDM}}=\frac1H\sum_h\|e_h-\bar e\|^2\geq 0.
$$

IDM 允许逐步残差彼此抵消。比如两个时间步速度误差分别 +1 和 -1，IDM 损失为0，普通损失为1。梯度为

$$
\frac{\partial L_{\mathrm{IDM}}}{\partial v_{\theta,h}}=\frac{2}{H}\bar e.
$$

所以 IDM 训练不能先调用已经对每步平方的 compute_loss 再平均；必须取得原始速度残差，并在时间维上先求均值。对于含不同时间长度或缺失维度的独立扩展，应逐维按有效计数归一化并跳过全空维度；这不是论文原始固定窗口公式。

源阶段损失为

$$
L_{\mathrm{prep}}=L_{\mathrm{task}}+L_{\mathrm{IDM}}.
$$

源任务仍用真实 chunk，不能用重复均值替换，否则会丢失接触与夹爪时序。

## 6. 神经元共享率：怎样决定哪些层更可塑

对准备好的模型分别输入源任务样本与源探测样本。论文附录 A.3 在首个去噪时刻统计两个分支的 MLP 正预激活频率。令

$$
p_{l,i}^{r}=\frac{\sum_n\mathbf1[z^r_{l,i,n}>0]}{N_r}.
$$

只统计有效 token（独立实现建议），不要把 padding 或不同 batch 数量直接当成激活差异。定义

$$
a_i=\mathbf1[\max(p_i^{task},p_i^{IDM})\geq0.01].
$$

$$
c_i=a_i\mathbf1[\max(p_i^{task},p_i^{IDM})<2\min(p_i^{task},p_i^{IDM})].
$$

$$
s_l=\frac{\sum_i c_i}{\sum_i a_i}.
$$

严格小于两倍：0.20 与0.10不算共享；0.12与0.10算共享。两者都接近零的神经元不进入分母。全层无活跃神经元时，独立保守实现令共享率为0并报警。该统计是相关性代理，不证明神经元因果贡献。应在不改变模型参数的情况下收集，并把 layer 名、模型 hash、采样 seed、token 数及阈值一起保存。

## 7. 目标适配：保留技能的软冻结

将源准备权重固定为参考 $\theta_l^0$，目标阶段的正则项为

$$
R=\sum_l(1-s_l^k)\|\theta_l-\theta_l^0\|_2^2.
$$

$$
L_{\mathrm{target}}=L_{\mathrm{IDM,target}}+\lambda R.
$$

$$
\nabla_{\theta_l}\lambda R=2\lambda(1-s_l^k)(\theta_l-\theta_l^0).
$$

以 k=10 为例，s=0.5、0.9、0.99 对应权重约0.999、0.651、0.096。注意 k 越大，只有非常接近1的共享层才明显放松约束。它不是 LoRA，也不是 Fisher/EWC；使用的是层级活动相似度和源参数 L2 距离。

论文冻结目标阶段 LLM；视觉编码器、动作专家各层受正则约束；动作输入输出投影和时间步 MLP 不施加该约束。目标阶段不需要保留源样本，但必须保存参考权重与共享率。参数求和不能在不说明的情况下替换成每层均值，因为层参数规模会改变约束强度。混合精度时建议在 FP32 计算差分。

## 8. openpi 代码改造与最小实验

基础入口见 openpi 的 Pi0.embed_prefix、embed_suffix、compute_loss 与 sample_actions。Pi0 使用图像 token 与语言前缀、动作 token 后缀以及块级 attention mask；IDM 改造应显式区分前后时间图像的顺序及有效 mask，避免后端把两个时刻当成一个相机的重复数据。仿真仅使用外部相机做 IDM 时，论文评估腕部视角使用准备阶段的视觉编码器；这会增加部署模型管理复杂度。

独立训练伪代码（不是作者 API）：

    prepared = copy(source_policy)
    for expert, probe in source_loader:
        task_residual = velocity_error(prepared, expert)
        idm_residual = velocity_error(prepared, repeat_mean(probe))
        loss = mean(square(task_residual)) + mean(square(mean_time(idm_residual_non_gripper)))
        optimize(prepared, loss)
    reference = frozen_copy(prepared)
    sharing = profile_mlp(reference, source_expert, source_probe)
    freeze_llm(prepared)
    for probe in target_loader:
        idm = mean(square(mean_time(velocity_error(prepared, repeat_mean(probe)))))
        reg = weighted_parameter_l2(prepared, reference, sharing)
        optimize_trainable(prepared, idm + coefficient * reg)

伪代码省略有效维 mask、优化器状态和随机噪声采样，实际必须逐项实现。首先固定 openpi commit 并运行官方 LIBERO 基线；使用 `gs://openpi-assets/checkpoints/pi05_libero` 起点，不能用未适配的基础 checkpoint 直接对比论文。其次运行仓库独立脚本 `python3 examples/probe_idm_contract_cpu.py`。再用两类仿真扰动（相机外参、控制命令绕 z 旋转）收集源/目标探测数据；做单 batch 梯度测试，确认共享专家参数可更新而冻结 LLM 不变。

| 参数 | 源阶段 | 目标仿真 | 目标真实 |
|---|---:|---:|---:|
| 更新次数 | 10000 | 10000 | 1000 |
| 学习率 | 1e-5 | 5e-5 | 5e-5 |
| 探测 batch | 32 | 32 | 32 |
| 正则 k | 无 | 10 | 10 |
| lambda | 无 | 视角0.005 / 动作旋转0.05 | 0.005 |

论文配置仅供参考，四张48GB卡能否全量训练需要实际测峰值显存；LoRA 是独立资源受限变体，不能宣称等价复现。先测试100、500、1000步，并记录原任务保留率、目标成功率、采样时长、显存与训练时长。

## 9. 实验结果与消融

以下是论文表1–3报告的成功率，不是本站复测。主表与消融使用不同评估 seed 数，不应混用。

| 配置变化 | 原策略 | ProBE |
|---|---:|---:|
| 动作轴旋转30° | 21.3% | 91.9% |
| 大视角变化 | 11.7% | 73.0% |
| 六项仿真变化平均 | 54.0% | 87.7% |
| 真机复合变化平均 | 54.2% | 92.4% |

真实实验含4任务，每任务36次试验。表3中仅独立 IDM 头时30°旋转成功率26.2%；共享头但无正则为61.8%；两者结合91.4%。这说明仅改善感知并不能充分解决动作接口偏移，但共享头也可能遗忘技能。建议额外加入解析坐标校正、均匀正则、随机共享率、冻结专家四个对照，并控制同样的探测数据、更新次数及模型初始化。

## 10. 工业应用边界与验收

适配适用于任务语义不变、配置发生变化的情形，不能把无目标示教等同于新任务学习。固定朝向、开放夹爪的无接触探测没有提供接触力、闭合时机、旋转运动或工艺成功标签。因此精密装配中，先验证几何标定与控制接口，再考虑数据驱动适配；用独立抓放/插接任务、未见工件与相机扰动评测。至少记录原配置保留率、目标成功率、位置误差、接管率及碰撞/急停数；评估集不用于选超参。若源任务下降明显或目标误差超限，回退已验证的模型版本。对 EGO/UMI 数据，观察配对与坐标校正思想可复用，但此论文需要真实执行命令，不证明纯人类视频就能提供相同逆动力学监督。
