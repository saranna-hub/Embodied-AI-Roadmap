---
title: "Web-VLA：第三人称互联网视频的显式动作预训练"
description: "从视频筛选、运动坐标统一、192维动作掩码、DDIM到三阶段数据配比搜索"
sidebar:
  order: 58
---

> 2026-12-18 调研。主来源：[Web-VLA v1，2026-12-16](https://arxiv.org/html/2612.25745v1)（§3、§4、表2、附录A.4/A.5）；[作者项目入口](https://fffstrong.github.io/Web-VLA/) 本次访问未成功；[WiLoR 官方工程](https://github.com/rolpotamias/WiLoR)、[Depth Anything 3 官方工程](https://github.com/ByteDance-Seed/Depth-Anything-3) 是组件参考，不是 Web-VLA 完整实现。下文推导、图示和小规模实验设计为独立教学，未取得 Web-VLA 专用训练代码、权重及数据，未做 GPU 复现。

## 1. 为什么第三视角有价值

与只通过视频预测未来图像的方案不同，本方法从视频抽取连续三维手部动作监督，直接训练动作专家。人手与设备采用独立物理槽位，共享视觉语言和动作模型参数；不是把 MANO 手指角直接复制为机械臂关节角。

![三阶段训练和数据流](/Embodied-AI-Roadmap/diagrams/web-vla-system.svg)

三阶段分别承担操作知识学习、跨本体域衔接和目标任务适配。第三视角带来多样性，但无法替代高精度 EGO、UMI 和真实执行数据。先建立明确的训练合同，再讨论规模。

## 2. 数据生产：语义与几何分支并行

原始视频应先确认授权、隐私、去重及来源；再按镜头切分，筛除无手物交互片段。粗筛之后，用时序定位和 Gemini 2.5 Pro 细化事件边界与描述，独立视角分类器检查标签一致性。几何分支利用 ViTPose 定位双手，WiLoR 重建 MANO，DA3 估计相机参数，并进行 BA 优化。语义与几何必须对齐到同一原始时间轴。

| 生产层 | 输入 | 输出 | 失败处理 |
|---|---|---|---|
| 粗筛 | 视频、镜头边界 | 交互候选片段 | 丢弃无交互 |
| 语义 | 候选片段 | 动词、物体、起止、视角 | 冲突复核 |
| 几何 | RGB | 左右手、内外参、有效位 | 跳变检查 |
| 事件对齐 | 两支路结果 | episode + 帧级掩码 | 局部遮挡不必整段删 |
| 配比 | episode 特征及分类 | 采样清单 | 长尾、重复和质量审计 |

论文报告从约150万小时到85,242.59小时，保留约5.68%，不是每小时原始视频都能变成训练数据。工程上同时监控原始时长、通过时长及真正有效的动作维度时长。切镜头不得跨越动作 chunk；对重复视频按源视频、场景与近重复组划分训练/验证。

## 3. 长尾再采样不是复制数据

令分类组和语义聚类组的帧数为 $n_g$，教学上可定义稀有度（具体指数需核对论文附录）：

$$
r_g=(n_g+\varepsilon)^{-\alpha},\qquad \alpha>0.
$$

论文式(1)将两类稀有度归一化后融合：

$$
w_x=0.6q_x/\bar q+0.4t_x/\bar t.
$$

完整 episode 无放回采样，避免拆散连续动作。组帧数而非片段数反映时长占比。质量门控应先于稀有度加权，否则稀少但错误的手部轨迹会被放大。独立实验可把分组数缩至20，比较均匀、按时长、按稀有度三种方案；报告独立任务覆盖与标签噪声，不仅报告样本量。

## 4. 将未来动作统一到当前相机坐标

设 $T^A_B$ 将 B 系点变换到 A 系。头部或手持相机移动时，每帧手腕位置原本处在不同相机坐标，直接做差会把相机自运动当成手部动作。论文式(3)的等价写法为：

$$
T^{C_t}_{h,t+i}=(T^W_{C_t})^{-1}T^W_{C_{t+i}}T^{C_{t+i}}_{h,t+i}.
$$

对于刚体变换 $T=(R,p)$：

$$
T^{-1}=(R^\top,-R^\top p).
$$

$$
p^{C_t}_{h,t+i}=R^W_{C_t}{}^\top(R^W_{C_{t+i}}p^{C_{t+i}}_{h,t+i}+p^W_{C_{t+i}}-p^W_{C_t}).
$$

例如相机沿 x 移动0.2 m，静止手的相机坐标从0.5 m变成0.3 m；补偿后仍为0.5 m，正确动作位移为0。平移按同一参考系相邻帧差分：

$$
\Delta p_i=p^{C_t}_{h,t+i}-p^{C_t}_{h,t+i-1}.
$$

旋转先在 SO(3) 上求相对变换，再编码 Euler；局部/全局旋转差、Euler 轴序与单位必须写入 ABI 并固定。以下为局部旋转的一种独立实现约定，不声称是作者代码：

$$
\Delta R_i=R_{i-1}^{\top}R_i.
$$

$$
R_i=R_{i-1}\Delta R_i.
$$

相机尺度如果错误，平移监督仍然错误。BA 重投影误差小不保证毫米级绝对尺度；应使用已知长度或标定板独立验证，并检查 DA3 输出外参方向、单位及左右手坐标约定。对于 EGO/UMI，可直接使用经过标定的世界位姿，但需同步 PTS，禁止跨断轨插值。

## 5. 状态与动作 ABI：不能把零值当作不存在

![状态与动作槽位、掩码和条件注入](/Embodied-AI-Roadmap/diagrams/web-vla-detail.svg)

附录表7给出半开索引，机器人末端状态采用 Rotation6D，动作采用相对平移及 Euler；人体手腕为绝对相机系状态、逐步相对动作，另有每手45维局部手指角。

| 模块 | 状态索引 | 动作索引 |
|---|---|---|
| 人体双手 | 0:102 | 0:102 |
| 双臂关节 | 102:116 | 102:116 |
| 双末端 | 116:134 | 116:128 |
| 平行夹爪 | 134:136 | 128:130 |
| 灵巧手 | 136:180 | 130:174 |
| 躯干、底座、保留 | 180:192 | 174:192 |
| MANO shape 保留 | 192:212 | 无 |

状态掩码与状态拼接得到424维，再经 MLP 投影。每条训练样本动作是16×192张量。人手、双臂、夹爪的物理意义不同，槽位分离避免强行重定向。时间、遮挡、接口三类有效性取交集：

$$
M_{i,j}=m_i^{\mathrm{time}}m_{i,j}^{\mathrm{visible}}m_j^{\mathrm{interface}}.
$$

按数据源与本体分别统计有效维度的均值和方差，先标准化再置零无效槽。

$$
z_j=(x_j-\mu_j)/\sigma_j.
$$

有效的零值代表真实静止或标准化后的均值，不能据此推断 mask。无有效动作的 chunk 应跳过；NaN 在进入算子前清洗，不能指望乘零消除。

## 6. PaliGemma-2 + DiT：不是 pi0 的 Flow Matching

每个224×224视图编码为256视觉 token；不同相机数直接拼接 token。PaliGemma-2 3B 输出一个学习的 Cognition Token。该 token 经投影后作为 DiT 前缀，也与扩散时步及七类接口 embedding 一起提供 AdaLN 条件。状态 token 和带噪动作 chunk 在 DiT 内进行自注意力；没有额外的 cross-attention 分支。下式是标准条件归一化的教学表达：

$$
\mathrm{AdaLN}(h,c)=\gamma(c)\odot \mathrm{LN}(h)+\beta(c).
$$

论文采用噪声预测扩散（100步 cosine schedule），而非 pi0 的速度场 Flow Matching。前向加噪：

$$
A_k=\sqrt{\bar\alpha_k}A_0+\sqrt{1-\bar\alpha_k}\epsilon.
$$

$$
L=\frac{\sum_{i,j}M_{i,j}(\hat\epsilon_{i,j}-\epsilon_{i,j})^2}{\sum_{i,j}M_{i,j}}.
$$

仅有效坐标贡献梯度。逐样本求均值再 batch 聚合，和全 batch 按有效元素聚合不同，需记录选择；训练时复用一次 VLM 前向给8组噪声，节省视觉语言计算但不是8个独立视频。DDIM 确定性更新的通用推导：

$$
\hat A_0=(A_k-\sqrt{1-\bar\alpha_k}\hat\epsilon)/\sqrt{\bar\alpha_k}.
$$

$$
A_{k'}=\sqrt{\bar\alpha_{k'}}\hat A_0+\sqrt{1-\bar\alpha_{k'}}\hat\epsilon.
$$

模型输出通过有效槽位选择、反归一化和控制接口适配后才能执行。不能将192维全部直接发送到设备。

## 7. 三阶段训练与配比

| 配置 | Stage 1 | Stage 2 |
|---|---|---|
| 主要数据 | 互联网手部动作 | EGO、真机、仿真 + 互联网回放 |
| 论文规模 | 约85K小时 | 约8.85K小时 + 10% replay |
| 全局 batch | 4096 | 2048 |
| VLM token 预算 | 约180B | 约100B |
| 语言/DiT LR | 1e-5 / 1e-4 | 同左 |
| 视觉编码器 | 冻结 | 冻结 |
| 状态 dropout | 0.1 | 0 |

Stage 1 先冻结语言主干5000步，再解冻；Stage 2 前3000步冻结语言主干，随后 warmup。第三阶段全模型可训练。不能将论文的全局 batch 直接搬到四卡；应按有效 token、梯度累积及训练吞吐量计算预算。图像几何增广应同步调整动作与内参：

$$
\mathcal H=K'R_{\mathrm{aug}}K^{-1},\qquad p'=R_{\mathrm{aug}}p.
$$

多目、关节空间训练不直接使用单目图像旋转或镜像增强，除非已建立完整的本体、语言与坐标等变合同。论文在 Stage 2 禁用了这些增强。

## 8. Astra：验证反馈驱动的数据选择，不是在线 RL

下游任务的演示嵌入平均为原型，利用余弦相似度从前两阶段检索候选。三层树先区分人类/设备，再区分第一/第三视角及真机/仿真，最后按任务拆分。固定辅助样本预算 $B$：

$$
\bar e_k=\frac{1}{|\mathcal D_k|}\sum_{x\in\mathcal D_k}\phi(x).
$$

$$
s(x,k)=\frac{\phi(x)^\top\bar e_k}{\|\phi(x)\|\|\bar e_k\|}.
$$

$$
w_l\ge0,\quad\sum_lw_l=1,\quad n_l=\lfloor Bw_l\rfloor.
$$

每轮同预算比较候选配比，论文每层2轮、每轮10个候选，共60组候选微调评价。工程缩小版可以先以固定验证集比较4种配比，再对优胜区间细化。整数预算尾差、候选不足与检索重复需确定性处理。不能使用最终测试集调参，不能将反馈搜索称为环境交互的策略梯度。

## 9. 复现路线（独立最小实验）

1. 阅读 WiLoR README 的模型资源与 demo.py、DA3 README 的 Python API；各自按官方许可获取权重，记录 commit 与 checkpoint hash。先分别用20段授权视频检查手部关键点与相机轨迹，核验外参方向，再关联 PTS。禁止把 DA3 的相对尺度直接当作米。
2. 在固定标定工位录制少量第一/第三视角同步片段；人为移动相机且保持手静止，验证第4节的运动补偿负对照。构建统一 schema（source_id、episode_id、pts、K、T_world_camera、hand_pose、state、state_mask、action、action_mask、interface_id、calibration_id）。
3. 运行仓库 CPU 合成检查：python3 examples/web_vla_action_contract_cpu.py。该脚本不调用作者模型，只检验坐标、掩码、扩散及预算。
4. 先训练小型视觉条件 DiT（建议缩短 token 与 batch），打印每个来源的有效动作维数、loss、梯度范数，做单 batch 过拟合。再接公开 VLM；冻结视觉主干，比较仅 EGO/UMI 与加入授权第三视角数据的同 token 预算训练。
5. 选抓放和精密插接两个仿真任务，固定评估种子与样本预算，分离工件实例、纹理、相机扰动；记录成功率、误差、耗时、跨域遗忘。GPU 训练和作者端到端结果在本教程均未验证。

最小训练伪代码（非作者 API）：

    for batch in loader:
        a, mask = batch.action, batch.action_mask
        if not mask.any():
            continue
        a = where(mask, a, 0)
        context = encode(batch.images, batch.prompt, batch.state, batch.state_mask)
        k, eps = sample_noise(a.shape)
        noisy = sqrt(alpha_bar[k])*a + sqrt(1-alpha_bar[k])*eps
        pred = dit(noisy, k, context, batch.interface_id)
        loss = where(mask, (pred-eps)**2, 0).sum()/mask.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

实际实现要正确广播 k、处理混合精度和梯度累积，并保证 padding 不影响有效动作。上述 where 是伪代码；在真实网络中还需在前向前排除非有限输入。

## 10. 消融解读、限制与工业价值

论文表2（RoboTwin 2.0 C2R，50任务平均，非本站复测）：

| 训练设置 | 随机环境成功率 |
|---|---:|
| 从头训练 | 38.80% |
| 仅 Stage 2 | 53.76% |
| 仅 Stage 1 | 54.24% |
| Stage 1 + 2（无 RSI，仅 Ego） | 57.06% |
| Stage 1 + 2（无 RSI，Ego+Exo） | 65.02% |
| 完整模型无 Stage 2 replay | 68.44% |
| 完整模型 | 76.22% |

等 token 的 Ego+Exo 相比 Ego Only 提升7.96个百分点，但同时改变了语料多样性，不能归因于视角本身。回放收益7.78个百分点属于该实验设置，不是任意工业任务的最优比例。真机 OOD 平均：PiPER 67.0%、Sharpa 56.7%，仍然需要各自50/100条任务演示。建议把第三视角定位为低成本多样性预训练、EGO/UMI 定位为精确动作监督、真机或仿真定位为目标域适配；在受控工位中以尺度误差、接触动作准确率及精密插入成功率决定是否引入数据，而非以视频小时数替代质量。

独立研究优先级：相机运动补偿 → 有效维掩码 → 三源混训 → 回放 → 配比搜索。完整85K小时数据、作者训练代码、权重和计算资源未核实可取得，不能将组件复现等同于 Web-VLA 全量复现。
