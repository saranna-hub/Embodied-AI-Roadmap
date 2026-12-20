---
title: "Ego-MINT：视频与动作共享的多尺度行为词表"
description: "初始相机坐标系、跨模态残差量化、自适应前缀监督与连续动作流匹配"
sidebar:
  order: 60
---

> 2026-12-20 调研；以 [Ego-MINT v2（2026-12-16）](https://arxiv.org/pdf/2612.19892v2) 的图1、式1–12、表I–IV为准。首次提交为12月12日。[作者项目页](https://renming-huang.github.io/EgoMINT/) 可定位但未提取完整内容；[前作 MINT 官方代码](https://github.com/RenMing-Huang/MINT) 的 README、训练及评测入口已核查，不能将其权重视为 Ego-MINT 权重。下文图、具体阈值示例、张量合同与实验设计为本站独立教学，不是作者实现。

## 1. 核心问题：视频能教意图，不一定能教电机命令

直接模仿人手轨迹会把人手尺寸、相机运动、关节自由度和噪声一并传给模型。没有动作标签的视频则连这种监督都不存在。Ego-MINT 让离散行为层接受弱监督，而连续控制层接受目标本体的强监督。与 Web-VLA 的显式动作标签生产不同，这里不强求每条 RGB 视频先得到可信的连续轨迹。

![三个阶段：共享词表、策略训练和部署](/Embodied-AI-Roadmap/diagrams/ego-mint-system.svg)

例如人将螺母移动到孔附近，粗行为可能是接近、对准，细行为才涉及插入时的精确旋转和接触。人类视频对前者有用，但仅凭图像无法确定目标机械臂的关节命令或接触力。

## 2. 数据合同与监督路由

论文表I总计约11,128小时，按真实机器人、仿真、人类估计动作、纯视频分组，分别约3218、4077、1933、1900小时。时长占比不是训练采样概率，不能直接当作 batch 配比。

| 数据源 | 输入与可用标签 | 行为词表训练 | 策略连续动作监督 |
| --- | --- | --- | --- |
| 真机、仿真 | RGB、EEF、关节、标定 | 配对及跨模态重建 | 有 |
| 带估计动作 EGO | RGB、手关键点或虚拟夹爪 | 配对及视频分支 | 无 |
| 纯 EGO 视频 | RGB，无动作真值 | 视频重建、可靠前缀 | 无 |

建议统一存储 episode_id、source_clip_id、embodiment_id、timestamps、rgb、T_WC、T_WE、gripper_width、joint、action_type、valid_mask。缺失字段保留 mask 而非零填充后参与监督。用同一来源视频分组切分 train/val/test，避免相邻窗口泄漏。下文以 B 为批量、H 为动作时间步、N+1 为视频帧数，D 为动作维数；这些符号不是论文发布的固定接口尺寸。

## 3. 将手部几何投到同一个观察坐标系

论文 III-C 用拇指尖与食指/中指的加权点组成虚拟两爪。以米为单位：

$$
q=0.7p_{\rm idx}+0.3p_{\rm mid},\qquad c=(p_{\rm th}+q)/2
$$

$$
g=\|p_{\rm th}-q\|_2,\qquad d=q-p_{\rm wrist}.
$$

论文仅简述由腕到爪方向构造朝向，并未完整给出所有轴及左右手约定。工程实现可取闭合轴 x 和腕向 z，经 Gram-Schmidt 正交化再构造右手系（独立建议）：

$$
x=\frac{q-p_{\rm th}}{\|q-p_{\rm th}\|},\quad
z=\frac{d-x(x^\top d)}{\|d-x(x^\top d)\|},\quad y=z\times x.
$$

$$
R=[x\ y\ z],\quad R^\top R=I,\quad \det R=1.
$$

手指重叠或两轴近共线时拒绝该帧，避免除以零。左右手的轴符号需要用真实夹爪标定确认；虚拟开度不等于真实驱动器行程。

约定 T_AB 将 B 系坐标变换到 A 系，T_WC 为相机在世界的位姿。固定动作块首帧 t0 作为参考：

$$
T_{C_0E_t}=T_{WC_0}^{-1}T_{WE_t}.
$$

若手位姿首先在当前相机系估计，则：

$$
T_{C_0E_t}=T_{WC_0}^{-1}T_{WC_t}T_{C_tE_t}.
$$

与论文式1等价。一个静止物体在世界 x=0.5 m，头部移动0.1 m：当前相机中的 x 会从0.5变成0.4，首帧坐标中的 x 仍为0.5。直接监督逐帧相机坐标会让网络误学0.1 m动作。注意首帧锚定并不能消除 SLAM 尺度误差；缺失度量尺度不能通过矩阵乘法恢复。转到控制基座时另需已知 T_BC0，而不是直接执行相机坐标。

## 4. 共享 tokenizer：两个编码器，一个行为码本

视觉分支以冻结 DINOv3 逐帧输出特征，经时空 Transformer 与学习查询产生动作潜变量 f_v 和场景潜变量 f_env。后者走独立量化器，减少背景进入行为词表。动作分支使用左右臂共享权重的编码器将动作序列映射为 f_a。

$$
(f_v,f_{\rm env})=E_v(\Phi(I_{0:N})),\qquad f_a=E_a(A^L,A^R).
$$

建议接口：视频 [B,N+1,P,C]，动作 [B,H,2,D]，行为潜变量 [B,2,L,d]；L 为潜序列长度。单臂数据用有效臂 mask。论文未明确给出所有 token 尺寸与量化阈值，不能把此接口称为官方配置。

![残差量化与前缀截断的独立示意](/Embodied-AI-Roadmap/diagrams/ego-mint-detail.svg)

每尺度先计算尚未解释的残差，再做近邻查询，共享同一个码本 C：

$$
r_k=\operatorname{Down}_k(f-\hat f_{k-1}),\qquad
s_{k,i}=\arg\min_j\|r_{k,i}-C_j\|_2^2.
$$

$$
\hat f_k=\hat f_{k-1}+\operatorname{Up}_k(C[s_k]),\qquad \hat f_0=0.
$$

粗尺度 token 数少、覆盖长时间行为；细尺度逐渐补充残差。它不是语言词，也不是直接可执行的关节角。例：标量残差0.93，经码本 {0,0.5,1} 选择1，剩余 -0.07；更细尺度再解释剩余信息。真实模型应在高维序列上学习码本，而非手工设置。

## 5. 为什么共享码本仍可能不对齐

视频编码器可能用码字 A 表示抓取，而动作编码器把同一行为映射到码字 B。共享参数并不强制语义对应。论文联合使用配对 latent 对齐、VQ loss、模内重建、跨模态重建。

$$
\mathcal L_{\rm align}=\|f_v-\operatorname{sg}(f_a)\|^2+\rho\|\operatorname{sg}(f_v)-f_a\|^2.
$$

$$
\mathcal L_{\rm VQ}=\sum_{k,i}(\|\operatorname{sg}(r_{k,i})-e_{k,i}\|^2+\|r_{k,i}-\operatorname{sg}(e_{k,i})\|^2).
$$

sg 表示停止梯度。第一项 alignment 更新视觉编码器，第二项更新动作编码器；VQ 中第一项更新码本，第二项更新编码器。对于重建反传穿过 argmin，独立实现可采用 straight-through estimator，并监控其梯度是否误更新码本。

$$
\hat A_{m\to a}=D_a(Z_m),\qquad
\hat F_{m\to v}=D_v(Z_m,F_0,Z_{\rm env}),\quad m\in\{a,v\}.
$$

视频 decoder 预测未来 DINO 特征而非原始 RGB。四个路径分别为视频到视频、动作到动作、视频到动作、动作到视频。对无动作视频只能启用视频分支的合法路径；不可创建伪零动作。工程上按有效元素数归一化损失，并对全空 batch 返回零贡献而不是 NaN。

$$
\mathcal L_{\rm tok}=\mathcal L_{\rm align}+\mathcal L_{\rm VQ}+\mathcal L_{\rm in}+\mathcal L_{\rm cross}.
$$

式6的 DCT 项针对各尺度前缀解码后的轨迹。论文没有定义低频单独掩码；不能把加权 DCT 损失等同于强制某尺度只学习低频。

$$
\mathcal L_{\rm DCT}=\sum_{k=1}^K\lambda_k\|\operatorname{DCT}(\hat A^{(k)})-\operatorname{DCT}(A)\|_2.
$$

检验意图解耦应同时报告配对检索 Recall@1、不同本体的码字分布、码本 perplexity、前缀重建误差与跨场景识别率。论文图2的 t-SNE 只是一项定性证据，不能证明所有码字都具有稳定可解释语义。

## 6. 自适应前缀：不可信的细节不参与 CE

视频量化可因遮挡或视角变化产生错误。论文按最近码字距离与最近/次近距离的接近程度判断可靠性，从粗到细遇到首次失败就截断。动作标签则监督所有尺度。阈值和聚合细节未给出，以下为独立可复现实例：

$$
b_k=\bigwedge_i[d_{1,k,i}\leq \delta_k\ \land\ d_{2,k,i}-d_{1,k,i}\geq\gamma_k].
$$

$$
m_k=\prod_{j=1}^{k}b_j,\qquad
\mathcal L_{\rm AR}=-\sum_{k,i}m_k\log p_\theta(s_{k,i}\mid c,s_{<k}).
$$

若四层可靠性依次为 true,true,false,true，最终 mask 必须是 1,1,0,0，而非 1,1,0,1；后一种会使细尺度缺少合法条件前缀。若第一尺度失败，整个视频的 CE 跳过。用已知动作验证集校准各尺度距离分布与准确率，再评估纯视频 coverage，避免阈值过严只剩少数简单动作。可记录每尺度接受率、错误率、每来源有效 token 数，避免隐性采样偏差。

## 7. VLA 策略：先预测行为，再生成动作

论文使用从 π0.5 初始化的 PaliGemma-2.6B 视觉语言主干，另有两个300M Gemma 风格 Transformer，分别预测行为 token 和执行连续动作。每尺度内部并行输出，尺度之间因果递推：

$$
p_\theta(s\mid c)=\prod_{k=1}^K p_\theta(s_k\mid c,s_{<k}),\qquad s_k=[s_k^L;s_k^R].
$$

训练时未来视频只在 tokenizer 目标端可见；策略输入是决策时可用图像、指令、可选状态。严禁把未来帧或同尺度真值泄漏到策略 attention。独立实现建议测试扰动未来标签时更早尺度 logits 不变。

连续动作 A 的流匹配采用数据在0、噪声在1的约定：

$$
X_\tau=(1-\tau)A+\tau\epsilon,\quad \epsilon\sim\mathcal N(0,I).
$$

$$
\mathcal L_{\rm FM}=\mathbb E_{\tau,\epsilon}\|v_\psi(X_\tau,\tau\mid c,s)-(\epsilon-A)\|_2^2.
$$

$$
X_{\tau-\Delta}=X_\tau-\Delta v_\psi(X_\tau,\tau\mid c,s).
$$

$$
\mathcal L_{\rm policy}=\mathbb E_{x\sim D}\mathcal L_{\rm AR}(x)+
\lambda_{\rm FM}\mathbb E_{x\sim D_r}\mathcal L_{\rm FM}(x).
$$

D 包含所有来源，D_r 只包含机器人动作来源。FM 不是直接从视频伪标签训练执行器。真实混合 batch 需要分别按有效样本归一化两个期望；否则增加纯视频比例会意外降低 FM 权重。训练与部署的 token 来源也应区分：教师 token 与预测 token 存在暴露偏差，建议对比两者条件下的动作误差，论文未规定 scheduled sampling 实现。

## 8. 实验结果与证据边界

下表为论文表III的四项基础任务平均值，每项20次测试（不是本站实验）。

| 训练条件 | 成功率 | 解释 |
| --- | ---: | --- |
| Ego-MINT 15条机器人示教/任务 | 65% | 少样本基线 |
| Ego-MINT 15条机器人+15段无标签人视频 | 86.25% | +21.25个百分点 |
| Ego-MINT 30条机器人 | 91.25% | 等数量混合替代对照 |

15R+15H 得到69/80次成功，15R 得到52/80次。跨任务平均并非独立同分布样本；最好逐任务报告区间与随机种子，而非仅比较均值。作者引用其他论文的仿真基线并非全由同一训练预算重跑，不能据此单独归因于架构。表IV中少样本精细任务如麦克风传递、三块堆叠混合视频后仍仅10%、20%；工业精密装配还需高质量同本体监督及接触反馈。

## 9. 从可运行前作开始，再实现 Ego-MINT 的增量

第一步，用 MINT 官方 README 复现公开策略与 SDAT，固定 commit 与依赖清单：

    git clone https://github.com/RenMing-Huang/MINT.git
    cd MINT
    git rev-parse HEAD
    conda create -n mint python=3.12 cmake=3.11 -y
    conda activate mint
    pip install 'lerobot[pi,libero]==0.5.1'
    pip install -r requirements.txt
    pip install -e ./policy/lerobot_policy_mint
    hf download huangrm/MINT-tokenizer-libero-130 --local-dir ./tokenizer
    lerobot-eval --policy.path=huangrm/MINT-libero-130 --policy.vqvae_name_or_path=./tokenizer --env.type=libero --env.task=libero_object --eval.batch_size=1 --eval.n_episodes=5 --seed=1000 --policy.n_action_steps=4

另可按官方入口 python -m SDAT.train --config-name train 训练动作 tokenizer。以上是 MINT 前作 smoke test，不是 Ego-MINT 复现，依赖安装、GPU、资产与模型下载均未在本站执行。

第二步，运行本站独立的纯 Python 合成验证（无需 GPU）：

    python3 examples/ego_mint_behavior_contract_cpu.py

第三步，自建视频编码器、环境分支、共享量化器及四路 decoder。先在 LIBERO 的配对轨迹上预训练 tokenizer，冻结 DINO，比较共享码本、加跨模态重建、再加 latent 对齐。再引入剥除动作标签的同源视频作受控弱监督实验，最后才加入真实 EGO，分离数据域差异和标签缺失影响。

第四步，将冻结的 tokenizer 离线产生的 token 和 prefix mask 存入训练样本，新增 next-scale expert 与 FM expert，确保不把未来视频输入主干。先做单 batch overfit，再固定机器人数据量，逐级添加人类视频；记录验证 loss、各尺度 CE、动作 RMSE、每来源吞吐、成功率、接管率与延迟。四张48GB卡可从冻结主干+小规模 LoRA 与短序列入手；完整训练预算未知，须实测显存，不保证可复现11k小时规模。

## 10. 工业研究建议和验收

对 UMI/EGO/真机三类源，可设置固定真机 15 或 30 条/任务，以 UMI 提供可靠动作监督的行为 token，以纯 EGO 提供粗意图 token，再用真机执行监督约束 FM；UMI 直接用于 FM 是本地待验证改造，不是原论文做法。选抓放和精细对位两个代表任务，固定测试初始位置、指令、相机、执行频率及随机种子。

| 对照组 | 唯一主要变化 | 首要观察 |
| --- | --- | --- |
| A | π0.5 真机基线 | 成功率、动作误差 |
| B | 真机 + 动作 tokenizer | 层级表示贡献 |
| C | 加配对 UMI/EGO | 跨模态对齐 |
| D | 加纯 EGO，全部尺度 | 弱标签噪声 |
| E | 加纯 EGO，可靠前缀 | 抑制噪声收益 |

所有组保持真机数量、训练步数、评测预算与执行接口一致，额外记录有效 token 数；另作固定总数据量对照。精密对位应单列最终位置和角度误差及失败原因，不能用整体抓放均值掩盖。验收之前不得把虚拟夹爪姿态作为标定真值，亦不得把单步 token 准确率当成闭环成功率。

参考：[Ego-MINT v2](https://arxiv.org/pdf/2612.19892v2)、[MINT 前作](https://arxiv.org/abs/2602.08602)、[MINT 官方工程](https://github.com/RenMing-Huang/MINT)、[openpi](https://github.com/Physical-Intelligence/openpi)。本页仅实现独立教学合同，未取得 Ego-MINT 专用训练源码与权重，未进行 GPU 或实机验证。
