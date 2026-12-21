---
title: "Awaken-HI：人类原始运动与重定向动作的共享专家"
description: "全身 EGO 监督、固定航向坐标、三分支 Flow Matching、57/37/40/38 维动作 ABI 与后训练"
sidebar:
  order: 61
---

> 2026-12-21 调研。[论文 v2](https://arxiv.org/abs/2611.26420v2) 于 12 月 14 日修订（初版 11 月 19 日）。[项目页](https://engineai-robotics.github.io/Awaken-HI/)、[当前官方工程](https://github.com/engineai-robotics/Awaken-HI)、[公开权重入口](https://huggingface.co/EngineAI-Embodied/Awaken-HI) 已核查。官方 README 当前提供后训练、同步/RTC 推理和仿真接口；不是完整预训练代码。下文原创示意图、推导、CPU 测试和工位实验为独立教学，不代表作者实现或已完成 GPU 复现。

## 1. 为什么不能只把人类动作转换成目标本体动作

Ego-MINT 将意图压缩为共享离散行为 token；Awaken-HI 则保留连续人类运动监督。假设人把手伸到高处货架，而目标设备臂长不同，重定向必须调整肩、肘和身体位置。若只训练转换后的轨迹，模型可能把 IK 的误差误认为正确运动规律。

把人类运动记作 \(Y\)，重定向算子记作 \(F\)，目标动作标签可抽象为：

$$
A_{\rm pseudo}=F(Y)+e_{\rm track}+e_{\rm align}.
$$

误差项只是教学上的分解，并不意味着它们彼此独立。希望学习的共享特征既对原始动作规律敏感，也能生成可执行动作。做法不是将所有标签填到同一个向量，而是以不同读写头访问同一个动作 Transformer。

![三路动作监督与部署裁剪](/Embodied-AI-Roadmap/diagrams/awaken-hi-system.svg)

## 2. 采集和数据生产：把不同质量的证据分开

从头戴双目及身体追踪器取得图像和骨架序列，生成分段语义、手部 3D 标注、深度与目标动作标签。论文 §3 的手部对齐误差仍达厘米量级，不应与工业定位系统的绝对精度混为一谈。

建议每个 episode 保存 source_clip_id、operator_id、site_id、calibration_id、timestamp、T_WC、T_Wpelvis、joint、hand_keypoints、depth、retargeted_action、valid_mask、annotation_version。原始轨迹和转换轨迹均须可追溯。特别注意：

| 失效源 | 诊断 | 处置 |
| --- | --- | --- |
| 头部与手部时间错位 | 快速运动段速度互相关 | 校正时钟偏差，记录残差 |
| 手指遮挡 | 可见度、骨长连续性 | 手部 mask，不补零作为真值 |
| 重定向不可行 | 关节限位、末端残差、根部跳变 | 删除或降权对应目标 |
| 深度尺度不准 | 已知距离平面/标定板 | 复核内外参及尺度 |
| 重复窗口 | source_clip_id 交集 | 按原始录像/人/工位分组切分 |

双目深度的教学推导：经过校正后，基线 \(b\)、焦距 \(f_x\)、视差 \(\delta\) 给出

$$
Z=\frac{f_x b}{\delta},\qquad
\sigma_Z\approx \frac{Z^2}{f_x b}\sigma_\delta.
$$

例：基线 0.06 m、焦距 400 px、距离 0.6 m、视差误差 0.3 px，深度一阶误差约 4.5 mm；距离翻倍误差增至约 18 mm。此例为合成计算，不是 Awaken-Human 的传感器规格。

## 3. 四种维度不能混用：公开后训练接口

根据作者当前 README，原始 LeRobot v2 state/action 为 57D，训练时生成 37D state 和 40D action；服务端输入/输出使用 38D。统一索引为零起始左闭右开。

| 表征 | 槽位 | 说明 |
| --- | --- | --- |
| Raw 57 | 0:29 / 48:50 / 50:53 / 53:57 | 关节 / 双夹爪 / 世界根平移 / wxyz 四元数 |
| State 37 | 0:6 / 6:35 / 35:37 | 局部根旋转6D / 关节 / 双夹爪 |
| Action 40 | 0:3 / 3:9 / 9:38 / 38:40 | 局部根平移 / 局部根旋转6D / 关节 / 双夹爪 |
| RPC 38 | 0:3 / 3:7 / 7:36 / 36:38 | 世界根平移 / wxyz 四元数 / 关节 / 双夹爪 |

Raw 57 的 29:48 在默认配置未使用。公开默认动作块 H=50，采样率 30 Hz，因此预测区间约 1.67 s，而不是每次必须执行完整 1.67 s。训练 tensor 为 [B,50,40]；服务端返回 [50,38]。关节为绝对目标，不是关节增量。

$$
D_s=6+29+2=37,\qquad D_a=3+6+29+2=40.
$$

$$
D_{\rm rpc}=3+4+29+2=38.
$$

归一化统计必须绑定坐标合同：原始世界坐标范围不能拿来归一化局部位移。一个常见的分位归一化教学写法如下；实际裁剪和零范围策略须以对应 checkpoint 配置及实现为准。

$$
x_n=2\frac{x-q_{01}}{q_{99}-q_{01}}-1,\qquad
x=q_{01}+\frac{x_n+1}{2}(q_{99}-q_{01}).
$$

旋转6D不使用上述分位映射。统计量只由训练分组计算，固定 50 步时窗及当前 state 参考，不能使用未来帧泄漏位姿。

## 4. 固定航向局部坐标：区别逐帧增量

设世界根位置为 \(p_t\)，根旋转的前向轴水平投影为 \(f_t\)。以重力反方向作为 up。构造右手航向基：

$$
z=(0,0,1)^T,\qquad
x=\frac{f_t-(z^Tf_t)z}{\|f_t-(z^Tf_t)z\|},\qquad y=z\times x.
$$

$$
B_t=[x\;y\;z].
$$

当水平投影太小，应拒绝该样本或明确使用上一有效航向，不能任意选轴。作者式(2)的要点是整个动作块共享当前时刻的参考，不是每一步重算：

$$
d_k=B_t^T(p^a_{t+k}-p_t),\qquad
R_k=B_t^TR^a_{t+k}.
$$

$$
p^a_{t+k}=p_t+B_td_k,\qquad
R^a_{t+k}=B_tR_k.
$$

例：当前世界位置 (2,3,0) m，航向 90°，世界目标 (2,3.2,0) m；局部目标为向前 0.2 m，不是向左 0.2 m。

若每步向前 0.1 m，则第 1、2、3 步的固定参考目标分别为 0.1、0.2、0.3 m。错误地累加这三个目标将走出 0.6 m。

![坐标编码、6D 旋转、RPC 还原](/Embodied-AI-Roadmap/diagrams/awaken-hi-detail.svg)

旋转连续6D表示由旋转矩阵前两列构造；解码时使用 Gram-Schmidt：

$$
u=\frac{a}{\|a\|},\quad
v=\frac{b-(u^Tb)u}{\|b-(u^Tb)u\|},\quad
R=[u\;v\;u\times v].
$$

测试 \(R^TR=I,\det R=1\)，并拒绝共线、零向量和非有限值。不要把前两行误作前两列，也不要在 wxyz 与 xyzw 间无声明地转换。

## 5. 共享专家不是共享最终输出矩阵

VLM 生成图文上下文 C，状态编码器生成 state token。对每一种目标空间 b，独立输入投影 E_b 和输出投影 D_b：

$$
h_b=G_{\theta}(E_b(X_{\tau}^{b}),\tau,s,C),\qquad
v_b=D_b(h_b).
$$

论文 §4 给出三种目标：目标本体40维、原始人类运动161维、双腕相机坐标18维。人类161维可以按论文描述核算：

$$
161=(3+6)+24\times3+5\times6+2(8\times3+1).
$$

双腕18维：

$$
18=2(3+6).
$$

它们的参考系不同：人体躯干使用骨盆航向系，手关键点使用腕局部系，双腕位姿在当前相机系。三种标签不能直接逐元素相加。共享 DiT 的参数接受三种梯度，而每个输入/输出头只处理自己的标签。

教学张量：图文 [B,L,C]，state [B,37]，噪声目标分别 [B,H,40]、[B,H,161]、[B,H,18]，输出速度与各自输入同形。不同分支投影至同一宽度后调用同一个 G；不应误解为将三路时间 token 混接成一个 219 维连续动作输出。

## 6. Flow Matching 方向与有效监督

作者式(3)采用噪声在 \(\tau=0\)、数据在 \(\tau=1\) 的时间方向：

$$
X_\tau^b=(1-\tau)\epsilon+\tau X^b,\qquad u^b=X^b-\epsilon.
$$

$$
L_b=\frac{\sum_{i}m_i^b\|v_i^b-u_i^b\|^2}{\max(1,\sum_i m_i^b)}.
$$

这里 i 表示标量元素。人体分支采用按组归一而不是把所有维度扔进一个平均值；一个通用教学实现：

$$
L_{\rm human}=\frac{\sum_{g:n_g>0}w_g L_g}{\sum_{g:n_g>0}w_g},\qquad
n_g=\sum_{i\in g}m_i.
$$

空组不参与平均，全部为空时跳过该分支；实际浮点实现用 where 清理无效值，不能用 NaN 乘零。论文按14组处理人体监督。这样手指维度数量多不意味着手指损失天然占据更大比例。

正向 Euler 的示意：

$$
X_{j+1}=X_j+\Delta\tau\,v_\theta(X_j,\tau_j,c),\quad X_0=\epsilon.
$$

某些 π₀/openpi 实现采用相反的时间定义，迁移时必须同时翻转时间和速度。用常速度 oracle 测试，不能只看训练 loss。

## 7. 多任务联合训练与部署裁剪

论文同时使用当前/未来深度和子任务语言监督。未来深度预测可看成相对当前预测的残差：

$$
\widehat D_{t+k}=\operatorname{sg}(\widehat D_t)+\Delta D_k.
$$

stop-gradient 防止未来深度损失直接经当前预测残差路径更新当前深度头，但共享 VLM 仍可能通过残差预测获得梯度。未来真实图像或真实深度只用于监督，不能放入推理条件。

$$
L=L_a+\lambda_hL_h+\lambda_wL_w+\lambda_cL_c+
\lambda_fL_f+\lambda_sL_s.
$$

共享专家梯度：

$$
g_{\rm shared}=g_a+\lambda_hg_h+\lambda_wg_w.
$$

若 \(g_a^Tg_h<0\)，说明两目标在当前参数局部的一阶方向冲突。工程可记录余弦和范数后再做权重消融；不要未验证就假定 PCGrad 或 stop-gradient 是论文原方法。

后训练移除额外目标头的监督，以目标本体真实动作更新 VLM、共享专家和目标动作头。部署只保留所需路径，不需要在线运行人体 MANO、重定向或未来深度标签生成。

## 8. 公开工程复现路径：先检查 ABI 再训练

官方工程 README 已提供真实 checkpoint 与后训练入口；论文完整预训练流程未随当前代码全部提供。以下命令基于公开 README，本站未执行 GPU 安装/训练。

~~~bash
git clone https://github.com/engineai-robotics/Awaken-HI.git
cd Awaken-HI
git rev-parse HEAD
uv sync --group dev
uv run pytest
~~~

记录 commit、Python、CUDA 驱动、模型权重版本和对应 normalization。若 GPU 环境不支持默认 FlashAttention，按 README 选择 SDPA。不要把某个训练 run 的 stats 与其他 checkpoint 混配。公开权重 bundle 包含 config.yaml、dataset_statistics.json 和 checkpoint；训练数据另需 meta/stats_local_root.json。

~~~bash
export BASE_VLM=/path/to/Qwen3-VL-2B-Instruct
export DATASET_PATH=/path/to/lerobot_v2
export CHECKPOINT_PATH=/path/to/checkpoints/steps_N_pytorch_model.pt
export RUN_ID=awaken_abi_smoke
GPUS_PER_NODE=1 PER_DEVICE_BATCH_SIZE=1 MAX_TRAIN_STEPS=10 \
  bash scripts/train.sh --framework.qwenvl.attn_implementation sdpa
~~~

这是本站建议的低负载 smoke 配置，不保证所有 GPU 可装载；先观察显存，再决定 ZeRO、梯度累积与冻结策略。官方默认后训练并非这个配置：50步动作块、每样本4次 FM 重复、bf16/ZeRO-2。LeRobot v3 数据不能直接视为 v2：应先转换并校验 modality、episode 和统计量。

~~~bash
python -m posttrain.server.smoke \
  --ckpt_path "$CHECKPOINT_PATH" \
  --base_vlm "$BASE_VLM"
~~~

接口成功只表明序列和协议可用。进一步检查世界根位置、四元数顺序、关节限制及两个相邻 chunk 的连接。RTC 前缀使用尚未执行的旧动作；在时间延迟超出可用前缀时需要拒绝或重新规划。先在仿真/离线回放验证，不能据此直接上实物。

仓库的独立 CPU 合成合同：

~~~bash
python3 examples/awaken_hi_motion_contract_cpu.py
~~~

测试包括固定参考帧往返、世界航向变换不变性、6D 共线拒绝、动作 ABI、Flow Matching 方向以及分组 mask。它们不验证训练收益或官方权重。

## 9. 实验怎么读：数据量、模型结构与控制误差是三件事

论文 §5 及项目页报告：在固定验证集上扩大人类数据规模能够降低归一化动作预测误差；固定目标本体数据后的任务成功率也有收益。公开报告的八任务平均成功率为 93.75%，π₀.₅ 对照 57.5%。这是作者在同一设备上的结果，非本站复测，且每任务仅10次试验。

学习曲线可抽象为：

$$
L(D)=aD^{-\alpha},\qquad
\frac{L(10D)}{L(D)}=10^{-\alpha}.
$$

不能将归一化 MSE 的降低直接换算为毫米级精度，也不能把拟合外推到任意数据量。公平对照应区分固定优化步数、固定样本曝光次数与固定 wall-clock 三种预算；同一批次含多个高度相似窗口会夸大有效样本数。

## 10. 工业 UMI/EGO 应用：先验证共享监督而非盲目扩大本体

若目标只是局部工位，不需要照搬29关节全身布局。建议保留 RGB、头/腕位姿、夹爪、语义时间轴，以及真实执行动作；用目标本体动作头与人类腕轨迹头共享专家。可另设未来视觉预测，但先隔离其收益。

| 对照组 | 人类原始监督 | 伪动作监督 | 真机/仿真后训练 |
| --- | --- | --- | --- |
| A | 无 | 无 | 固定同一批数据 |
| B | 无 | 有 | 同 A |
| C | 有 | 有 | 同 A |
| D | 同 C + 深度 | 有 | 同 A |

固定 backbone 初始化、采样量、优化预算、任务划分和动作频率。先用合成仿真检查坐标与遮挡，再跑两类操作任务，每个模型多个随机种子；记录自主成功率、末端平移/旋转误差、接管率、失败原因与推理延迟。按原始录像分组，避免同一操作的不同裁剪泄漏到验证集。

限制：人体运动并非力或接触真值，低精度重定向不能代替精密标定；多目标梯度可能冲突，公开后训练无法等价复现全量预训练；仿真接口公开不等于完整官方闭环评测平台已经开源。优先把现有高精度 UMI 作为连续监督锚点，让人类数据承担可验证的额外运动先验。

**资料索引**：论文 v2 §3–5 / 公式(1)–(4)、[作者技术页](https://engineai-robotics.github.io/Awaken-HI/)、[官方 README 与训练入口](https://github.com/engineai-robotics/Awaken-HI)、[模型权重](https://huggingface.co/EngineAI-Embodied/Awaken-HI)。代码、权重和数据分别核对许可证。
