---
title: "ActionCap：从动作日志自动生成细粒度操作语言监督"
description: "动作分段、物理量事实、UMI 跨域、确定性描述与问答、LoRA 训练及可审计工业数据管线"
sidebar:
  order: 46
---

> 2026-12-10 核查： [论文 v1（2026-12-07）](https://arxiv.org/html/2612.10647v1)、[作者 MIT 代码](https://github.com/Catherine-R-He/ActionCap)、[标注流程](https://github.com/Catherine-R-He/ActionCap/tree/main/annotate)、[训练脚本](https://github.com/Catherine-R-He/ActionCap/blob/main/train/train.sh)、[数据说明](https://github.com/Catherine-R-He/ActionCap/blob/main/data/README.md)。代码 main 与论文数据版本并非完全一致。下文图、数学算例、CPU 契约及工业扩展是独立教学设计；未下载全量数据或运行 GPU 训练。

## 1. 为什么不能只用 VLM 给视频写描述

工业操作中，“拿起零件放入料框”只说明意图，不说明接近方向、移动幅度、旋转、夹爪闭合、操作顺序。普通视觉语言模型容易忽略这些因素；反过来，精确动作日志无法观测抓取对象、接触部位、真实成功状态。ActionCap 的核心是把几何事实与语义事实分开生产，最后用模板合成，避免语言模型改写测量值。训练的是视频到文本的 VLM，不是直接输出控制量的 VLA；后者能否从新增语言监督获得收益仍需独立实验。

![动作日志到视频语言监督](/Embodied-AI-Roadmap/diagrams/actioncap-system.svg)

## 2. 数据接口与参考系

一个 episode 包含同步视频、末端位姿、夹爪闭合度、任务文本、来源标识。设世界系 W 的 z 轴与重力反向，工具系 E 定义固定 TCP：

$$
T^W_E(t)=\begin{bmatrix}R^W_E(t)&p^W_E(t)\\0&1\end{bmatrix}.
$$

UMI 若记录 tracker 轨迹，应先应用固定外参：

$$
T^W_E(t)=T^W_{\rm tracker}(t)T^{\rm tracker}_E.
$$

若每条轨迹以首帧为原点，平移长度和相对转角仍可保留，但没有重力方向就不能直接标注“上移”。先对齐 z 轴再计算升高量。

$$
p^W(t)=R^W_Lp^L(t)+t^W_L.
$$

源码 [specs.py](https://github.com/Catherine-R-He/ActionCap/blob/main/actioncap/data/specs.py) 将不同转换数据显式映射：MolmoAct2-DROID 为 15 Hz、cartesian_position 与 gripper_position、双外视和腕视；FastUMI 为 20 Hz、state 前六维位姿与第七维开口宽度、单路随动相机。字段存在不表示已填充，DROID 某版本外参全零；其归一化速度命令不可当作 m/s。须从实际测量位姿求速度，不使用策略输出冒充已执行动作。

建议工业契约：

| 字段 | 形状/单位 | 用途 |
|---|---|---|
| timestamp_ns | T, int64 | 单调时钟、跨流同步 |
| pose | T×4×4, m | 同一重力对齐坐标 |
| width_m | T | 夹爪开口，独立有效掩码 |
| rgb_ref | camera, timestamp | 源视频引用 |
| quality | T×K | 定位失效、丢帧、漂移 |
| source_id | string | 设备/工位/操作者/原始片段 |
| fact | start, stop, kind, values | 结构化事实与证据 |

## 3. 动作分段：先找事件，再合并运动

论文采用每 episode 自适应闭合阈值：

$$
\tau=g_{\min}+0.45(g_{\max}-g_{\min}).
$$

对于宽度越大越开的 UMI，先变成闭合度：

$$
g_t=(w_{\max}-w_t)/(w_{\max}-w_{\min}).
$$

常宽序列应标记无有效开合，不做除零。若宽度变化小于硬件噪声，工业扩展还需判为不可用，不要把噪声归一化成完整开闭。夹爪从阈值下方向上穿越为闭合，反向为打开；闭合不等于成功抓住物体。

运动切分结合速度局部极小值（论文取 episode 速度的 25% 分位数以下）：

$$
v_t=\|p_t-p_{t-1}\|/(t_t-t_{t-1}),\qquad q=Q_{0.25}(v).
$$

工业实现建议设置最短片段、双阈值滞回和去抖，保留每个事件的原始时间索引。作者 [compose.py](https://github.com/Catherine-R-He/ActionCap/blob/main/actioncap/data/compose.py) 在整条轨迹检测事件，再向半开片段分配；无事件短移动可并入前一段，同方向无事件段可合并。最终从合并后的首末帧重新算几何，避免半开区间遗漏跨边界的一步。源码中短动作阈值 5 cm，方向阈值 3 cm；对精密插装明显偏粗，必须重新标定，不可机械照搬。

![半开区间、事件与几何边界](/Embodied-AI-Roadmap/diagrams/actioncap-detail.svg)

## 4. 从几何到可验证的原子事实

令半开片段为 [s,e)，终点取 e-1。位移、竖直分量及水平幅度：

$$
\Delta p=p_{e-1}-p_s,\quad d=\|\Delta p\|,\quad h=\sqrt{\Delta x^2+\Delta y^2},\quad r=\Delta z.
$$

净位移并不是路径长度，往返动作应保留分段或额外计算：

$$
L=\sum_{t=s+1}^{e-1}\|p_t-p_{t-1}\|\ge d.
$$

旋转宜用 SO(3) 相对角，不把欧拉角逐轴相减：

$$
R_\Delta=R_s^\top R_{e-1},\quad \omega=\arccos\left(\operatorname{clip}\left((\operatorname{tr}R_\Delta-1)/2,-1,1\right)\right).
$$

论文使用 10/20/35 cm 距离分箱、25/60 度旋转阈值。源码 distance_word 使用严格小于边界，因此恰好 20 cm 落入第三档。其高度代理为：

$$
z_{\rm rel}(t)=z_t-\min_j z_j.
$$

携带过程中低于约 4 cm 可标为拖动候选；这不是桌面真实高度，更不能证明发生接触。工业场景应改为已标定平面的有符号距离：

$$
d_{\rm plane}(p)=n^\top p+b,\quad \|n\|=1.
$$

### 数值例子

工具从 (0,0,0.1) m 移至 (0.12,0.16,0.1) m，再闭合夹爪。水平位移和净位移均为 0.20 m，若前后绕 z 相对旋转 30 度，落入第三个距离档与普通旋转档。可输出“水平接近并转动，然后闭合”。只有视觉证据足够时才附加“夹住蓝色衬套”。若未观察到零件随工具移动，禁止把闭合强行转换为抓取成功。

## 5. 受约束的语义标注和模板合成

论文把物体、部件、握法、目的地、工序编号交给多模态标注器。闭合/释放事件优先用腕视起始帧，其他事件用外视起始帧。给模型任务文本和事实时删除参考系相关方向，禁止它填写测量值。

$$
\ell_k=(o_k,\pi_k,\gamma_k,\beta_k,m_k),\quad c=\operatorname{compose}(F,\ell).
$$

输出 schema 建议分 measurement 与 observation 两个命名空间；measurement 只可由确定性几何模块写入。视觉证据不足时返回 unknown，任务指令是意图而非观测。源码 MotionPoint 还记录 target_source，区分 instruction 和 teacher。工业扩展应保留视频帧引用、模型版本、时间同步误差及质量标记，允许逐条重新生成而不丢失测量。

数字描述存档、分箱描述训练，二者共享同一事实表。对于毫米级定位、压装行程，不宜使用普通机器人手臂的 10 cm 粒度，应按工艺公差和设备可测精度定制分箱；视频本身无法分辨的量不应硬监督。

## 6. 日志问答与数据治理

将事实转换为方向、距离、转角、末端高度、下一动作、闭合次数等问题。答案通过函数计算，不由 VLM 自评。

$$
a=\phi_\sigma(F,k),\quad a\in\Omega_\sigma.
$$

论文通过下采样限制每类题的最大答案占比 0.40。若只有两个类别且都必须保留，该阈值数学上不可行；应记录不可行类型或扩大有效类别，而不是重复采样伪装平衡。为避免泄漏，同一个源片段的数字描述、分箱描述、QA、相邻帧及多路相机都应在同一 split。

源码 [extract_facts.py](https://github.com/Catherine-R-He/ActionCap/blob/main/annotate/extract_facts.py) 从 parquet 读状态、按 episode 切分，过短片段剔除，不可用记录默认保留便于审计；它使用 searchsorted，要求 episode 索引按顺序排列。FastUMI 脚本还要求 parquet 与各相机 MP4 同时存在，并对各任务局部 ID 加 10000 间隔偏移；工厂建议使用 dataset/scene/session/episode 组合键，避免固定步长碰撞。独立脚本中的分割负例模拟跨增强泄漏。

## 7. VLM 模型架构、训练和权重融合

训练将视频帧经视觉编码器与 merger 转为视觉 token，再送入语言模型自回归生成描述或 QA 答案。没有动作日志作为推理输入。

$$
\mathcal L_{\rm text}=-\mathbb E\sum_j m_j\log p_\theta(y_j\mid V,x,y_{<j}).
$$

其中 m_j 为独立工程实现建议的回答 token 掩码。LoRA 令冻结投影矩阵 W 增加低秩更新：

$$
W'=W+(\alpha_{\rm LoRA}/r)BA.
$$

论文训练 rank=32、scale=64、dropout=0.05，Qwen3-VL 冻结视觉编码器与 merger，语言线性层适配；Qwen3.5 因线性注意力投影名称不同，源码要求 language_linears。论文 8 张 A100、有效 batch 24、两轮、cosine、3% warmup。

注意源码 [train.sh](https://github.com/Catherine-R-He/ActionCap/blob/main/train/train.sh) 还开启 aux-weight 0.5（运动学回归）与 view-weight 0；README 记录 kinematics_head.pt，而论文主公式只列文本损失。实际对照应分别跑纯文本目标、开启辅助头，而非声称源码严格等于论文式 (4)。源码脚本默认 lr=1e-4；论文 8B/9B 为 2e-4，需显式覆盖并核对最终 resolved config。

为防止单域过拟合，论文采用权重插值（注意此 alpha 与 LoRA scaling 不是同一参数）：

$$
\theta_\alpha=\theta_0+\alpha(\theta_{\rm ft}-\theta_0),\quad\alpha=0.75.
$$

缩放 LoRA 的有效矩阵更新，而不是同时把 A、B 都乘 0.75（那样有效更新会乘 0.5625）。模型合并必须用同一基座 revision。

## 8. 评测结果与证据边界

论文使用 DROID 训练 72,348 条、519,263 个事实；FastUMI 只作为跨域测试（1,000 条，12 种任务）。以下为论文表 1 的 caption-track judge 答题准确率（%），不是控制成功率：

| 基座 | DROID 原始→训练 | UMI 原始→训练 |
|---|---:|---:|
| Qwen3-VL-4B | 32.5→47.3 | 26.3→33.1 |
| Qwen3.5-4B | 26.5→47.8 | 22.4→32.3 |
| Qwen3-VL-8B | 31.6→48.2 | 21.3→33.9 |
| Qwen3.5-9B | 29.8→48.7 | 23.1→33.6 |

四模型平均分别提升 17.9、约 10.0 个百分点；UMI 绝对分数仍约 32–34%，不能直接把自动文本当成真实动作标签。Caption track 用独立 judge 从文本回答；video track 让模型直接读视频答题，不能混用。论文承认精确时刻、高度、视觉标注与 judge 有误差。代码 README 的 benchmark 总行数与论文计入评测的题数不同，因为另含定位题；应按 track、verifier、interval 类型过滤后比较，记录实际分母。数据文件含 1,057 条 held-out caption，必须按最后 1,076 条 ID 留出，而非直接全文件训练。

## 9. 分级复现步骤（官方入口 + 独立实验）

作者数据文档给出 DROID revision e44d313（约 241 GB）、FastUMI revision 4cf7cca（约 12 GB）。先准备隔离环境、核对许可和可用空间。所有命令为复现计划，尚未执行作者训练。

~~~bash
git clone https://github.com/Catherine-R-He/ActionCap
cd ActionCap
git rev-parse HEAD
conda create -n actioncap python=3.10
conda activate actioncap
pip install -e .
python data/download.py --help
python annotate/extract_facts.py --help
python train/train.py --help
~~~

下载后先从小样本验证字段、单位、事件及视频同步，再跑正式提取。作者标注入口支持本地模型或兼容服务；工业原始数据应留在批准环境，不上传外部服务。

~~~bash
python annotate/extract_facts.py --limit 200 --out data/derived/captions/sample.jsonl
python annotate/extract_facts_umi.py --out data/derived/captions/fastumi_all.jsonl --target 1000
python train/train.py --help
~~~

作者完整训练入口：OUTPUT=data/runs/actioncap-4b train/train.sh。4 卡实验建议先从 Qwen3-VL-4B、每卡 1 样本、累积 6 次起步，使有效 batch 4×1×6=24；先打印配置、执行小批次显存测试再训练，不能假设与 8 A100 吞吐一致。官方 eval/eval.sh 使用 ALPHA=0.75，可比较 0/0.5/0.75/1。另准备冻结工位/设备跨域集，报告 macro-F1、事件边界误差、语义精确率与覆盖率。

本仓库独立 CPU 验证（无依赖）：

~~~bash
python3 examples/actioncap_motion_facts_cpu.py
~~~

## 10. 工业落地：从自动标注到可复用训练资产

第一阶段：对已有 UMI/遥操轨迹生成可审计的原子动作表，手工复核 100 条跨工位数据；按闭合/释放、移动、转动分别统计漏检和误检。第二阶段：以这些事实训练视频标注 VLM，用无日志 EGO 视频生成带置信度的弱标签，同时保留 unknown，不虚构精确 6D 轨迹。第三阶段：在同一 π₀.₅ 初始化、相同训练步数和数据切分下比较任务级语言、事实级语言、事实级语言+QA 三组；评测最终成功率与人工接管率，验证数据价值而不是仅看 caption 分数。

建议区分四层质量：L0 时间/坐标有效；L1 动作事实可靠；L2 物体和工序语义可靠；L3 真实任务完成。L3 必须有独立工艺状态、视觉/力觉或人工复核证据。ActionCap 不提供力、接触、精确物体位姿或 VLA 后训练收益的证明。对于双手 EGO，还需左右手独立事实、交互关系、遮挡掩码；对于工装窄空间和毫米级插装，需重新制定阈值与标注规范。
