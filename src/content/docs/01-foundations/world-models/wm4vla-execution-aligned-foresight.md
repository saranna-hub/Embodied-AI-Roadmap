---
title: "WM4VLA：执行时刻对齐的世界模型视觉预见"
description: "从异步动作块、因果时序、跨时域预测到单步蒸馏与 π₀.₅ 适配"
sidebar:
  order: 52
---

> 核查：2026-12-14。[论文 v1](https://arxiv.org/html/2612.17132v1)（2026-12-10 提交）、[作者项目](https://wm4vla.github.io/)、[公开代码](https://github.com/ky-ji/WM4VLA)、[Meta-World 实现指南](https://github.com/ky-ji/WM4VLA/blob/main/metaworld/README.md)。以下数学算例、接口图与 CPU 合成检查是独立教学设计；未下载权重、未执行作者 GPU 环境，不将论文报告当作本站复测。

## 1. 从动作连续到感知及时

回顾 RTC：执行旧动作的同时算下一块，可以消除停顿，却不能保证下一块依据的图像仍然新鲜。假设流水线上工件以 0.2 m/s 移动，视觉与执行相差 150 ms，工件已经偏移 30 mm。对于精密操作，即使低层执行完全准确，也会抓错位置。

$$
e_{\mathrm{stale}}=v_{\mathrm{obj}}\Delta t_{\mathrm{age}}.
$$

WM4VLA 不把世界模型当作直接输出动作的 WAM，而是把它作为独立 RGB 预测模块：先预测下一块开始执行时看到的图像，再由 VLA 规划。它与 RTC、SpecWAM 优化的维度不同：RTC 解决动作衔接，SpecWAM 缩短去噪，WM4VLA 解决视觉时效。

![独立绘制的执行时刻对齐架构](/Embodied-AI-Roadmap/diagrams/wm4vla-system.svg)

## 2. 严格区分四个时间量

令源帧时刻为 k，目标执行边界为 t=k+h，控制周期为 Δ，世界模型与策略的实际延迟分别为 w、p。

$$
T_{\rm comp}=w+p,\qquad h_{\min}=\left\lceil\frac{w+p}{\Delta}\right\rceil.
$$

$$
T_{\rm stall}=\max(0,w+p-h\Delta).
$$

如果各阶段仅能在控制 tick 启动，则分别取整：

$$
d_w=\lceil w/\Delta\rceil,\quad d_p=\lceil p/\Delta\rceil,\quad h=d_w+d_p.
$$

一般而言，两次取整之和不小于总时长取整；不能把两种调度器的公式混用。在 Meta-World 的注入延迟设置，论文给出 p=63.7 ms，w=31.3 ms，并令 Δ=p/d。得到比例和预测长度：

$$
\rho=w/p=0.491,\qquad h(d)=\lceil (1+\rho)d\rceil.
$$

| 策略延迟 d | 控制周期 ms | 预测跨度 h |
| --- | ---: | ---: |
| 1 | 63.7 | 2 |
| 2 | 31.85 | 3 |
| 3 | 21.23 | 5 |
| 4 | 15.925 | 6 |

真实 20 Hz 控制的周期为 50 ms，若仅使用上述 95 ms 模型链延迟，连续调度理论上需 2 tick。但真实机器人端到端均值为 144.71 ms，P95 为 157.74 ms；以 P95 预算则需 4 tick。论文真机使用在线估计（初始 h=3），不是把 31.3 ms 当成完整控制延迟。

$$
h_{\rm budget}=\left\lceil (T_{\rm p95}+T_{\rm margin})/\Delta\right\rceil.
$$

最后一个式子是工程建议，并非作者调度器。如果 h 超出训练范围，或者旧动作队列没有足够的已承诺前缀，应降级到真实图像策略或安全暂停；不要默默补上未来未知动作。

## 3. 数据张量与因果索引

给定任务文本 x，源图像 o_k，已承诺的动作序列 a_k 到 a_(t-1)，以及仅由当前信息推算的执行时刻状态，预测和控制分别表示为：

$$
\hat{o}_t=W_\phi(o_k,M_{t,h},\bar h,x),
$$

$$
U_t=\pi_\theta(\hat{o}_t,\tilde{s}_t,x).
$$

令最大跨度 D、动作维度 m，固定输入形状为 D×(m+1)。最后一维是有效标志：

$$
M_{t,h}[j]=
\begin{cases}
[a_{k+j};1], & 0\le j<h,\\
[0_m;0], & h\le j<D.
\end{cases}
$$

$$
\bar h=(h-1)/(D-1).
$$

教学接口如下（B 为 batch，V 为相机路数，H 为动作块长度）：

| 字段 | 形状 | 生成时刻与用途 |
| --- | --- | --- |
| source_rgb | [B,V,3,256,256] | k 时刻真实观测 |
| committed_action_masked | [B,D,m+1] | 已承诺动作与有效位 |
| horizon | [B,1] | 归一化跨度 |
| target_rgb | [B,V,3,256,256] | 仅训练或离线评测使用 |
| predicted_rgb | [B,V,3,256,256] | t 时刻的预测 |
| propagated_state | [B,S] | 不得使用 t 时刻真值 |
| next_action_chunk | [B,H,m] | 以 t 为起点 |

论文真机动作维度为 10（3 平移、6D 旋转、1 夹爪），控制输出转回位置、四元数及夹爪。六维旋转应使用一致的矩阵列/行约定，不能与其他数据集的 7D 欧拉角/轴角 ABI 混用。

**容易出错：** 真实零动作与 padding 的数值都可能为 0，但标志不同；目标帧不能进入推理编码；训练的动作是专家已经执行过的序列，在线只能使用已经承诺的计划序列。若人工接管使动作计划发生变化，旧预测必须失效。

![独立绘制的时域条件、训练与在线边界](/Embodied-AI-Roadmap/diagrams/wm4vla-detail.svg)

## 4. 为什么不生成每一帧：Skip dynamics 与 DiT

论文利用 Cosmos-Predict2.5-2B 的视频骨干，将一对源/目标图像组织成五帧的伪视频：

$$
X_{k,h}=[o_k,o_{k+h},o_{k+h},o_{k+h},o_{k+h}].
$$

这不是一段真实连续视频；重复目标是适配既有时域压缩布局。在线推理只提供源图像，未使用的 latent 位置补零。训练时目标只作为去噪监督。

动作编码器加入位置嵌入，将动作 token 与任务文本 token 拼接：

$$
C=[E_x(x);E_A(M_{t,h})].
$$

每个 DiT block 通过交叉注意力读取条件：

$$
Y=\operatorname{softmax}(QK_C^\top/\sqrt{d_a})V_C.
$$

归一化 horizon 经嵌入调制 flow time 和 AdaLN 分支。用下式理解其作用（教学简化，不是逐行源码）：

$$
\operatorname{AdaLN}(z;c)=(1+\gamma(c))\operatorname{LN}(z)+\beta(c).
$$

动作告诉模型接下来怎样运动；h 告诉模型需要预测多久以后。只给 h 不给动作无法可靠预测手/工件接触变化；只给动作而没有明确有效长度也可能产生错误时刻。论文项目报告去掉动作条件后平均 PSNR 由 37.23 降为 29.64 dB。

## 5. Rectified Flow 与快速学生

记目标 latent 为 z0，标准高斯噪声为 ε，流时间 σ 从 0（数据）到 1（噪声）。训练构造：

$$
z_\sigma=(1-\sigma)z_0+\sigma\epsilon.
$$

$$
v^*=\epsilon-z_0.
$$

$$
\mathcal L_{\rm RF}=\mathbb E\left[\|v_\phi(z_\sigma,\sigma;z_c,C,\bar h)-v^*\|_2^2\right].
$$

推理从噪声反向积分，步长为负：

$$
z_{\sigma+\Delta\sigma}=z_\sigma+\Delta\sigma\,v_\phi(z_\sigma,\sigma;\cdot),\qquad\Delta\sigma<0.
$$

理想常速度路径下一步可直接回到 z0，但真实神经场不满足该理想条件。因此不能仅把 teacher 的推理步数改成 1 就宣称复现。论文训练 DMD2 少步学生，以分布匹配降低少步生成的质量损失。这里不把 DMD2 混同为简单的 teacher/student 像素 MSE。

LightVAE 阶段保留原 latent ABI；论文附录 E.1 同时约束后验均值、对数方差、重建图像、教师重建及 KL。实现时检查 latent 通道、缩放常数、时间压缩和色彩范围是否保持一致。不能仅因编码器输出形状相同就认为空间分布等价。

## 6. 六级优化不是只做模型剪枝

以下为作者公开项目单 RTX 4090 的累计延迟，非本站测量。

| 累计方案 | ms |
| --- | ---: |
| 原始模型 | 4178.7 |
| 无 CFG | 2259.7 |
| DMD2 少步蒸馏 | 127.4 |
| LightVAE | 96.2 |
| 固定形状编译 | 42.9 |
| 只编码源帧 | 34.9 |
| 只解码所需帧 | 31.3 |

$$
S_{\rm WM}=4178.7/31.3\approx133.5.
$$

不要把它等价为全系统 133.5 倍加速。全系统还有相机、通信、VLA 与执行队列；加入 WM 本身会增加串行路径，因此必须通过更好感知抵消额外开销。

CUDA graph 需固定形状并预热；动态相机数量、分辨率或不同 batch 可能触发重新编译/捕获。建议分别测冷启动、稳态均值、P95/P99、显存峰值，并用 CUDA event 和同步后的 wall clock 双重核对。

作者实现入口（路径已核查）：

- [posttrain_acceleration.py](https://github.com/ky-ji/WM4VLA/blob/main/metaworld/RLinf/wm4vla_rlinf/src/wm4vla_rlinf/adapters/posttrain_acceleration.py)：部署侧加速适配器。
- [benchmark_accelerated_metaworld_wm.py](https://github.com/ky-ji/WM4VLA/blob/main/metaworld/cosmos-predict2.5/wm4vla/scripts/benchmark_accelerated_metaworld_wm.py)：比较预测延迟和质量的入口。
- [官方 Meta-World 指南](https://github.com/ky-ji/WM4VLA/blob/main/metaworld/README.md)：从 tokenizer 到策略适配。

## 7. WM4VLA+：让 VLA 在训练时看到部署输入

单独训练 WM 后先冻结它。离线在每个有效目标 t 随机选跨度 h，读取同 episode 的源图像及动作前缀，生成预测图像。专家目标动作块以 t 为起始，而不是 k：

$$
\theta^*=\arg\min_\theta\mathbb E\left[\mathcal L_{\rm VLA}(\pi_\theta(\hat{o}_t,s_t,x),U^*_t)\right].
$$

训练使用记录的目标状态，在线则用控制器因果传播的状态。这又产生一个状态分布差异，需要专门量化，不应在评测时给策略未来真值。实际执行中还需要监测队列版本和预测目标时间。

训练数据建议记录：episode_id、source_frame_id、target_frame_id、source_ts_ns、target_ts_ns、prefix_action_ids、action_valid_mask、calibration_id、wm_checkpoint_hash、source_camera_ids、forecast_camera_ids、quality_flags。按原始 episode 分训练/验证/测试后再构建多跨度样本，避免同一视频的相邻窗口泄漏。

## 8. 从开源工程走到完整复现

官方仓库公开 Meta-World 和 Kinetix 两条线，以及 [Hugging Face 模型库](https://huggingface.co/Kerwin0001/WM4VLA)。先阅读对应依赖、许可证和权重来源；固定 git commit 与子模块版本，检查权重校验和。作者 README 提供评测入口，不能假定不同版本的依赖直接兼容。

第一阶段：只运行仓库独立的 CPU 合成契约。

~~~bash
python3 examples/wm4vla_timing_contract_cpu.py
~~~

第二阶段：在隔离 GPU 环境克隆官方仓库，依据 README 安装依赖；先下载 LightVAE、Cosmos 单步 WM 与所需文本嵌入，再运行作者的 benchmark。数据目录须按官方说明准备，不是仅下载权重便有完整数据。

~~~bash
git clone --recurse-submodules https://github.com/ky-ji/WM4VLA.git
cd WM4VLA
huggingface-cli download Kerwin0001/WM4VLA --local-dir ./metaworld/checkpoints/wm4vla_hf
~~~

第三阶段：验证固定策略下 stale / predicted / oracle 三路观测对照，保持控制周期、动作队列、随机种子、任务和策略相同。仅 oracle 离线诊断可读目标真值，不能部署。

第四阶段：用 README 的 RLinf 评测入口，分别指定冻结和 WM4VLA+ 权重，配套 norm_stats；按 d=1,2,3,4 使用 WM_DELAY=2,3,5,6。不要混用基线和适配权重的归一化文件。

第五阶段：有足够训练资源再跑 LightVAE 蒸馏、全参数 teacher、DMD2 student、离线生成及 VLA 适配。论文真机 WM 训练使用 4×A100 80GB，策略 8×A100 80GB；4×48GB 的自有环境应先验证 FSDP、激活检查点、microbatch 和梯度累积，不能承诺等价显存或速度。

## 9. 评估：必须把预测质量与控制收益分开

作者项目报告固定策略、同调度下的 Meta-World 观测隔离实验：stale 47.56%，forecast 55.91%，oracle 60.53%。

$$
R_{\rm oracle}=(55.91-47.56)/(60.53-47.56)\approx0.644.
$$

这是收回了约 64.4% 的 oracle 增益，不是成功率提高 64.4 个百分点。动态输送带实验中 WM4VLA 31/50 成功，RTC 26/50；样本有限，不应单凭该差异宣称统计显著或泛化到所有工位。论文的 31.3 ms 是隔离的 WM 延迟，不是全链路控制延迟。

建议工程验收矩阵：

| 组别 | 图像 | 策略 | 诊断目的 |
| --- | --- | --- | --- |
| Sync | 当前 | 冻结 | 同步停顿基线 |
| Naive Async | 旧帧 | 冻结 | 延迟下视觉偏差 |
| RTC | 旧帧 | 冻结+衔接 | 动作衔接能力 |
| WM4VLA | 预测 | 冻结 | 单独视觉预见 |
| WM4VLA+ | 预测 | 适配 | 减少域偏移 |
| Oracle | 未来真值 | 冻结 | 仅离线机制上限 |

除成功率外，记录 P95 像素重投影、工件中心误差、末端目标误差、预测覆盖率、超时、接管率、每工序周期和失败原因。PSNR 可能被静态背景主导；用手-物接触区 ROI 单独评估，结合几何误差与闭环成功率。

## 10. 工业采集及部署的技术价值与边界

对于 UMI/EGO，现有高精度头手位姿与同步 RGB 可以生成动作条件预测训练对，但人手动作的坐标系、夹爪语义、相机外参及接触力学与机器人存在差异。应先构建统一世界坐标、物理时间和设备 ABI，再做域适配。仅有普通视频而无可信动作条件，不能直接复刻作者的动作条件实验。

建议首个仿真实验用移动工件抓取与静态精密放置两个任务，固定同一数据预算，分别注入 0、50、100、150 ms 感知延迟并比较上述六组。静态任务是重要负对照：如果目标不动，视觉预测可能只有开销和幻觉。世界模型并非安全传感器；遮挡、碰撞、意外移动、人工接管或高不确定性时，必须使用真实观测重新规划并保留独立控制器约束。

学习自检：为什么 h 不能超过可承诺动作前缀？为什么训练的目标图像不能参与在线编码？为什么 31.3 ms 不能直接推出 20 Hz 全系统实时？能答清楚这三个问题，再进入模型训练。
