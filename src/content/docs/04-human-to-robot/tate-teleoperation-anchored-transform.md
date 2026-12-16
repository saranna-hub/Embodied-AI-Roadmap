---
title: "TATE：少量遥操作锚定的 EGO 动作迁移"
description: "从单目手部轨迹、事件相位、岭回归及高斯最优传输到 π₀.₅ 混合数据后训练"
sidebar:
  order: 56
---

> 2026-12-16 调研：[论文 v1（2026-12-14）](https://arxiv.org/html/2612.21340v1)、[作者 MIT 开源工程及 README](https://github.com/Agentic-Intelligence-Lab/TATE)、[中文 README](https://github.com/Agentic-Intelligence-Lab/TATE/blob/main/README-zh.md)。下文推导、算例、原理图及 CPU 小实验为独立教学设计；未执行作者 GPU 训练，也未验证工业现场精度。

## 1. 问题：EGO 数据为什么不能直接混进后训练？

同一工件，人手轨迹和设备 TCP 轨迹的分布不一定相同：单目深度存在偏差，夹爪与手指几何不同，工位坐标及工作空间也不一致。即便动作语义相同，直接监督设备末端位姿也可能产生系统偏差。

TATE 不训练新的 VLA 架构，而是在数据侧拟合一个**任务和目标平台专属**的轨迹变换。它利用已经用于微调的少量遥操作数据作为锚点，不要求人类与设备示教逐条配对。原 RGB 不做生成式改写。

![从人类视频到混合后训练](/Embodied-AI-Roadmap/diagrams/tate-system.svg)

输入为两组独立 episode：人类视频与重建姿态、目标平台图像与测量状态。输出是带目标平台动作语义的 EGO 训练 episode；同一人类视频可以针对不同平台分别生成标签。

$$
\mathcal D_h=\{(I^h_{1:T_i},P^h_{1:T_i},g^h_{1:T_i})\}_{i=1}^{N_h},
\quad
\mathcal D_r=\{(I^r_{1:S_j},P^r_{1:S_j},g^r_{1:S_j})\}_{j=1}^{N_r}.
$$

这里 $P=(p,R)$ 表示位置与旋转，$g$ 为夹爪状态。论文录制人类数据时使用源工位固定头相机，并非任意移动头戴视频。不能把本文理解为已经解决通用移动 EGO 的定位问题。

## 2. 几何输入：从 21 个手部关键点到 TCP

WiLoR 恢复手部三维关键点；手指尖中点给出虚拟夹爪的位置。设拇指与食指指尖为 $x_{\rm th},x_{\rm in}$：

$$
p_{\rm virtual}=\frac{x_{\rm th}+x_{\rm in}}2.
$$

定义归一化算子 $n(x)=x/\|x\|$。夹爪轴取两指 MCP 连线，前向由腕指向四个非拇指 MCP 的均值，再进行 Gram–Schmidt 正交化：

$$
a=n(x_{\rm in,MCP}-x_{\rm th,MCP}),\quad
b=n(v-a(a^\top v)),\quad c=a\times b.
$$

矩阵 $[a,b,c]$ 的行列式应为正一。真实工具轴顺序需应用固定手到 TCP 变换；近共线、遮挡或突变的关键点需要标记无效。夹爪开闭依据指尖距离与手掌尺度的比值：

$$
d_g=\frac{\|x_{\rm th}-x_{\rm in}\|}{\|x_{\rm wrist}-x_{\rm middle,MCP}\|}.
$$

对已知源相机外参，采用左乘坐标约定，$T^A_B$ 把 B 中坐标映射到 A：

$$
T^{B_i}_{TCP}=T^{B_i}_{C}T^C_{\rm hand}T^{\rm hand}_{TCP}.
$$

目标平台采用 FK 从测量关节角恢复 TCP，避免用命令关节角替代真实状态。移动头戴扩展（独立建议）则必须引入逐帧 $T^W_C(t)$，必要时通过工位标定转到任务坐标；不能沿用固定外参。

## 3. 空间和时间两个对齐问题

对首帧检测目标工件和放置位置。令两框中心分别为 $c_o,c_t$，目标框宽高为 $w,h$：

$$
s=\operatorname{diag}(w,h)^{-1}(c_o-c_t).
$$

例：目标中心 (320,240)，物体 (400,200)，宽高 (160,80)，则 $s=(0.5,-0.5)$。全图共同平移或沿两轴等比例放缩不改变结果；三维视角、遮挡、目标形状变化则可能改变结果。Grounding DINO 首帧框必须先人工抽检。两个平台的相机视角与场景范围要可比。

时间对齐不按帧号，而按夹爪开闭事件。令 $t_m$ 为起点、各次状态切换及终点：

$$
\phi(t)=m+\frac{t-t_m}{t_{m+1}-t_m},\qquad t_m\le t\le t_{m+1}.
$$

给定统一相位网格 $q_k$，反查每个 episode 的物理时刻；位置做线性插值，旋转做 SLERP。例：抓取在 2 秒、释放在 6 秒，则 4 秒为抓取后 0.5 相位；若另一轨迹抓取在 1 秒、释放在 3 秒，对应时刻是 2 秒。事件类型、顺序或数量不同的 episode 不宜强行对齐。双臂独立拟合仍要检查相互协同。

## 4. 轨迹向量和条件均值

将每条轨迹重采样为 $K$ 点，位置向量维度为 $D=3K$。旋转不能直接平均欧拉角；使用目标训练样本在每个相位的 chordal mean $\bar R_k$ 作为公共基准，以旋转向量表示：

$$
y^p=\operatorname{vec}(p_1,\ldots,p_K),\qquad
\omega_k=\operatorname{Log}(\bar R_k^\top R_k)^\vee.
$$

旋转矩阵平均可先求和再做 SVD 投影到 SO(3)，并修正负行列式。接近 $\pi$ 的旋转存在 log 分支问题，需检查轨迹连续性。

对人类 h 与平台 r 分别拟合岭回归。各域使用自身拟合集的场景坐标均值和标准差：

$$
f_d(s)=[1,(s_x-m_{dx})/\sigma_{dx},(s_y-m_{dy})/\sigma_{dy}]^\top,\quad
\mu_d(s)=B_d^\top f_d(s).
$$

令 $F_d$ 为 $N_d\times3$ 的设计矩阵，$Y_d$ 为 $N_d\times D$ 的轨迹矩阵。一个常用的岭回归求解写法（截距是否惩罚按实现核对）：

$$
B_d=(F_d^\top F_d+\lambda L)^{-1}F_d^\top Y_d.
$$

实际用线性方程求解而非显式逆。场景方差趋零时避免除零。位置与旋转分别拟合。残差定义：

$$
e_d=y_d-\mu_d(s).
$$

这一步先剥离场景位置变化带来的运动差异。如果直接做全局均值对齐，可能把物体布局差异误当成设备运动误差。每个新的工位或工艺都需要检验条件均值是否仍适用。

## 5. 低秩残差与最优传输

![场景条件均值与残差传输](/Embodied-AI-Roadmap/diagrams/tate-detail.svg)

当 $K=100$，每条位置轨迹已有 300 维，但 20 条目标轨迹的中心化经验协方差秩最多 19，无法直接可靠求逆。把人类和目标残差矩阵按样本数加权拼接：

$$
M=\begin{bmatrix}E_h/\sqrt{N_h}\\E_r/\sqrt{N_r}\end{bmatrix},
\quad M=Q\Sigma V^\top,\quad U=V_{:,1:r}.
$$

两个域按规模归一，避免人类样本数大而完全决定主方向。$U^\top U=I$。残差低维坐标 $z=U^\top e$。一种可用于复现实验的收缩协方差写法（教学示意，具体参数从作者配置核实）：

$$
C_d=(1-\gamma)\widehat C_d+\gamma\frac{\operatorname{tr}(\widehat C_d)}r I+\epsilon I.
$$

对零均值高斯，二次代价下最优传输的线性映射为：

$$
A_0=C_h^{-1/2}(C_h^{1/2}C_rC_h^{1/2})^{1/2}C_h^{-1/2}.
$$

对称正定矩阵的平方根通过特征分解计算，不是逐元素开方。令中间矩阵平方根为 $S$，则

$$
A_0 C_h A_0^\top=C_h^{-1/2}S^2 C_h^{-1/2}=C_r.
$$

论文对映射特征值裁剪以抑制过强缩放；裁剪之后一般不再严格满足协方差等式。高斯只是残差分布近似，不保证多峰技能与接触事件的一一对应。

## 6. 合成目标轨迹与可计算例子

定义 $P_U=UU^\top$。保留一部分低秩之外的人类变化，再加上目标平台对应场景的名义轨迹：

$$
\hat y=\mu_r(s)+UAU^\top(y-\mu_h(s))+\eta(I-P_U)(y-\mu_h(s)).
$$

假设某场景的人类名义位置为 100 mm、目标名义位置为 70 mm，人类实际位置为 130 mm。该方向人类残差方差 400，目标方差 100，则标量映射为：

$$
A_0=\sqrt{100/400}=0.5,\qquad \hat y=70+0.5(130-100)=85\ {\rm mm}.
$$

不是简单整体平移，也不是把每条人类示教改成完全一样的目标均值。若另一个未建模方向残差 8 mm，设 $\eta=0.25$，则保留 2 mm。上述参数是教学算例，并非论文超参数。

重建旋转：

$$
\hat R_k=\bar R_k\operatorname{Exp}([\hat\omega_k]_\times).
$$

沿逆相位映射返回原视频时间戳，保留源 RGB 及夹爪状态。轨迹分布变得相近不代表逐帧视觉与动作一定物理一致；尤其在插孔接触、手遮挡、夹爪闭合时应检查像素重投影及可达性。

## 7. 源码入口及数据生产复现

官方 README 提供了分阶段命令，要求 Linux、Python 3.11、CUDA、FFmpeg 及 WiLoR/MANO、Grounding DINO、OpenPI 权重。执行第三方安装脚本前审阅依赖和下载地址，记录 git rev-parse HEAD 与模型版本。

| 阶段 | 作者入口 | 主要产物 |
| --- | --- | --- |
| 首帧定位 | preprocess.new_task preview | scenes.json 与检测图 |
| 手部重建 | preprocess.new_task hands | wilor_hands.json |
| 虚拟夹爪 | preprocess.new_task eef | eef.json |
| 目标 FK | preprocess.new_task robot | tcp.json |
| 轨迹映射 | preprocess.new_task transform | model-侧别.json、目标轨迹 NPZ、train.json |
| 数据打包 | training.package_trajectories | LeRobot dataset |
| 独立评估 | evaluation.heldout | MMD 与可选 DTW 指标 |

在作者仓库根目录配置 examples/new_task.yaml，分别指定 source_robot、target_robot、相机标定、活动手臂、夹爪事件与场景 prompt。检查 cfg/robots/arx.yaml 及目标平台配置，关节字段顺序、弧度、米和 TCP offset 都要核对。

    TASK=examples/new_task.yaml
    RUN=outputs/run-steps
    python -m preprocess.new_task preview "$TASK" "$RUN"
    python -m preprocess.new_task hands "$TASK" "$RUN"
    python -m preprocess.new_task eef "$TASK" "$RUN"
    python -m preprocess.new_task robot "$TASK" "$RUN"
    python -m preprocess.new_task transform "$TASK" "$RUN"
    python -m training.package_trajectories "$RUN/train.json" "$RUN/local/task-e80r20" --ego-count 80 --robot-count 20

配置 holdout_ids 后再拟合；不要让保留评估数据参与条件均值、协方差、归一化统计。作者打包器使用连续有效区段，若有无效间隔不能跨段构造 next-frame 动作。原始轨迹、变换版本、时间戳、质量掩码和样本来源均应保留。

## 8. π₀.₅ 后训练的接口契约

本文不是 RL 后训练：它通过监督动作数据全量微调 π₀.₅。论文每种配置训练两 epoch、一个训练种子；作者 README 的默认示例为十 epoch，复现论文需显式覆盖。论文 EGO 样本屏蔽腕部相机，README 打包示例采用 head-only，不能假设 README 默认配置完全复刻论文。

目标状态由目标 TCP 轨迹构造，动作对应下一有效帧。应读取实际打包器及训练配置确认是绝对位姿还是增量。若自行改造为相对旋转，必须同时匹配模型输入和部署反变换。例如末端局部增量：

$$
\Delta p_t=R_t^\top(p_{t+1}-p_t),\qquad
\Delta R_t=R_t^\top R_{t+1}.
$$

不要直接相减四元数。每个动作块需要确认 horizon、频率、单位、左右手拼接、夹爪 0/1 语义和 padding mask。各混合比例重新计算其训练归一化资产，不能用测试数据估计。

π₀.₅ 的流匹配学习可用常见噪声到数据约定说明：

$$
x_\tau=(1-\tau)a+\tau\epsilon,\qquad
\mathcal L=\mathbb E\|v_\theta(x_\tau,\tau,o,l)-(\epsilon-a)\|^2.
$$

轨迹迁移只改变标签 $a$ 及相应状态；并没有新建 flow expert 或改变目标函数。以 episode 数混合并不等价于 frame/token 采样比例，应记录有效样本数和实际抽样权重。

作者训练入口为 scripts/train_arx_pi05_state.sh；配置 PER_GPU_BS、NUM_EPOCHS、DATASET、DATASET_ROOT、WEIGHTS、ASSETS 与 CHECKPOINTS。建议先小 batch 跑通一个优化步、观察显存，再扩大规模；4 张 48GB GPU 的全量微调可行性未实测。

## 9. 指标与工业适用边界

论文表 I 的核心实验（每任务、平台、条件 40 次试验；四任务均值）：

| 微调数据 | ARX X5 | PiPER-X |
| --- | ---: | ---: |
| 100 目标 | 73.13% | 90.00% |
| 20 目标 | 46.25% | 65.63% |
| 20 目标 + 80 原始 EGO | 40.63% | 53.13% |
| 20 目标 + 80 TATE EGO | 68.13% | 83.13% |

故固定 20 条目标数据时增益为 21.88、17.50 个百分点。只使用转换后的 EGO 进行模型微调仍有 20 条目标轨迹参与转换拟合，不能称为零目标数据迁移。论文表 II 的 ARX 位置轨迹参考差异由 137.01 mm 降为 20.93 mm，仍非毫米级绝对定位精度；DTW 配对参考不是手部真值。

独立评估可采用 RBF 核的有偏 MMD²（明确区别于其他估计器）：

$$
\widehat{\mathrm{MMD}}^2=\frac{\sum_{i,j}k(x_i,x_j)}{n^2}
+\frac{\sum_{i,j}k(y_i,y_j)}{m^2}
-\frac{2\sum_{i,j}k(x_i,y_j)}{nm}.
$$

低 MMD 不能替代逐轨迹可达性、碰撞及接触检查。固定工位抓放更接近本文条件；活动头戴相机、跨工序、多接触阶段和精密插装需要独立验证。

## 10. 动手实验及迁移路线

本仓库根目录运行独立的标准库 CPU 教学测试：

    python3 examples/tate_trajectory_contract_cpu.py

覆盖场景平移缩放不变性、事件相位往返、标量高斯协方差、低秩残差保留、夹爪基准位置及样本预算。它不是作者完整 OT 实现。

建议先在仿真抓放与装配任务进行消融：固定 20 条目标训练数据，比较原始 EGO、仅条件均值、均值加低秩 OT、完整 TATE，再加入 100 条目标基线。统一随机初态和模型版本，至少三训练种子；分别报告成功率、数据生产耗时、MMD、位置/角度参考差异、接触阶段失败率。以独立高精度 UMI 位姿作为对照可区分单目重建误差和跨本体动作分布误差。

上线前保留原始标签与映射后的标签双版本，记录源坐标系、目标 TCP、拟合集 ID、场景范围及版本号。超出拟合范围应拒绝自动生成，避免低秩外推为不可执行动作。延伸阅读：[EgoStudy](/Embodied-AI-Roadmap/04-human-to-robot/egostudy-scaling-action-components/) 与 [EgoEngine](/Embodied-AI-Roadmap/04-human-to-robot/egoengine-deep/)。
