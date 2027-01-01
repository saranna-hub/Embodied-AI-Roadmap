---
title: "EGO 掌面坐标系、MANO 腕部6DoF与跨关节协方差"
description: "从三维关键点构造有语义的右手系，识别MANO根旋转与平移约定，传播6×6协方差，遮挡插值及可执行CPU验证"
sidebar:
  order: 19
---

> 2027-01-01。延续[多目鲁棒融合与置信度](../ego-hand-robust-fusion-uncertainty/)。本课是几何与接口深化，不是新论文发布或真实设备精度报告。已核查 [MANO 原始项目](https://mano.is.tue.mpg.de/)（SIGGRAPH Asia 2017）、[SMPL-X MANO 实现](https://github.com/vchoutas/smplx/blob/main/smplx/body_models.py)、[HOT3D 官方工具](https://github.com/facebookresearch/hot3d)、[SciPy align_vectors](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.align_vectors.html) 与 [Slerp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Slerp.html)。不分发需许可的 MANO 模型资产。

## 1. 为什么腕点准确仍然不能直接监督末端动作？

上节已从多视角得到三维关键点及协方差。本节输出不是 21×3 关键点本身，而是带身份、坐标系和置信度的腕部刚体状态。只有一个腕点时，旋转的三个自由度均不可观；即使知道一根骨骼方向，绕该骨骼的旋转仍不可观。至少需要两个不共线的方向。掌面由可弯曲的人手构成，几何掌面帧只是腕姿代理，不等于医学腕关节角或 MANO 根关节帧。

![掌面坐标系与数据链](/Embodied-AI-Roadmap/diagrams/ego-palm-frame-system.svg)

输入：同一真实曝光时刻的佩戴者左右手标识、腕点及食指/小指 MCP（三维米制）、有效性掩码、9×9 联合协方差、头姿/标定版本。输出：世界系位置、旋转、6×6 局部协方差、拒绝原因、源帧及是否为预测。若数据只有每点 3×3 方差，不要假造跨关节独立性，应明确近似假设。

## 2. 显式定义左右手掌面

设腕点 $w$、食指 MCP $a$、小指 MCP $b$，采用本课工程约定，右手 $s=1$、左手 $s=-1$：

$$
u=a-b,\quad v=(a+b)/2-w,\quad x=s u/\|u\|.
$$

$$
v_\perp=(I-xx^\top)v,\quad y=v_\perp/\|v_\perp\|,\quad z=x\times y.
$$

$$
R_{WP}=[x\ y\ z],\qquad t_{WP}=w.
$$

P 为掌面帧，W 为世界帧。向量写成列，主动旋转将 P 的坐标映射到 W。这样左右手都满足 $\det R=+1$。同一语义点镜像后，侧别符号固定；不要为了降低帧间变化而任意翻转掌面法向。真实背侧/掌侧的正负需用带方向标记的标定姿态确认。该帧不是任何厂商默认定义。

长度检查：$\|u\|,\|v\|$ 必须足够大；退化指标

$$
\eta=\|v_\perp\|/\|v\|=|\sin\angle(u,v)|.
$$

当 $\eta$ 接近零，法向受微小点噪声剧烈扰动。样例脚本使用 15mm 和 0.25 作为演示门槛，非通用阈值；真实阈值按手尺寸、三维噪声和覆盖率校准。必须先检查身份和三点有效性再求帧。MCP 不等于指尖，点索引依赖具体数据集。

## 3. MANO 根参数和几何腕点并非同一字段

MANO 原理：身份形状 $\beta$ 决定模板与关节位置，关节姿态 $\theta$ 驱动局部旋转和姿态修正，线性混合蒙皮生成网格。简记为

$$
V(\beta,\theta)=\operatorname{LBS}(\bar V+B_S(\beta)+B_P(\theta),J(\beta),\theta,W).
$$

SMPL-X 中 MANO 类包含 15 个手指关节以及根；非 PCA 模式手指轴角为 45 维，根旋转另为 3 维，平移为 3 维。PCA 模式将低维系数展开；是否加入训练集平均手姿由 flat_hand_mean 控制。把 45 维偏移量当作绝对旋转或把 PCA 系数当作 15 组轴角，均会产生错误手形。

示例接口（需取得模型许可，本站未运行此段）：

~~~python
import smplx
import torch
m = smplx.MANO(model_path="models/mano", is_rhand=True,
               use_pca=False, flat_hand_mean=False)
out = m(betas=torch.zeros(1, 10),
        hand_pose=torch.zeros(1, 45),
        global_orient=torch.zeros(1, 3),
        transl=torch.zeros(1, 3))
print(out.joints.shape, out.vertices.shape)
~~~

不要假定 transl 等于腕点。若根关节在模型形状空间为 $J_0(\beta)$，许多实现的根旋转绕该关节施加；输出腕点需从 forward 的 joints 取值。固定形状和姿态时，先用零 transl 计算腕点 $j_0$，再设 transl 为目标腕点减 $j_0$，执行 forward 并回读误差。模型根帧 M 和掌面帧 P 之间应通过静态标定估计 $R_{PM}$，检查

$$
R_{WM}=R_{WP}R_{PM}.
$$

若不同手型或掌指活动造成相对旋转随时间变化，则单个固定外参只是近似。机器人 TCP 亦需独立标定 $T_{P,TCP}$，不可直接使用 MANO global_orient。

### 数据集接口陷阱

HOT3D 同时提供 UmeTrack 和 MANO，二者关节序列、蒙皮、左右手约定不同。其 [UmeTrack provider](https://github.com/facebookresearch/hot3d/blob/main/hot3d/data_loaders/UmeTrackHandDataProvider.py) 对右手进行 X 轴镜像以适配左手模板；这是模型层镜像，不能把反射矩阵当作 SO(3) 旋转。另见 [HOT3D Clips](https://github.com/facebookresearch/hot3d/blob/main/hot3d/clips/README.md) 的 wrist_xform 字段。不要仅凭字段名推断主动或被动方向：加载后用三维腕点、网格及相机重投影检验方向。分别记录 dataset_joint_order、hand_model_version、pose_mean、unit 和 transform_convention。

## 4. 多掌部点拟合：Kabsch 与可观测性

如果另有中指、无名指 MCP 及稳定掌部点，固定身份模板 $b_i$ 后，估计

$$
\min_{R\in SO(3),t}\sum_i w_i\|a_i-Rb_i-t\|^2.
$$

加权中心化后构造 $H=\sum_i w_i(b_i-\bar b)(a_i-\bar a)^\top$，令 $H=U D V^\top$：

$$
R=V\operatorname{diag}(1,1,\det(VU^\top))U^\top,\quad t=\bar a-R\bar b.
$$

不能用 SVD 的反射解表示腕旋转。共面但非共线的三点在刚体对应已知时可以确定旋转；共线则不能，检测第二奇异值及点间尺度而非要求第三奇异值必为正。SciPy align_vectors 可直接对两个已中心化向量组做旋转拟合，长度会隐式影响权重；其 sensitivity 不是无需缩放的通用协方差，更不处理所有共享头姿导致的相关误差。若要估计完整相关噪声下的最优位姿，应改用广义最小二乘与迭代 SE(3) 优化。当前 CPU 代码实现三点坐标帧而非加权 Kabsch。

## 5. 从 9×9 到 6×6：跨关节误差传播

![协方差与退化示意](/Embodied-AI-Roadmap/diagrams/ego-palm-frame-detail.svg)

令 $q=[w^\top,a^\top,b^\top]^\top$，以参考估计 $t_0,R_0$ 定义世界轴上的局部误差：

$$
e(q)=\begin{bmatrix}t(q)-t_0\\
\operatorname{Log}(R(q)R_0^\top)^\vee\end{bmatrix}.
$$

这是位置加世界轴旋转向量的局部参数，不是完整 SE(3) 对数或右扰动。用中央差分 $h=10^{-6}m$ 求 $J$：

$$
J_{:i}=\frac{e(q+h e_i)-e(q-h e_i)}{2h},\qquad
\Sigma_6=J\Sigma_9J^\top.
$$

旋转块单位 rad²、位置块 m²、交叉块 m·rad。对共同平移 $c$，三个点都加同一个向量时 $u,v$ 不变，因此旋转误差为零，但腕位置仍然变化。若点噪声独立且共同平移标准差为 $\sigma_c$，令 $B=[I,I,I]^\top$：

$$
\Sigma_9=\sigma_p^2 I_9+\sigma_c^2 BB^\top .
$$

实际头部旋转误差不同：各点的位移随力臂而变，整只手同时发生姿态旋转。需要从上一课头姿 Jacobian 构造跨点相关块，不能用共同平移反例声称头姿误差完全消失。线性化仅在局部有效；退化、错误身份、错误匹配、非高斯尾部均须额外门控。

## 6. 遮挡、插值与下游动作

短时两端均有观测，离线可用平移插值与旋转 SLERP：

$$
R(\alpha)=R_0\operatorname{Exp}\left(\alpha\operatorname{Log}(R_0^\top R_1)\right),\quad
\alpha=(t-t_0)/(t_1-t_0).
$$

SciPy Slerp 在两个关键帧之间沿最短旋转路径；若真实手腕在遮挡中转动超过半圈，端点不足以恢复路径。实时任务不能使用未来帧，需另设预测模型，并在重新可见时校验残差。长遮挡、身份不确定、退化或接触变化无法确认时，不导出绝对动作监督。即使预测平滑也须记录 source_type=imputed 或 predicted，不伪装为测量。本节尚未执行时序插值测试。

建议输出：timestamp_ns、wearer_id、hand_side、frame_id、wrist_position_m、R_world_from_palm、cov_6x6、cov_layout、joint_valid_mask、geometry_eta、source_type、is_imputed、valid、reason、calibration_revision。LeRobot 的 action 仅引用经可行性和重定向验证的目标，保留原始手部标签和源帧，避免把腕姿代理写成机器人实测 TCP。

## 7. 本地可复现实验与验收矩阵

[NumPy CPU 代码](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/ego_palm_frame_cpu.py)：

~~~bash
python -m pip install numpy
python examples/ego_palm_frame_cpu.py
~~~

合成点：腕 (0,0,0.5)m，两个 MCP 分别为 (±0.035,0.07,0.5)m。固定随机种子42，每点独立噪声1mm，加共同平移3mm标准差，4000次 Monte Carlo。独立执行六项断言通过。

| 检查 | 结果 |
| --- | --- |
| 左右语义与旋转正交性 | 镜像点配合侧别得到同一示例帧 |
| 世界刚体变换 | 位置、旋转符合等变性 |
| 共线退化 | 拒绝 |
| 共同平移 | 3mm位置标准差，旋转贡献为零 |
| 6维95%置信椭球 | 94.675%经验覆盖率（打印0.9467） |
| 掌宽缩至30% | 指定旋转轴标准差增加3.333倍 |

置信椭球以6自由度卡方95%分位12.591587计算。该结果只说明指定的小噪声合成条件下局部误差传播可行，不能外推到真实手部检测或 MANO 误差。

真实实验固定佩戴者身份、相机帧、三维真值和检测器，比较三点帧、加权多点 Kabsch、MANO 根旋转加静态外参和时序预测四组。测试分层：正常张掌、捏合、食指 MCP 遮挡、掌面近退化、左右交叉、快速转头、完整出画再入画。报告绝对腕位置 mm、SO(3) 角误差 deg、全帧达标率、有效覆盖率、预测占比、重关联错误、6维置信覆盖率、计算耗时。角误差用 $\|\operatorname{Log}(R_{\mathrm{gt}}^\top R_{\mathrm{pred}})^\vee\|$，不做 PA 后再称绝对腕精度。不同佩戴者与采集 session 隔离训练和测试。

后续可将局部腕帧接入手物接触约束及重定向控制；不要把真实设备未测的5mm或任何角精度写成达标结果。
