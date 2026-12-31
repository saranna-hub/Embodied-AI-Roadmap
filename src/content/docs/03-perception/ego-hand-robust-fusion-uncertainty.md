---
title: "EGO 多视角手部鲁棒融合：离群拒绝、3D 协方差与腕部6DoF不确定性"
description: "从多视角手部自举、Lee-Civera 和 Anipose 源码出发，推导加权重投影、视差退化、SE(3) 误差传播与置信度校准"
sidebar:
  order: 24
---

> 2026-12-31 | 本课延续[鱼眼射线与虚拟裁剪](/Embodied-AI-Roadmap/03-perception/fisheye-hand-ray-perspective-crop/)和[视频帧血缘](/Embodied-AI-Roadmap/02-data-engineering/ego-video-cfr-frame-lineage-contract/)。是公开方法的几何深化，不是新论文，也不是作者模型复现。独立 CPU 合成验证已执行；真实鱼眼、动捕、原版 MATLAB 与 GPU 尚未执行。

## 1. 为什么高置信度也会产生错误三维手？

检测网络的 score 代表其自身预测信心，不是像素误差方差，更不是三维位置精度。两路相机同时把另一只手的腕点当成目标时，甚至能给出极小重投影误差。实际需要先确认佩戴者、手侧、源帧曝光时刻和标定版本，再评估观测几何。

![鲁棒多视角融合与不确定性输出](/Embodied-AI-Roadmap/diagrams/ego-hand-uncertainty-system.svg)

三个有代表性的公开方法：

| 方法 | 关键技术 | 工程边界 |
| --- | --- | --- |
| [Simon 等，CVPR 2017](https://arxiv.org/abs/1704.07809) | 多视角检测、RANSAC、回投伪标签自举；同一手指联合筛选 | 错误身份或共享遮挡会污染伪标签 |
| [Lee 与 Civera，2020](https://arxiv.org/abs/2008.01258) | 双视角候选、内点更新、由视角数/平均残差/最大视差估计三维不确定性 | 作者仿真查表并非完整的三维协方差，换设备须复校 |
| [Anipose，2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8498918/) | 多目关键点、候选组合、时空约束 | 通用姿态工具不是 EGO 专用手模型；平滑可能抹掉接触瞬态 |

## 2. 源码入口与算法结构

[Lee-Civera MATLAB 官方实现](https://github.com/sunghoon031/RobustUncertaintyAwareMultiviewTriangulation) 内的 ReleaseCode 脚本包含 TwoViewRansac、DLT、GaussNewton、TrilinearInterpolation、RunMultiviewTriangulation；后者从仿真所得 uncertainty.mat 插值估计误差。GenerateUncertaintyData.m 可重新生成网格，注意备份旧文件。作者查表依赖特定仿真设置，不能将插值数值直接解释为任意鱼眼设备的 95% 置信区间。

[Anipose 源码](https://github.com/lambdaloop/aniposelib/blob/master/aniposelib/cameras.py) 中 CameraGroup.triangulate_ransac 将 C×N×2 输入重塑并转给 triangulate_possible；后者遍历候选组合及缺失观测，选择重投影误差较小的候选，返回三维点、选中标记、二维点和误差。不要仅凭函数名把它等同于随机采样次数可配置的经典 RANSAC。实际签名按锁定版本核对。[API 文档](https://anipose.readthedocs.io/en/latest/aniposelib-api.html)。

本课独立实现（非以上代码移植）枚举两视角候选，先做正深度和视差检查，再按全视角标准化残差计数，最多内点优先，同数取截断残差较小的候选；之后仅在内点做 Gauss-Newton，若重新检验内点集改变则拒绝。生产可迭代更新内点，但必须设置停止条件，记录前后集合与原因。四目设备至少三内点的示例门槛是为了抵抗一个错误视角，不是通用常数；双目模式只有两点时无法靠同一对观测独立证明对应正确。

## 3. 加权重投影、Jacobian 和鲁棒门控

以原始相机像素为观测，令世界点为 $p$，每路残差为 $r_i=u_i-\pi_i(T_{C_iW}p)$。可从留出标注集按相机、关节、遮挡、图像区域和 score 分桶估计二维误差协方差 $\Sigma_i$，对各向异性误差保留 2×2 矩阵；置信度未校准时不能直接用 score 的倒数作方差。

$$
\hat p=\arg\min_p\sum_{i\in \mathcal I}\rho(r_i^\top\Sigma_i^{-1}r_i).
$$

$\rho$ 可用 Huber 或截断损失。先筛几何候选，再优化，不要将鲁棒核当成身份验证。针孔相机无畸变时，令 $q=(x,y,z)^\top$ 为相机坐标，投影导数为

$$
J_{\pi}=\begin{bmatrix} f_x/z &0&-f_xx/z^2\\0&f_y/z&-f_yy/z^2\end{bmatrix},\qquad J_i=J_\pi R_{C_iW}.
$$

对于鱼眼必须使用实际畸变投影 Jacobian（自动微分或中心差分验证），不可在边缘直接套针孔导数。设白化 Jacobian 为 $\tilde J_i=L_i^{-1}J_i$，$\Sigma_i=L_iL_i^\top$，局部正常方程：

$$
H=\sum_i \tilde J_i^\top \tilde J_i,\qquad \Delta p=H^{-1}\sum_i J_i^\top\Sigma_i^{-1}r_i.
$$

实现宜用 QR/SVD 或线性求解而非显式求逆求更新；检查正深度、有限值、最大有效视差、最小奇异值、条件数。若原始像素误差是独立零均值高斯，已知相机参数且内点集固定，可近似得到

$$
\Sigma_p\simeq H^{-1}.
$$

这是局部条件协方差，不包含身份错误、内点选择偏差、网络系统偏差、时间误差或相机外参不确定性。鲁棒权重改变时不能把普通逆 Hessian 无条件解释为校准概率；应用蒙特卡洛、重采样或独立留出覆盖率验证。

## 4. 深度为什么特别不可靠？

平行双目，焦距 $f$、基线 $B$、视差 $d$，有 $z=fB/d$。若左右像素独立且标准差同为 $\sigma_u$，

$$
\sigma_z\simeq\frac{z^2}{fB}\sqrt{2}\sigma_u.
$$

基线缩小十倍，深度标准差放大约十倍，即使回投误差相同。真实鱼眼用射线夹角和完整 Jacobian 判断，不直接把焦距替成某个常数。95% 三维联合置信椭球在高斯模型下满足

$$
(p-\hat p)^\top\Sigma_p^{-1}(p-\hat p)\le \chi^2_{3,0.95}\approx7.815.
$$

其最长半轴为 $\sqrt{7.815\lambda_{\max}(\Sigma_p)}$。这与逐轴 1.96 倍标准差或 MPJPE 都不同；若要承诺 5mm 内精度，需要独立验证覆盖率和偏差，而非仅凭椭球较小。

![深度退化与共同头姿误差](/Embodied-AI-Roadmap/diagrams/ego-hand-uncertainty-detail.svg)

## 5. 从局部手点到世界系腕部6DoF

统一列向量、米、弧度。令头系点 $q_H$，世界点 $p_W=R_{WH}q_H+t_{WH}$。定义头姿误差为世界轴上的平移增量 $\delta t$ 与左乘小旋转 $\delta\theta$（只旋转 R，不连同 t 左乘）；一阶有

$$
\delta p_W=R_{WH}\delta q_H+\delta t-[R_{WH}q_H]_\times\delta\theta.
$$

设 $G=[I,-[R_{WH}q_H]_\times]$，若局部手点与头姿独立，

$$
\Sigma_W=R_{WH}\Sigma_H R_{WH}^\top+G\Sigma_{\rm head}G^\top.
$$

若由共享相机观测产生相关性，还要加上交叉项 $R_{WH}\Sigma_{q,h}G^\top$ 及其转置。不要把同一头姿的共同误差当成独立多路误差除以相机数量。时间偏移的首阶贡献为 $\dot p_W\dot p_W^\top\sigma_t^2$，其中速度含手与相机运动；时间偏差是固定系统误差时要校准而非只扩方差。

腕部方向可由腕点、食指和小指 MCP 构造掌面坐标系（左右手使用明确的固定定义），也可用 MANO 全局旋转。前者在掌面退化、关节遮挡时方向不可靠；后者的网络姿态亦非直接测量。设腕点为 $w$、两 MCP 为 $a,b$，方向基可用 $x=\operatorname{normalize}(a-b)$、$y=\operatorname{normalize}((I-xx^\top)((a+b)/2-w))$、$z=x\times y$。手侧固定后检查右手坐标系与连续性。对关节协方差（含跨关节相关项）通过数值 Jacobian 或 Monte Carlo 传播至 6×6 局部位姿协方差；旋转残差在同一切空间中用 SO(3) 对数，不直接对四元数四个分量做平均或欧式协方差。应分别报告平移 mm、旋转 deg、二者相关项及坐标扰动约定。当前脚本只验证点协方差及头姿传播，未实现掌面6DoF协方差求解。

## 6. 数据输出：区分观测、推断、拒绝

| 字段 | 约定 |
| --- | --- |
| source_frame_ids / exposure_ns | 每相机源帧，真实曝光；重复帧不算新视角 |
| wearer_id / hand_side / joint_id | 先关联再融合 |
| joint_uv_cov_px2 / score / visible | 每视角每关节 2×2 协方差、原始 score、可见性分开 |
| point_world_m / cov_world_m2 | 3D 坐标及 3×3 对称半正定矩阵 |
| wrist_pose / wrist_cov | 位姿及 6×6 协方差，注明顺序、坐标、扰动约定 |
| inlier_camera_ids / max_parallax_deg / reproj | 保留所有残差、视差、拒绝原因 |
| source_type / valid / is_imputed | measured、predicted、imputed、invalid 分开；无效不训练绝对动作 |
| calibration_revision / model_revision | 版本化，回读必须追溯同一源帧 |

如果所有相机不可见，MANO 或时序模型只能给出预测，不能标为独立观测；若有效视角很少或误差上界过大，输出拒绝原因而非沿用前帧当真值。下游训练可用有效掩码及有上限的权重，但不能仅删除难例后宣称全帧精度改善。

## 7. 可执行对照与局限

[独立 NumPy CPU 脚本](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/ego_uncertainty_cpu.py)：

~~~bash
python -m pip install numpy
python examples/ego_uncertainty_cpu.py
~~~

已在本地执行，六项合成验证通过。相机平行、焦距600px、点距0.65m；无外参噪声。Monte Carlo 使用固定种子42，2000次独立像素高斯噪声。不是论文实测。

| 对照 | 结果 |
| --- | --- |
| 无噪声四目 | 三维误差小于 1e-10 m |
| 一路错误70、-45px，仍给同样1px标准差 | 等权射线解误差55.68mm；三内点一致性排除错误相机 |
| 基线180mm→18mm，像素标准差1px | 深度标准差5.53→55.32mm |
| 2000次独立高斯噪声 | 95%椭球经验覆盖率95.1% |
| 头姿2mm平移标准差、0.01rad旋转标准差、点臂长0.4m | 指定方向共同误差标准差4.47mm |
| 只有两路观测、要求三内点 | 拒绝，不能声称有第三视角验证 |

真实同协议实验应固定相机、帧、GT、检测器和身份关联，比较等权、score 加权、校准方差、鲁棒融合、鲁棒加共享头姿五组。对 2/3/4 目、弱视差、手侧交换、共同遮挡、错时 0/5/10ms、标定扰动分别出表。记录全帧5mm达标率、有效率、条件误差、95%椭球覆盖率、腕旋转误差、重关联率、每帧耗时。验证集和测试集按佩戴者及采集 session 隔离；不要在测试集拟合方差。输出 risk-coverage 曲线，检查拒绝阈值是否过度偏向简单样本。

工业价值是让 EGO 三维标签可审计并支持下游 VLA 的有效性掩码，不是保证所有手部动作可达到5mm。接下来可做掌面方向不确定性、全遮挡时序预测和重定向动作质量的闭环验证。
