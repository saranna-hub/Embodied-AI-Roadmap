---
title: "SHaRe：双目度量手重建、因果 MANO 时序细化与出画复位"
description: "从显式深度接口到双眼表面点细化、时序门控和世界系轨迹验证"
sidebar:
  order: 29
---

> 2027-01-02 查证：[论文 v1（2026-12-30）](https://arxiv.org/html/2612.49221v1)、[项目页](https://depthcore-intelligence.github.io/SHaRe/)、[官方仓库](https://github.com/DepthCore-Intelligence/SHaRe)、[旋转误差状态参考](https://arxiv.org/abs/1711.02508)。官方代码与权重提供非商业研究/教育/评测许可，工业商业使用需另行获许可。本站只运行独立合成验证，未运行原版网络、GPU 或真实数据。

## 1. 课程定位与数据流

上一课已经从三维掌部点恢复腕部旋转和协方差。本课把新发表的 SHaRe 与已有的鱼眼射线、置信融合和掌面帧连起来：首先识别当前图像的几何信息，再让时间模型有条件地修正每帧输出。不要让一段历史轨迹在重新检测到另一只手时继续传播。

![独立重绘的空间与时序架构](/Embodied-AI-Roadmap/diagrams/share-hand-system.svg)

论文 §3 的三个处理层次为：全图语义和度量几何编码、双眼局部三维锚点细化、轻量因果姿态修正。保留前臂视觉线索有助于区分佩戴者与其他人。此处提出的世界系质量合同是工程扩展，而不是作者已经实现的全球 SLAM。

| 层 | 输入 | 应检查的输出 |
| --- | --- | --- |
| 同步及校正 | 两路 RGB、曝光、内外参 | 同帧对应、校正后的 K 与基线 |
| 几何/视觉 | 校正图、视差、相机射线 | 深度有效性、手侧和存在性 |
| 空间细化 | 手形参数、骨点、表面锚点 | 度量关节与网格 |
| 时序细化 | 当前姿态及过去状态 | 修正后姿态、时间及身份门控 |
| 世界系导出 | 真实曝光、头部 VIO、手部结果 | 腕位姿、轨迹有效性、来源 |

## 2. 为什么显式深度接口有价值？

对平行校正双目，设视差为 $d=u_L-u_R$，由针孔方程相减得

$$
d=f_x B/Z+c_{x,L}-c_{x,R},\qquad
Z=f_x B/(d+c_{x,R}-c_{x,L}).
$$

这是校正后坐标系的公式，不能将原始鱼眼像素代入。实现应显式检查 $B>0$、分母为正、有效视差及左右图曝光差。把负视差钳到极小正数不意味着测量可靠。改变图像尺寸时同时缩放焦距、主点与视差。

数值例：$f_x=600$ px，$B=0.065$ m，$d=62$ px，主点差为 3 px，真实深度 0.6 m。遗漏主点差会产生约 29.03 mm 偏差。深度对视差的一阶敏感度为

$$
|\partial Z/\partial d|=Z^2/(f_x B).
$$

在 0.6 m 处约 9.23 mm/px，说明亚像素精度与测量有效性比简单提高 FPS 更重要。此误差只涉及深度，不包含手形、标定和曝光误差。

论文用明确的度量几何张量替代与某个视差网络强绑定的中间特征，因此可替换深度估计器。工程上可为 depth adapter 定义 depth_m、valid_mask、rectified_intrinsics、source_frame_id、backend_version、rectification_revision；不能把无效值直接当零距离。

## 3. 表面到骨骼：深度融合和双视角细化

深度设备看见皮肤或手套，不直接测量腕关节中心。以 $z_g=z_s+\delta$ 表示由表面估计修正得到的腕深度。独立无偏高斯模型下，最小方差线性估计的几何权重为

$$
w_g=\frac{\sigma_m^2}{\sigma_m^2+\sigma_g^2},\quad
z=(1-w_g)z_m+w_gz_g.
$$

这也解释论文 Eq.3 的加权形式，实际论文通过学习的尺度估计加有效性掩码，并采用 Laplace NLL；不可直接把网络尺度当作独立高斯协方差。存在共享标定误差或两路估计相关时，简单逆方差融合不再最优。若深度缺失，应先走分支返回单目结果，避免 0×NaN 污染数值。

以左相机为坐标基准，任意锚点 $p_L$ 在右图的投影是

$$
p_R=T_{R\leftarrow L}p_L,\quad u_R=\pi_R(p_R).
$$

SHaRe §3.3 使用 21 骨点和 64 表面点进行双视角采样。概念上，用相应投影附近的局部图像特征和可用深度残差来修正初始手模型。骨点不应该被硬约束到外表面；遮挡时前景物体深度也不是该骨点或皮肤的深度。区分 visibility 与 validity，分别测试左右图缺失、反光和手套厚度。稀疏双目为单独训练的变体，不是任意关闭稠密模型深度开关便能保证论文精度。

## 4. 因果时序修正与旋转空间

论文 §3.4 冻结空间网络，仅训练约 0.14M 参数的时序 MLP；历史姿态、间隔和不确定性决定增益。当前测量为 $p_t$、上次输出为 $\bar p_{t-1}$、常速外推为 $\hat p_t$。把 Eq.5 重写为

$$
\bar p_t=p_t+a(\bar p_{t-1}-p_t)+b(\hat p_t-\bar p_{t-1}).
$$

第一项是平滑，第二项补偿运动趋势；两者都依赖身份和真实时间间隔。普通 EMA 在匀速段会滞后；常速预测在急停和反向时会过冲。

旋转不应直接对欧拉角平均。例如 179° 和 -179° 相邻，而标量平均却得到 0°。独立实现可用李群更新

$$
\bar R_t=R_t\operatorname{Exp}\big(a\operatorname{Log}(R_t^\top \bar R_{t-1})\big).
$$

这不是论文网络：论文使用 6D 旋转残差和映射回 SO(3)。本课 CPU 例子以旋转矩阵前两列表示 6D，残差插值后用 Gram–Schmidt 归一化；须保证两列非退化及 det=+1，精确半圈时需处理分支或退化。

完整误差状态滤波可选状态 $x=(p,v,R,\omega)$，在局部切空间维护误差 $(\delta p,\delta v,\delta\theta,\delta\omega)$；模型预测 $p^-=p+v\Delta t$、$R^-=R\operatorname{Exp}(\omega\Delta t)$，用测量残差 $r_R=\operatorname{Log}((R^-)^\top R_{\rm meas})^\vee$ 更新。协方差需与右扰动约定一致，融合前转换上一课世界轴误差；完整 ESKF 的 Jacobian、噪声离散化和重置仍需实现。本课不宣称实现了 ESKF。

![因果门控和重新入画](/Embodied-AI-Roadmap/diagrams/share-hand-detail.svg)

作者规定仅在上一帧检测到同侧手且时间差处于 (0,80ms] 的情况下启动细化。本站另建议 episode、track_id、佩戴者、时间单调性及 calibration_revision 一致，并记录 reset_reason；首次检测、失锁后重新检测或跨段均输出当前空间结果，不强行连接。短时遮挡预测另设分支、协方差增大，输出 predicted 标签而非实测；超出阈值停止输出有效训练动作。论文门限不是设备通用标准。

## 5. 世界系输出：不要把头动滤成手动

模型公开输出在左相机系，而世界坐标需要外部位姿：

$$
p_W(t)=R_{WL}(t)p_L(t)+t_{WL}(t),\qquad
R_{WP}(t)=R_{WL}(t)R_{LP}(t).
$$

若静止手的相机在两帧之间平移 40mm，先做相机系 EMA（历史权重 0.25）再转世界系，会造成 10mm 的假位移。应比较世界系滤波与相机系滤波；世界系失锁时不得继续产生可信标签。如果原始图经过虚拟相机旋转或 stereo rectification，应先恢复物理相机帧，再使用头部外参。

对于在线方案，前缀一致性是最低要求：截断视频到任意时刻，过去输出不得因未来帧加入而改变。离线平滑可使用未来观测，但必须保存不同版本与 source_type，不可混为在线可用。

## 6. 官方运行入口和数据合同

官方 [README](https://github.com/DepthCore-Intelligence/SHaRe) 提供 Python 3.11+、PyTorch 2.4+、DINOv3、可选 StereoViT 的安装入口；MANO 左右模型另行取得许可并放入 assets/mano。先固定代码 SHA、权重 revision 和许可证，再根据官方安装说明运行。示例（来自公开 CLI 参数说明，未执行）：

~~~bash
python scripts/infer_video.py --ckpt checkpoints/dense \
  --left-video left.mp4 --right-video right.mp4 --calib calib.json \
  --rectify-stereo --out-npz hands.npz --out-video overlay.mp4
~~~

输入校准 JSON 使用 K_l、K_r、T_r2l，位移为米；官方要求同步且已去畸变的视频。若已完成双目校正，应核实是否需要再次 rectification，避免重复变换。公共 NPZ 接口按左、右手排列，joints_op21 为 N×2×21×3，verts 为 N×2×778×3，score 与 valid 为 N×2。不能从存在概率推导逐点协方差，也不要假定 API 直接返回腕部旋转或世界轨迹。需额外按前课掌面定义估计 R，回读源帧和坐标变换。

实际输出建议保留 frame_id、timestamp_ns、episode、wearer_id、hand_side、track_id、K_revision、head_pose_valid、observed、source_type、reset_reason、position_m、rotation、covariance 及 mask。重定向后动作标签需要独立可行性验证。

## 7. 同协议实验与可运行验证

作者报告五个数据集等权平均的相机系绝对关节误差：稠密双目 13.51 mm，单目 20.70 mm，稀疏双目 14.13 mm；文中还报告时序细化抖动下降 24.4%。这些是作者模型、数据和评测口径下的数字，不是本地实测，亦不是腕部世界系绝对误差。报告检测 F1、漏检惩罚、绝对和腕对齐误差时，应采用完全相同的可见性口径。

[独立 CPU 验证脚本](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/share_temporal_cpu.py)

~~~bash
python -m pip install numpy
python examples/share_temporal_cpu.py
~~~

六项合成测试：主点差、深度置信回退、角度跨界、缺失/身份/长间隔复位、前缀一致性、相机运动负例。无真实权重及网络前向。

下一步固定 HOT3D 或 SHOW3D 的同一段连续数据、同步帧、标定和空间模型，对照无滤波、EMA、常速 Kalman、原版 SHaRe 时序模块四组，再对照相机系/世界系过滤。分层报告正常运动、快速反向、静止手转头、出画和再入画、双手交叉；指标包括绝对腕误差、旋转测地距离、真实观测覆盖率、错误身份率、速度和加速度误差、相位滞后、过冲、每帧计算耗时。每组必须保存未匹配手和无效帧，而非只选择最好看的视频。

限制：合成脚本只验证几何接口和简单固定增益因果规则，不复现学习增益、网络精度、许可证授权或完整误差状态滤波。
