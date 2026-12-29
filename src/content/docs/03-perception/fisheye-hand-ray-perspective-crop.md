---
title: "鱼眼双目手部重建：虚拟透视裁剪、射线三角化与误差门控"
description: "EGO 手部位姿进阶：鱼眼反投影、多相机基线、虚拟相机裁剪、弱视差与时间错配、可执行 CPU 几何反例"
sidebar:
  order: 19
---

> 2026-12-29。来源：[Perspective Crop Based Egocentric Hand Pose Estimation via Fisheye Stereo Vision（Eurographics 2025）](https://diglib.eg.org/items/6c60afff-7c68-49f6-9bc0-8591d8fb44d3)、[OpenCV 4.10 鱼眼模型](https://legacy-docs.opencv.org/4.10.0/db/d58/group__calib3d__fisheye.html)、[OpenCV 4.x 实现](https://github.com/opencv/opencv/blob/4.x/modules/calib3d/src/fisheye.cpp)、[边缘反投影问题记录 #26174](https://github.com/opencv/opencv/issues/26174)。论文公开摘要介绍两阶段 HandNet：先定位二维手点，三角化确定透视裁剪，再从去畸变裁剪图预测关键点。本课未获得论文全文与官方训练代码，以下几何推导、门控和测试为**独立教学实现**，不把它们冒充论文原版或实测精度。

## 1. 为什么不能直接把鱼眼图裁剪后送入针孔手部网络？

大视野鱼眼边缘保留了手的可见性，却改变了手指局部形状和投影角度。直接裁框、resize 或拼接会改变像素坐标，而不能自动消除非线性畸变。我们把网络观察与几何观测分离：原始鱼眼用来做定位和反投影，虚拟针孔相机用来形成局部正视图，然后把精细检测点映射回原始射线。不同视角只在同一曝光时刻、同一只手、同一关节上融合。

![鱼眼原图至手部世界轨迹](/Embodied-AI-Roadmap/diagrams/fisheye-hand-ray-system.svg)

## 2. 鱼眼模型与反投影

设相机坐标点为 $p=(x,y,z)$，在本课限定的前半球有效标定域中 $z>0$，且无 skew。令 $\rho=\sqrt{x^2+y^2}$，$\theta=\operatorname{atan2}(\rho,z)$：

$$
g(\theta)=\theta(1+k_1\theta^2+k_2\theta^4+k_3\theta^6+k_4\theta^8).
$$

$$
u=c_x+f_x g(\theta)x/\rho,\qquad v=c_y+f_y g(\theta)y/\rho.
$$

轴上点取极限 $(c_x,c_y)$。给定畸变像素，令 $a=(u-c_x)/f_x,b=(v-c_y)/f_y,r_d=\sqrt{a^2+b^2}$，反求 $g(\theta)=r_d$。若采用 Newton：

$$
g'(\theta)=1+3k_1\theta^2+5k_2\theta^4+7k_3\theta^6+9k_4\theta^8.
$$

须先验证标定有效域内单调性、根的范围和残差；本课在已知单调的合成域用二分避免 Newton 初值问题。归一化的三维 bearing 为：

$$
d_C=(a\sin\theta/r_d,\ b\sin\theta/r_d,\ \cos\theta)^\top.
$$

不要直接用 $K^{-1}[u,v,1]^\top$ 作为畸变像素的针孔射线。不同相机厂商的 KB、双球或统一相机模型不可混用；超出有效视场应拒绝。OpenCV 版本间边缘反投影行为可能不同，须锁定版本并做覆盖全视场的投影/反投影闭环，不能把 issue 中的历史问题当作所有版本都存在的缺陷。

## 3. 同一坐标系中的多视角射线

本文 $T_{WC_i}$ 将相机坐标转到世界。相机中心 $c_i=t_{WC_i}$，世界射线 $d_i=R_{WC_i}d_{C_i}$。每个关节最小化到射线的垂直距离：

$$
\min_p\sum_i w_i\|(I-d_i d_i^\top)(p-c_i)\|^2.
$$

因为 $d_i$ 是单位向量，投影矩阵 $M_i=I-d_id_i^\top$ 满足 $M_i^2=M_i$，正规方程为

$$
H=\sum_i w_iM_i,\quad b=\sum_i w_iM_ic_i,\quad Hp=b.
$$

两条近乎平行的射线导致 $H$ 病态，即便像素残差很小也不意味着深度准确。应检查有效视角数、夹角、矩阵最小特征值/条件数、正向深度和原始鱼眼回投误差。多视角可用鲁棒损失与迭代重加权，但必须先确认左右手身份；同一只手的不同手指也不是可互换的对应点。本课脚本采用等权最小二乘，未实现鲁棒估计。

![虚拟裁剪坐标和视差退化](/Embodied-AI-Roadmap/diagrams/fisheye-hand-ray-detail.svg)

## 4. 虚拟针孔相机：裁剪不只是 K 的更新

用第一阶段手部中心射线确定新的光轴，以稳定的竖直参考构造正交旋转 $R_{VC}$，把原相机射线转到虚拟相机 V。对目标 crop 的像素反向映射到原图采样：

$$
d_V\propto K_V^{-1}\tilde u_V,\qquad d_C=R_{VC}^\top d_V,\qquad u_C=\pi_{\rm fish}(d_C).
$$

用 bilinear remap 生成透视图及有效像素掩码。第二阶段网络的二维输出必须按相同的 $K_V,R_{VC}$ 还原为原相机射线，再跨视角融合。如果原相机有旋转，虚拟相机相对世界的方向为 $R_{WV}=R_{WC}R_{VC}^\top$。单纯对已去畸变针孔图仿射裁剪时才可以仅用 $K'=AK$。裁剪不能创造原相机看不到的手指信息。

## 5. 数据接口与网络训练

| 字段 | 形状/单位 | 审计要求 |
| --- | --- | --- |
| raw_uv | V×21×2，px | 原始鱼眼坐标，保存 camera_id |
| confidence / visible | V×21 | 预测置信度不等于真实可见性 |
| ray_camera | V×21×3 | 单位射线，非 XYZ 深度 |
| T_world_camera | V×4×4，m | 取真实曝光时刻的头姿 |
| K_virtual / R_VC | V×3×3 | 记录每个 crop 版本 |
| joints_world | 21×3，m | 只将有效三角化结果作为几何观测 |
| ray_count / min_angle / reproj | 21 | 保存视差和残差；失败输出 mask |
| timestamp_ns / identity | 每手每帧 | 原始源索引，不在拼接图上猜测时序 |

工程替代网络可将第一阶段热图作为粗定位，第二阶段在虚拟 crop 中做 21 关节热图预测，结合原图可见性监督。训练目标可以是有效关节的 heatmap loss、三维监督和多目回投损失；这是设计建议，不是论文给出的损失配方。用相同虚拟相机生成训练/推理裁剪，记录随机增强、分辨率和 crop 失败帧。无三维标签的片段不应伪造真值参与绝对位置监督。

## 6. 可运行几何验证

[独立 Python 脚本](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/fisheye_hand_ray_cpu.py)，依赖 NumPy，无需 GPU：

~~~bash
python -m pip install numpy
python examples/fisheye_hand_ray_cpu.py
~~~

本地已执行，五类测试全部通过。合成双目基线 120 mm、点在 (0.24,0.09,0.42) m；前半球标定参数为脚本中的人工值。

| 对照 | 合成结果 |
| --- | --- |
| 正确鱼眼反投影 | 回投误差小于 1e-8 px、三角化误差小于 1e-9 m |
| 错用针孔反投影 | 123.62 mm 三维误差 |
| 缺少视角或平行射线 | 拒绝输出 |
| 虚拟相机旋转后反变换 | 单位射线闭环误差小于 1e-10 |
| 第二视角的点横向移动 10 mm | 47.63 mm 三维误差 |

这些数字只是给定合成参数下的反例，不是论文的 MPJPE，也不代表任何设备的精度。最后一例说明错时的深度误差可能远大于物体移动距离。

## 7. 工位实验：固定协议，逐项替换

| 实验 | 对照因素 | 指标 |
| --- | --- | --- |
| A | raw crop / 全图去畸变 / 局部虚拟相机 | 2D误差、边缘召回、有效视角率 |
| B | 单目模型 / 正确射线双目 / 多目融合 | 绝对腕 MPJPE、21 点 MPJPE、覆盖率 |
| C | 中心/边缘、远近、基线变化 | 射线角度、深度误差、条件数 |
| D | 人工错时 0/5/10/20ms、静止手转头 | 世界系漂移、有效帧比例 |
| E | 双手交叉、完全出画、手套遮挡 | ID switch、重关联、拒绝率 |

用同一原始数据、同一真值、同一时间戳和分母；以独立固定相机/动捕参考测绝对手腕，而非用被评算法作为真值。几何置信度、手形误差和世界系腕位姿分别报告。训练前保留原图、crop 变换、标定版本、mask 和失败原因；在 LeRobot 回读时确认相同行号能重建同一个原始像素及射线。

## 8. 与现有课程衔接

先完成 [Kalibr 时间外参可观性](/Embodied-AI-Roadmap/02-data-engineering/kalibr-offset-observability-contract/)，再做本课鱼眼射线与视差实验；多目网络对照 [POEM-v2](/Embodied-AI-Roadmap/03-perception/poem-v2-multiview-hand-source-debug/) 和 [EgoWrist](/Embodied-AI-Roadmap/03-perception/egowrist-egohandbench-multiview-world-pose/)。本课未执行原论文训练、真实鱼眼、GPU 或动捕实验。
