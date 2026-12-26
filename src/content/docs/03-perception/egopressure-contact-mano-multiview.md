---
title: "EgoPressure：从多视角 MANO 优化到手物接触标签"
description: "EGO手部位姿课程：多相机RGB-D、MANO可微渲染优化、压力UV映射、接触有效性与工业复现"
sidebar:
  order: 19
---
> 研究日期：2026-12-26。来源：[CVPR 2025论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_EgoPressure_A_Dataset_for_Hand_Pressure_and_Pose_Estimation_in_Egocentric_Vision_paper.pdf)、[项目页](https://siplab.org/projects/EgoPressure)、[官方代码](https://github.com/eth-siplab/EgoPressure)、[数据说明](https://huggingface.co/datasets/eth-siplab/EgoPressure)。数据许可 CC BY-NC-SA 4.0，MANO衍生标注另受MANO许可约束；商业使用前需单独审查。本文是源码/论文方法解读，不声称已完成GPU复现。

# 1. 为什么接触标签重要？
EGO手部位姿最终服务抓取、装配、插接与工具使用。关节估计准确，不等于知道哪个指尖接触哪个物体，也不等于知道接触压力。EgoPressure把头戴视角、七路固定RGB-D、压力触控板和MANO手网格放进同一标注体系。

数据包含21名参与者、约5小时、每人64种交互序列、平均约420帧/序列；8路RGB-D（头戴1路、固定7路）和触控压力。它不是自由空间全场景双手数据集：固定机位和压力板构成标签优势，也构成泛化边界。

# 2. 标注系统架构
$$
7\ static\ RGB-D+ego\ RGB-D+pressure
\to initial\ pose/mask
\to multi-view\ MANO\ fitting
\to mesh/UV\ pressure/contact.
$$
1. **初始化**：HaMeR单帧估计提供MANO初值；SAM根据检测框/投影根点产生手部mask。
2. **几何约束**：七路固定相机已标定，MANO mesh投影到各相机，比较轮廓与可见表面。
3. **可微渲染优化**：DIB-R将网格渲染到多视角图像，联合优化姿态、平移和形状，减少单目尺度/平移歧义。
4. **压力映射**：把触控板压力投影到虚拟正交视角，并映射为MANO UV纹理；接触顶点需与触控平面一致。

# 3. MANO参数与坐标链
$$
\mathcal{M}(\theta,\beta)=LBS(T(\beta,\theta),J(\beta),\theta),
$$
其中θ是全局手腕姿态与手指关节姿态，β是身份相关手型参数。模型输出约778个网格顶点和21个关节点（需遵循数据工具约定）。相机i投影：
$$
\hat u_{ij}=\pi(K_iT_{C_iW}X_j(\theta,\beta,t)).
$$
图像已去畸变为针孔模型时，π才使用对应内参；鱼眼原图不能直接套针孔K。裁剪图坐标变换A作用后，内参同步更新K'=AK。

**单位陷阱：** EgoPressure的MANO顶点与EGO位姿用米；固定相机ModelViewMatrix外参用毫米；深度图属于各自depth sensor frame，并不天然与彩色图像像素对齐。先调用官方工具 register_depth_to_color()。压力板世界原点在触控板表面，平面为z=0，尺寸约240×137.5mm。

# 4. 优化目标
以下是用于解释优化结构的工程化表达，不冒充论文逐项损失的原样实现：
$$
L=\lambda_sL_{sil}+\lambda_kL_{kp}+\lambda_dL_{depth}+\lambda_rL_{prior}+\lambda_cL_{contact}.
$$
- 轮廓项：渲染mask与分割mask的重合度。
- 关键点项：可见2D关键点重投影残差。
- 深度项：渲染网格深度与注册RGB-D比较，只在有效像素计算。
- 先验项：MANO姿态与形状正则，防止多视角缺失时手指畸形。
- 接触项：接触顶点到触控平面距离及压力一致性。

采用分阶段优化：先固定身份形状β估计逐帧姿态和平移，再用专门张手标定序列优化β，冻结该参与者形状用于其他序列。若每帧都自由优化β，模型会用改变手型解释姿态或标定误差，造成时间抖动。

# 5. 压力信号与单位
原始Sensel压力网格为105×185 float32，另提供归一化224×224 UV压力图及min/max范围。原始counts转牛顿比例为counts / 1736，触点单元间距约1.25mm：
$$p_N=c_{raw}/1736.$$
归一化图像像素值不是牛顿。手网格UV压力贴图表达压力在手表面的分布；触控板压力图表达传感器表面载荷，两者通过几何映射关联，并非同一张图。

# 6. 迁移到工业EGO数据管线
| 数据层 | 保存字段 | 质量门禁 |
|---|---|---|
| 原始层 | ego/static RGB、depth、pressure、时间戳、设备ID | 时间戳单调、丢帧率、深度有效率 |
| 标定层 | K、T_CiW、畸变模型、depth-to-color映射 | 独立验证板重投影误差 |
| 手部层 | MANO θ/β/t、vertices、joints、mask | 多视角重投影、可见顶点比例 |
| 接触层 | contact vertices、UV pressure、surface pressure | 接触平面残差、压力总量一致性 |
| 可信度层 | valid_mask、visibility、source_method、is_imputed | 缺失值不得伪装成零压力 |

工业场景没有压力板时，可用接触传感器、腕部F/T、夹爪电流、物体运动和视觉接触候选构建弱标签；必须把measured、inferred、imputed分开。视觉接触分类不应写成真实牛顿值。

# 7. 复现流程与失败排查
官方入口：
~~~bash
git clone https://github.com/eth-siplab/EgoPressure.git
cd EgoPressure
~~~
按官方README安装依赖并下载获准使用的数据。先选一个participant/sequence：
1. 解码ego与七路静态RGB-D，核对timestamp与frame count。
2. 可视化同一时刻八路图像和触控压力图。
3. 运行 register_depth_to_color()，叠加RGB与深度边缘。
4. 载入MANO标注，检查单位、左右手、坐标轴和外参方向。
5. 网格投影到所有可见相机，输出重投影误差与可见顶点比例。
6. 最后再研究初始化、可微渲染和优化；输入几何错误时不要调loss权重。

| 症状 | 常见根因 | 快速验证 |
|---|---|---|
| 网格放大1000倍 | m/mm混用 | 打印手掌宽度，检查米级尺寸 |
| 深度轮廓错位 | depth未注册到color | 检查边缘叠加及depth外参 |
| 某些相机误差巨大 | T_CiW方向或索引错 | 已知3D点正反投影 |
| 手型每帧变化 | 每帧放开β | 固定身份形状重跑 |
| 压力位置镜像 | UV方向/手侧/坐标轴翻转 | 单个已知角点端到端映射 |
| 遮挡时错误网格高置信 | 可见性掩码未参与loss | 逐相机检查visible vertices |

# 8. 同协议实验
同一序列、相机、标定和人工抽检帧，对比A HaMeR单目初值；B 加七视角几何拟合；C 加深度约束；D 固定身份形状；E 加接触/压力约束。

报告wrist translation error、root-relative MPJPE、PA-MPJPE、mesh surface error、重投影误差、contact precision/recall、压力误差、有效帧覆盖率和每帧耗时。PA-MPJPE经过刚体对齐，不能替代腕部绝对平移误差。遮挡帧必须同时报告覆盖率，不能只统计成功输出的帧。

# 9. 局限与工业决策
EgoPressure依赖固定多机位、已知标定和专用压力板；真实工业双手交叉、工具遮挡、动态物体和移动相机仍需额外处理。建议将其作为标注算法与接触数据schema参考，在自采设备上先复现几何合同，再决定是否引入压力/力觉传感器。

下一课：EPIC-Contact/HOPformer双手—物体联合重建，研究接触对应关系如何帮助出画遮挡和对象身份追踪。
