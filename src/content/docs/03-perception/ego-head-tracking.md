---
title: "头戴定位 · 从双鱼眼 VIO 到四目和离线优化"
description: "用头部刚体轨迹恢复世界系手腕。覆盖 30 项算法与实现、29 天评测观察和四目复现步骤。"
sidebar:
  order: 3
---

手按住桌面时，相机系中的手腕会随转头移动。要在工位系消掉这部分运动，先明确头部轨迹的时间、尺度和输出原点。只把第一帧移到原点，无法消除后续漂移。

## 先恢复一条能解释的轨迹

1. **锁定输入。** 记录各路图像尺寸、曝光中心、IMU 采样间隔、轴序和单位。原始鱼眼用对应内参，已去畸变的针孔图配新内参。[LaMAria](https://lamaria.ethz.ch/slam_documentation) 的 VRS 与 ASL、ROS 包可以用来做这个对照。将视觉里程计和训练抽帧分开跑。
2. **验证两路再开全目。** [VINS-Fisheye](https://github.com/HKUST-Aerial-Robotics/VINS-Fisheye) 说明支持双鱼眼 VIO，示例中 `image_width` 指展开宽度。先复查自采图像的左右顺序、投影与时间差，再换 [D2SLAM](https://github.com/HKUST-Aerial-Robotics/D2SLAM) 的四路输入。关闭协同模块，在同一段录制和同一总特征预算下比较。多路图打包传输与几何拼接全景是两个步骤。
3. **查明在哪里没有输出。** 逐帧保存收到的图像计数、双目配对数、相邻帧间 IMU 数、各目跟踪内点数、初始化状态、优化器拒绝次数。若双目配对数为零，先查时钟和队列。若配对正常却反复初始化，查陀螺单位、重力模长、外参方向、运动激励和视差。若初始化完成后才中断，回放第一处异常前后的原图与残差。
4. **分离观测和先验。** 用固定标定、无地图的因果输出做基线，依次保存回环后、离线 BA、已测量标记地图约束的版本。对照 [Meta VIBA](https://github.com/facebookresearch/visual_inertial_bundle_adjustment) 的输入要求，准备初轨、标定、视觉观测和 IMU。离线优化需另测总耗时与可用帧数。

## 把参考点变换对

定义 $T_{AB}$ 将 B 系量变换到 A 系。若系统输出 IMU 位姿，头部参考点 H 的外参为 $T_{IH}$，则位置和旋转分别满足

$$
p_{WH}=p_{WI}+R_{WI}p_{IH}, \qquad R_{WH}=R_{WI}R_{IH}.
$$

把 8 cm 杠杆臂忘掉，绕垂直于它的轴转 90°，两帧间仅由参考点不一致引起的相对位移误差就有约 11.3 cm。把估计和参考先变换到同一物理点，再评估。若头戴设备发生滑移，固定外参描述的是设备，需补测相对头部的偏差。

在桌面布置多个已测量位姿的标记时，先固定同一个 W。标记 M 的检测若输出 $T_{CM}$，则 $T_{WC}=T_{WM}T_{CM}^{-1}$。切换可见标记时换用对应的地图坐标，保持世界系原点不动。单个近正视平面可能产生两个相近解，联合使用正深度、陀螺连续性和多标记一致性。留出独立参考，避免用参与优化的角点证明绝对精度。

## 先看同条件证据

[Atosek 附录表 8](https://arxiv.org/html/2612.15245v1) 的头部估计使用四目加 IMU 的 RootSLAM。下表沿用论文中两段真实头戴评测。位置给出 SE(3) 对齐 ATE，旋转在拟合偏航与平移后的房间系评估。它们与控制器相对头显的误差分开报告。

| 片段 | 位置 ATE | 旋转 P50 | 旋转 P95 |
| --- | ---: | ---: | ---: |
| Static Easy | 7.8 mm | 0.54° | 0.90° |
| Walk Easy | 148.1 mm | 0.90° | 2.02° |

两个片段都没有在此补算头部全帧覆盖率。静止段结果不能外推到移动过程。若验收工位 5 mm，必须固定空间标定并独立测量，禁止用每段最优拟合吸收全局误差。

[LaMAria 榜单](https://lamaria.ethz.ch/leaderboard) 的 2026-12-23 快照采用 Aria 头戴数据。下表各提交标为双目加 IMU。预处理、算力、地图与时延未完全公开。分数越高越好，R@5m 按稠密伪真值关键帧的位置误差小于 5 米计数，不能换算成毫米精度或旋转角。

| 方法 | 长程分数 | 长程 R@5m | 低光分数 | 低光 R@5m |
| --- | ---: | ---: | ---: | ---: |
| DCA-SLAM | 86.3 | 99.9% | 89.7 | 100% |
| CalibNeuralSLAM | 83.0 | 100% | 82.5 | 88.9% |
| Ariadne-S | 80.7 | 100% | 90.5 | 100% |
| FlexVIO | 79.2 | 100% | 85.4 | 99.5% |

长程和低光的领先者不同。按能否接入数据选首个复现实验，再按本机的误差和覆盖率选最终路线。以下为公开资料整理，未做本机精度复测。

## 30 项算法、评测与实现入口

### 先跑通输入和几何

| 资料 | 传感器或提交标签 | 代码状态 | 学习重点 |
| --- | --- | --- | --- |
| [OpenVINS](https://lamaria.ethz.ch/method_info.php?id=2) | 双鱼眼 + IMU | 公开代码 | 用公开双目输入排查初始化和 IMU 噪声 |
| [VINS-Fisheye](https://github.com/HKUST-Aerial-Robotics/VINS-Fisheye) | 双鱼眼 + IMU | 公开代码 | 双鱼眼，展开宽度和物理图像宽度分开 |
| [D2SLAM](https://github.com/HKUST-Aerial-Robotics/D2SLAM) | 四鱼眼 + IMU | 公开代码 | 先查四路打包次序，再比较单设备与协同模式 |
| [OKVIS2-X](https://github.com/ethz-mrl/OKVIS2-X) | 多目鱼眼 + IMU | 公开代码 | 多目因子图。定位赛获奖系统另有楼层图先验 |
| [OpenVIO](https://github.com/93won/openvio) | 单/双鱼眼或全景 + IMU | 公开代码 | 单路全景输入与多光心联合优化分开评价 |
| [OpenMAVIS](https://github.com/MAVIS-SLAM/OpenMAVIS) | 多目鱼眼 + IMU | 公开代码 | 多相机重实现，逐项核实缺失的预处理 |
| [VIO-SLAM（sriram-0311）](https://github.com/sriram-0311/VIO-SLAM) | 多相机 + 可选IMU | 公开代码 | EuRoC 关键帧结果，检查融合退化和批量回退 |
| [MultiCol-SLAM](https://github.com/urbste/MultiCol-SLAM) | 多鱼眼（纯视觉） | 公开代码 | 多中心相机几何、共同刚体和多目回环，纯视觉 |

### 离线优化及外部场景

| 资料 | 传感器或提交标签 | 代码状态 | 学习重点 |
| --- | --- | --- | --- |
| [Meta VIBA](https://github.com/facebookresearch/visual_inertial_bundle_adjustment) | Aria 头戴多相机 + IMU | 公开代码 | 离线优化，检查初轨、时间变化外参与多 IMU 支持 |
| [LaMAria VI 优化示例](https://github.com/cvg/lamaria) | Aria 头戴多相机 + IMU | 公开代码 | 从已有位姿、观测和关键帧运行离线优化 |
| [OpenVINS+Maplab](https://lamaria.ethz.ch/leaderboard) | 双鱼眼 + IMU | 公开代码 | 加入建图后端，对照单独的 OpenVINS |
| [ACDC-VSLAM](https://hilti-challenge.com/leaderboard-2026) | 双鱼眼 + IMU | 代码待核实 | 球面选点、点线与跨目回环。Hilti SLAM 赛 2410/2500 |
| [SPARO √VINS](https://sparolab.github.io/research/hilti_challenge/) | 双鱼眼 + IMU | 代码待核实 | 双目 EUCM 与尺度约束。工地 25 段平均 RMSE 10.9 cm，覆盖率 99.85% |
| [MFVINS](https://arxiv.org/abs/2609.08626) | 多目鱼眼 + IMU | 代码待核实 | 鱼眼边缘外点与深度约束的研究候选 |
| [OmniSVIn](https://omnisvin.github.io/) | 双鱼眼 + IMU | 代码待核实 | 对向鱼眼及延迟接纳路标。水下实验与头戴分开 |

### 真实眼镜与头显评测

| 资料 | 传感器或提交标签 | 代码状态 | 学习重点 |
| --- | --- | --- | --- |
| [RootSLAM（Atosek头部评测）](https://arxiv.org/html/2612.15245v1) | 四目头戴 + IMU | 代码待核实 | 完整头部旋转见上表，别混入控制器精度 |
| [Aria's SLAM](https://lamaria.ethz.ch/method_info.php?id=11) | 双鱼眼 + IMU | 闭源服务 | 参考轨迹初始化存在关联，榜单未报召回 |
| [visloc-rs](https://github.com/rsasaki0109/visloc-rs) | 双鱼眼 + IMU | 公开代码 | 区分前端、离线集成和额外传感器 |
| [Sinanju](https://lamaria.ethz.ch/method_info.php?id=63) | 双鱼眼 + IMU | 代码待核实 | 头戴长程 75.0，优先查匿名实现条件 |
| [dunkVIO](https://lamaria.ethz.ch/method_info.php?id=62) | 双鱼眼 + IMU | 代码待核实 | 检查因果跟踪与回环后轨迹分别用哪组输出 |
| [TemplateSLAM（原 PanVIO）](https://lamaria.ethz.ch/method_info.php?id=84) | 双鱼眼 + IMU | 代码待核实 | 同一提交改名，避免重复计数 |
| [Ariadne-S](https://lamaria.ethz.ch/method_info.php?id=82) | 双鱼眼 + IMU | 代码待核实 | 低光 R@5m 与控制点分数并列观察 |
| [SeVSLAM](https://lamaria.ethz.ch/method_info.php?id=87) | 双鱼眼 + IMU | 代码待核实 | 长程 75.4，另核输出类型与算力 |
| [OG-SLAM-G](https://lamaria.ethz.ch/method_info.php?id=88) | 双鱼眼 + IMU | 代码待核实 | 长程 67.9，R@5m 为 99.1% |
| [FlexVIO](https://lamaria.ethz.ch/method_info.php?id=50) | 双鱼眼 + IMU | 代码待核实 | 核查版本变化时同时保留场景召回 |
| [slopvib](https://lamaria.ethz.ch/method_info.php?id=89) | 双鱼眼 + IMU | 代码待核实 | 与同名增强版本分开，长程 66.7 |
| [slopvib+RGB+bridge](https://lamaria.ethz.ch/method_info.php?id=93) | 双鱼眼 + RGB + IMU + 气压计 + GPS | 代码待核实 | 额外 RGB 与气压计、GPS 桥接，独立分组 |
| [CalibNeuralSLAM](https://lamaria.ethz.ch/method_info.php?id=92) | 双鱼眼 + IMU | 代码待核实 | 双 A6000 的提交，嵌入式实时表现待测 |
| [dunk-sfm](https://lamaria.ethz.ch/method_info.php?id=98) | 双鱼眼 + IMU | 代码待核实 | 多场景 SfM 结果，时延和因果性待核实 |
| [DCA-SLAM](https://lamaria.ethz.ch/method_info.php?id=103) | 双鱼眼 + IMU | 代码待核实 | 长程表现见上表，提交细节有限 |

## 29 天的复现检查记录

按 2026 年核查日期排列。原始资料会更新，表中日期不代表论文发表时间。每一项均可作为复现前的检查题。

| 日期 | 检查题 | 参考 |
| --- | --- | --- |
| 11-25 | 分开看 Hilti 定位和 SLAM，楼层图是额外先验。 | [Hilti 获奖榜](https://hilti-challenge.com/leaderboard-2026) |
| 11-26 | 记录控制点分数、关键帧召回与旋转误差各自的分母。 | [数据格式与评测](https://lamaria.ethz.ch/slam_documentation) |
| 11-27 | 原生鱼眼与展开图分别配内参，保存视场和裁剪映射。 | [VINS-Fisheye 官方支持范围](https://github.com/HKUST-Aerial-Robotics/VINS-Fisheye) |
| 11-28 | 多图打包和全景投影分开。复查短轨迹漏配参考帧的计分。 | [召回修复 PR #25](https://github.com/cvg/lamaria/pull/25) |
| 11-29 | 比较偏航、刚体和相似变换对齐。 | [RPG对齐定义](https://github.com/uzh-rpg/rpg_trajectory_evaluation) |
| 11-30 | 同一时钟约定下测偏移正负号和初始化完成时间。 | [OpenVINS时钟与外参](https://docs.openvins.com/classov__msckf_1_1State.html) |
| 12-01 | 固定总特征数，检查展开宽度对耗时和边缘跟踪的影响。 | [鱼眼运行与参数](https://github.com/HKUST-Aerial-Robotics/VINS-Fisheye) |
| 12-02 | 分清噪声密度、随机游走和每样本噪声。 | [Kalibr噪声模型](https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model) |
| 12-03 | 用慢速探身检验静止更新是否误触发。 | [零速更新原理](https://docs.openvins.com/update-zerovelocity.html) |
| 12-04 | 先把设备、IMU 和动捕轨迹换算到同一刚体点。 | [参考坐标与伪真值](https://lamaria.ethz.ch/slam_documentation) |
| 12-05 | 保存因果输出与回环修正后的两条轨迹。 | [OKVIS2-X输出与模式](https://github.com/ethz-mrl/OKVIS2-X) |
| 12-06 | 检查标定板连接的共视图，用留出动作复核外参。 | [多相机共视条件](https://github.com/ethz-asl/kalibr/wiki/Multiple-camera-calibration) |
| 12-07 | 按图像半径统计像素与射线往返误差。 | [OpenVIO模型接口](https://github.com/93won/openvio/blob/master/doc/camera_models.md) |
| 12-08 | 多标记共享工位系，留出独立参考点。 | [AprilTag官方实现](https://github.com/AprilRobotics/apriltag) |
| 12-09 | 近平面单标记同时检查双解、正深度和时间连续性。 | [IPPE歧义与布局说明](https://github.com/tobycollins/IPPE) |
| 12-10 | 跨失跟桥接单列传感器和预测标记。 | [bridge实际输入](https://lamaria.ethz.ch/method_info.php?id=93) |
| 12-11 | 按静止和走动分别报告位置与旋转分位数。 | [Atosek正文与头部评测](https://arxiv.org/html/2612.15245v1) |
| 12-12 | 检查多路帧号缺口以及重实现省略的预处理。 | [帧同步检查工具](https://github.com/fpv-labs/ego-oscar/blob/main/radxa/README.md) |
| 12-13 | 标定重复性和绝对定位精度分别报告。 | [头戴MGC标定结果及限制](https://openmvis.com/benchmark/results/monado-mgc/) |
| 12-14 | 低光片段统计失败时长，保留缺失帧。 | [LaMAria榜单](https://lamaria.ethz.ch/leaderboard) |
| 12-15 | 重复运行集成同时报告计算成本及共同有效时间。 | [visloc-rs提交与五次集成说明](https://lamaria.ethz.ch/method_info.php?id=48) |
| 12-16 | 固定赛道与获奖榜快照，按相同序列集合对照。 | [Hilti官方获奖榜与评分口径](https://hilti-challenge.com/leaderboard-2026) |
| 12-17 | 双鱼眼 EUCM 示例先核实分支和覆盖率判据。 | [OpenVINS EUCM分支](https://github.com/Hilti-Research/open_vins) |
| 12-18 | 低视差片段测试延迟建立路标。 | [OmniSVIn原始摘要](https://arxiv.org/abs/2612.06509) |
| 12-19 | 提交前核实输出是 IMU 还是左相机位姿。 | [官方数据与提交格式](https://lamaria.ethz.ch/slam_documentation) |
| 12-20 | 融合退化时记录输入、初始化和后端拒绝原因。 | [VIO-SLAM作者仓库与公开对照](https://github.com/sriram-0311/VIO-SLAM) |
| 12-21 | 结构约束、标定细化与尺度变量逐次开启。 | [SPARO作者项目页](https://sparolab.github.io/research/hilti_challenge/) |
| 12-22 | 对照两版共同通过、仅一方通过、都失败四种状态。 | [召回修复讨论（旧资料复核）](https://github.com/cvg/lamaria/pull/25) |
| 12-23 | 在同一设备坐标下检查所有镜头的射线和杠杆臂。 | [MultiCol作者仓库](https://github.com/urbste/MultiCol-SLAM) |

[下一课 · EGO 手部位姿](/Embodied-AI-Roadmap/03-perception/ego-hands/) · [专题路线](/Embodied-AI-Roadmap/ego/)
