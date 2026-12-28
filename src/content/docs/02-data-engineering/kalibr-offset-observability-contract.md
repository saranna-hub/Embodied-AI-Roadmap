---
title: "Kalibr 进阶：相机 IMU 时间外参可观性与世界系手腕漂移"
description: "连续时间标定、时差符号、运动退化、独立留出验证与 LeRobot 质量门"
sidebar:
  order: 25
---

> 2026-12-28｜对 [Kalibr 官方标定指南](https://github.com/ethz-asl/kalibr/wiki/Camera-IMU-calibration)、[YAML 规范](https://github.com/ethz-asl/kalibr/wiki/yaml-formats)、[IccSensors.py](https://github.com/ethz-asl/kalibr/blob/master/aslam_offline_calibration/kalibr/python/kalibr_imu_camera_calibration/IccSensors.py) 和 [OpenVINS](https://docs.openvins.com/gs-calibration.html) 的实现级深化。理论来源：Furgale 等，IROS 2013，Unified Temporal and Spatial Calibration for Multi-Sensor Systems。不是新发表论文；独立合成检查不代表原版或真实硬件复现。

## 1. 为什么标定收敛仍可能错误？

[时空标定入门](/Embodied-AI-Roadmap/02-data-engineering/ego-umi-spatiotemporal-calibration/) 和 [Aria 时钟合同](/Embodied-AI-Roadmap/02-data-engineering/aria-gen2-clock-exposure-world-contract/) 已覆盖操作与时间域。本课研究**时间偏差和旋转外参是否可以被独立识别**：均匀转头可能让两者互相抵消。训练数据中静止手随头转动而漂移，未必是手部网络的问题。

![Kalibr 标定和 EGO 数据质量门](/Embodied-AI-Roadmap/diagrams/kalibr-offset-system.svg)

## 2. 输入输出合同与方向

采用列向量，$T_{AB}$ 将 B 系坐标转换到 A 系。

| Kalibr 字段 | 含义 | 验收 |
| --- | --- | --- |
| T_cam_imu | IMU → camera | 使用逆矩阵得到 camera → IMU |
| T_cn_cnm1 | 前一相机 → 当前相机 | 四目链与独立外参闭合 |
| timeshift_cam_imu | 秒，相机时间加 shift 得 IMU 时间 | 防止反号与重复补偿 |
| camera_model / distortion_model | 投影与畸变模型 | 不把原始鱼眼当无畸变针孔 |

$$t_I=t_C+\Delta t.$$

$$T_{WC}(t_C)=T_{WI}(t_C+\Delta t)T_{CI}^{-1}.$$

每路相机独立保存时间偏移及标定版本。若设备时间已转换到 IMU 时钟，不得再应用同一个偏移；IMU 数据必须覆盖姿态查询两端，不把外推或跨断点查询当有效插值。逆变换为 $R^\top,-R^\top t$，不能只将平移取负。

## 3. 源码初始化与联合优化

官方 IccSensors.py 的 findTimeshiftCameraImuPrior 由标定板姿态拟合样条，求相机角速度，再与 IMU 角速度模长进行互相关，初始化时间偏移。刚体各坐标系角速度模长相同，但陀螺偏置、图像模糊、轨迹平滑和周期运动会改变相关峰。最终采用连续时间批量优化，而不是将相关峰直接视为最终标定结果。

教学简化目标（非原代码逐项损失）：

$$L(\Theta)=\sum_k\|u_k-\pi(T_{CI}T_{IW}(t_k+\Delta t)P_k)\|_{\Sigma_u^{-1}}^2+\sum_j\|\omega_j-\hat\omega(t_j)-b_g\|_{\Sigma_g^{-1}}^2+\sum_j\|a_j-\hat a(t_j)-b_a\|_{\Sigma_a^{-1}}^2.$$

其中轨迹控制点、时差、外参和偏置组成待优化量；具体参数与先验取决于配置。视觉投影使用各相机实际模型。角速度与加速度计比力分别为：

$$\hat\omega(t)=\operatorname{vee}(R_{WI}(t)^\top\dot R_{WI}(t)).$$

$$\hat a(t)=R_{WI}(t)^\top(\ddot p_{WI}(t)-g_W).$$

三轴旋转和非重复平移加速度有助于约束参数。仅绕单轴摇头不代表全部六自由度外参可观。

## 4. 二参数可观性反例

对固定轴的小角度残差线性化：

$$r_k\simeq\delta\phi+\omega_k\delta t.$$

$$J_k=[1,\omega_k],\quad\det(J^\top J)=N\sum_k\omega_k^2-(\sum_k\omega_k)^2=N^2\operatorname{Var}(\omega).$$

恒角速度时矩阵秩亏，角外参误差能被时间误差抵消；变速时这个简化系统有二维约束。静止或角速度模长恒定时，模长相关也缺少唯一峰。此二维反例不是完整 VIO 可观性证明。真实优化需消除 gauge、按参数量纲缩放后检查奇异值、协方差和跨序列重复性。

![恒速和变速角速度示意](/Embodied-AI-Roadmap/diagrams/kalibr-offset-detail.svg)

## 5. 官方复现与独立测试

准备 ROS bag、camchain YAML、IMU 噪声 YAML 及 Aprilgrid YAML。固定标定板，移动刚性相机-IMU 组合。官方推荐经验采样率相机 20Hz、IMU 200Hz（不是硬性要求）。短曝光、均匀照明、三轴激励；排查 IMU 批量发送引起的时间间隔异常。

~~~bash
git clone https://github.com/ethz-asl/kalibr.git
# 按官方 installation wiki 配置 ROS1 或 Docker
kalibr_calibrate_imu_camera --bag calib_train.bag \
  --cam camchain.yaml --imu imu.yaml --target aprilgrid.yaml
~~~

默认估计时差，使用 --no-time-calibration 做固定时差对照。保留 report PDF、results TXT、camchain-imucam YAML、原始 bag 哈希、设备参数、标定板尺寸与软件 commit。

| 同协议组 | 变量 | 检查 |
| --- | --- | --- |
| A | 静止 / 恒速单轴 | 相关峰不唯一、时差不稳定 |
| B | 变速单轴 | 时差初值稳定性 |
| C | 多轴旋转和平移 | 重复标定外参与时差 |
| D | 独立留出动态序列 | 固定 C 参数，检查回投、头姿和静止手漂移 |
| E | 人工反号、额外 5/10ms 偏差 | 质检能否拒绝负例 |

留出集不能同时用于优化和最终精度报告。使用独立动捕或已知工位标记评估绝对位姿和全帧覆盖率；按速度、遮挡、运动轴分桶报告。不能只挑选成功序列或用一个 reprojection RMS 代表所有精度。

## 6. 静止手为什么漂移 8mm？

理想平面匀速旋转中，姿态查询错 $\epsilon$ 秒，点距旋转中心 $r$，角速度 $\omega$，则

$$e=2r|\sin(\omega\epsilon/2)|\simeq r|\omega\epsilon|.$$

$r=0.4$ m、$\omega=2$ rad/s、$\epsilon=10$ ms 时约 8mm；尚未计算头部平移、手部网络、深度和外参误差。可为时间误差分配独立预算：

$$|\epsilon|\le \frac{e_{\rm budget}}{v_{\max}+r\omega_{\max}}.$$

这是工程一阶上界，并非统计置信区间；低运动时还需限制最大时间间隔和插值支持范围。真实头戴支架形变则会破坏静态外参假设。

## 7. 独立 CPU 验证

~~~bash
python3 examples/kalibr_observability_cpu.py
~~~

[标准库脚本](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/kalibr_observability_cpu.py) 扫描 -40 至 40ms 的合成时差候选：+13ms 真值恢复、反号失败、恒速残差平坦、二参数秩亏、8mm 静止手漂移、刚体逆变换回环。5组本地断言已通过。这里是无噪声教学 oracle，不是 Kalibr 标定算法的实现；实际原始 bag、GPU 与传感器验证未进行。

## 8. LeRobot 出口与错误追溯

原始 MCAP 中逐路保留纳秒整数 source_frame_id、raw_timestamp_ns、exposure_center_ns、imu_clock_timestamp_ns、clock_mapping_id、calib_id、pose_query_time_ns、pose_valid、time_error_bound_ns、world_frame_id。LeRobot 采样行与视频索引要能反查真实曝光；无支撑样本或失锁均应标 invalid，禁止零填充冒充有效姿态。训练时 mask 重复帧、跨断点动作，不让时间错误进入连续动作监督。

延伸：[EgoWrist 多视角世界系重建](/Embodied-AI-Roadmap/03-perception/egowrist-egohandbench-multiview-world-pose/) · [MCAP→LeRobot](/Embodied-AI-Roadmap/02-data-engineering/mcap-lerobot-v3-temporal-action-contract/)。
