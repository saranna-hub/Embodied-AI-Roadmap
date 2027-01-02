---
title: 03 感知与重建
sidebar:
  order: 1
---

本章专门回答人类操作视频中的“**谁在动、在哪里、以什么相机/世界坐标运动、标注能否用于训练**”。从二维检测到三维手形，从相机系到世界系，中间有多次不可省略的标定与可观测性判断。

## 多目 EGO 实操

先看 [头戴定位与四目复现](./ego-head-tracking/)，再看 [双手身份与三维重建](./ego-hands/)。用 [转头误差实验](./ego-wrist-lab/) 判断漂移是否可能来自时钟。最后进入 [灵巧手重定向](/Embodied-AI-Roadmap/04-human-to-robot/ego-retargeting/)。

## 推荐学习顺序

1. [HaMeR：Transformer + MANO 的单目三维手部重建](./hamer/)：理解形状、姿态、弱/透视相机与 2D→3D 不适定性。
2. [HaWoR：跨时序恢复世界空间手部运动](./hawor/)：理解相机运动、手部运动先验与缺失帧处理边界。
3. **[EgoHand 2026 源码级教程：DINOv3 + SOMA-25，2D/3D 两分支、相机几何、SLAM 与质检](./egohand-dinov3-soma-camera-qc/)**：从官方 NVIDIA IsaacCapture 推理入口与 NPZ 字段出发，推导焦距与深度关系、2D 关节约束的侧向平移求解，附两张原创技术图和 CPU 几何/帧 ID 负例。
4. **[EgoForce：FARM 前臂约束、HALO 和多相机 Ray Space Solver](./egoforce-forearm-ray-solver-source-guide/)**：2026-11-19 源码级数学推导、可观测性与工业 EGO 质检，附两张架构图及 CPU 正反例。
5. [MINT](./mint/)：补充手部结构与时序技术，重点对照输入和监督条件。

**工程延伸**：学习 [EGO/UMI 时空标定](../02-data-engineering/ego-umi-spatiotemporal-calibration/) 后，再读 [MCAP → LeRobot v3 的时序与动作合同](../02-data-engineering/mcap-lerobot-v3-temporal-action-contract/)；3D 手重建不等于机器人动作监督，也不自动获得真实接触力。

> **2026-11-12 更新**：EgoHand 论文与官方代码已核对；此站新增合成 CPU 验证，尚未执行官方 GPU 模型推理、精度复测或真机验证。

**2026-12-25｜[HOT3D 双手身份、掩码与评测](/Embodied-AI-Roadmap/03-perception/hot3d-hand-identity-mask-evaluation/)**：按手、视角、时码解析姿态与 mask，区分可见和可用，补充腕部6DoF、覆盖率、左右手交换和短时失败的同协议验证。独立 CPU 合成测试通过，真实数据与 GPU 复测待做。


**2026-12-26｜[EgoPressure：多视角 MANO 与接触压力标注](./egopressure-contact-mano-multiview/)**：从 HaMeR/SAM 初始化、七路 RGB-D 几何约束、DIB-R 可微渲染、身份形状固定到 UV 压力映射；特别核查米/毫米、depth-to-color 注册及许可边界。未声称完成 GPU 复现。


**2026-12-27｜[EgoWrist 与 EgoHandBench：头戴+双腕多视角融合、逐关节视角注意力、VGGT-Ω世界系细化、接触顶点预测，以及统一手部评测协议。特别标注 EgoWrist 作者代码仍为 coming soon，EgoHandBench evaluator 可先行复现。](./egowrist-egohandbench-multiview-world-pose/)


## 2026-12-31｜多目手部鲁棒融合与置信度

[多视角手部鲁棒融合、3D协方差与腕部6DoF不确定性](/Embodied-AI-Roadmap/03-perception/ego-hand-robust-fusion-uncertainty/)：核查 Simon、Lee-Civera 与 Anipose 官方方法和接口；新增内点拒绝、视差退化、共享头姿误差传播、95%椭球校准、数据有效性合同及六类独立 CPU 合成验证。真实数据、原版 MATLAB、GPU 和腕部6DoF完整协方差实现尚未复现。


## 2027-01-01｜掌面坐标系与腕部6DoF协方差

[MANO 根参数、掌面帧和跨关节6D协方差](/Embodied-AI-Roadmap/03-perception/ego-palm-frame-mano-wrist-contract/)：构建左右手语义帧、拒绝几何退化、区分 MANO transl 与真实腕点，推导 9×9→6×6 协方差并讨论遮挡插值。独立 NumPy 六项合成测试通过（4000次采样，95%椭球实际覆盖约94.7%）；未执行原版 MANO、真实设备或时序插值验证。


## 2027-01-02｜SHaRe 双目度量手重建与因果时序细化

[SHaRe：显式深度、双眼表面锚点、MANO 时序修正与出画复位](/Embodied-AI-Roadmap/03-perception/share-stereo-causal-hand-refinement/)：核查 2026-12-30 论文和官方公开推理接口、非商业许可；补充世界系滤波负例、深度回退和前缀一致性。独立 NumPy 六项合成测试通过，未运行官方 GPU、权重或真实设备。
