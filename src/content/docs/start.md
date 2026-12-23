---
title: 阅读指南
sidebar:
  order: 1
---

处理第一视角视频可以直接进入 [EGO 数据处理与手部位姿](/Embodied-AI-Roadmap/ego/)。想系统学习机器人操作，按下面五阶段推进。每阶段用一项可检查的结果决定是否继续。

| 阶段 | 学习入口 | 练习与完成标准 |
| --- | --- | --- |
| 1 · 基础与工具 | [张量和训练](/Embodied-AI-Roadmap/00-prerequisites/tensors-training/) · [运动学](/Embodied-AI-Roadmap/00-prerequisites/robot-kinematics-deep/) | 用 Python 写出刚体变换及其逆，验证一组点能往返，记录环境和版本。 |
| 2 · 感知与表征 | [视觉编码器](/Embodied-AI-Roadmap/00-prerequisites/vision-encoder-deep/) · [世界系双手](/Embodied-AI-Roadmap/03-perception/ego-hands/) | 在图像上回投关节，指出深度不确定性、时差与遮挡带来的误差。 |
| 3 · 采集与治理 | [UMI](/Embodied-AI-Roadmap/02-data-engineering/umi/) · [EGO 数据处理](/Embodied-AI-Roadmap/02-data-engineering/ego-pipeline/) | 对齐相机、IMU、手和动作标签。抽查导出后能否追溯到原始帧。 |
| 4 · 策略与世界模型 | [ACT](/Embodied-AI-Roadmap/01-foundations/imitation/act/) · [Diffusion Policy](/Embodied-AI-Roadmap/01-foundations/imitation/diffusion-policy/) · [π 系列](/Embodied-AI-Roadmap/01-foundations/vla/pi-series-deep-guide/) · [Ego4WAM](/Embodied-AI-Roadmap/01-foundations/world-models/ego4wam/) | 选一组公开示范训练基线，解释输入输出和动作坐标，分开汇报训练损失与成功率。 |
| 5 · 仿真与评测 | [双臂取放和插接](/Embodied-AI-Roadmap/05-control/mobile-dual-arm/) · [仿真与评测](/Embodied-AI-Roadmap/06-simulation/) | 完成取放回放，保留失败轨迹，补采后用同一批初始条件回归。 |

## 论文怎么读

先写出任务假设、可用传感器和先验，再画出输入、模型与损失之间的关系。核对数据划分、对齐方式、误差和覆盖率。最后记录代码、权重、许可证和复现资源，设计一个能推翻自己判断的负对照。

[全部课程](/Embodied-AI-Roadmap/catalog/) · [技术地图](/Embodied-AI-Roadmap/taxonomy/) · [每日研究记录](/Embodied-AI-Roadmap/radar/) · [复现进度](/Embodied-AI-Roadmap/status/)
