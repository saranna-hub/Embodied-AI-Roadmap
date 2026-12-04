---
title: "CamAct：从普通视频相机运动到异构动作联合训练"
description: "无操作视频的 SE(2) 伪动作、Depth Anything 3 外参契约、掩码 Flow Matching 与可复现实验"
sidebar:
  order: 36
---

> 核查日期 2026-12-04。[CamAct 原始摘要](https://arxiv.org/abs/2611.34257)，2026-11-25。原论文 HTML/PDF 本次不可访问；方法细节交叉参考[论文表格镜像](https://thelatestinai.com/papers/2611.34257)、[技术摘要](https://peasant98.github.io/digest/2611.34257/)及[全文评述](https://pith.science/paper/2611.34257)。作者专用代码、视频清单与权重未定位。本文的坐标构造、损失归一化和实验流程是独立教学实现，不冒充作者源码。官方基础组件见 [DA3 API 源码](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/src/depth_anything_3/api.py) 与 [StarVLA](https://github.com/starVLA/starVLA)。

## 1. 为什么没有手、没有操作也可能有价值？

EgoLAM 把头部运动当作学习手部动作时需要排除的混杂因素。CamAct 则提出一个不同的问题：如果头部运动本身构成**独立辅助任务**，是否能帮助视觉骨干学习场景几何和移动方向？这不是矛盾；目标变量不同。手的真实动作、摄像机自身运动、环境物体运动属于三种不同语义。

![两种数据源及共享模型](/Embodied-AI-Roadmap/diagrams/camact-system.svg)

无操作视频不提供抓取闭合、末端接触力或物体位姿控制真值。它能提供视觉变化与相机相对运动的对应关系。将这种信息作为额外监督，而不是伪造机器人的末端真值，是本讲的核心。

## 2. 数据契约与离线轨迹

定义 $T_{AB}$ 将 B 坐标中的点变到 A。DA3 的 API 将 extrinsics 定义为 world-to-camera。对于输入 N 张 RGB，输出深度、置信度（可选）、内外参（可能为空）；外参通常是 N×3×4，但文档示例和类型注释也出现 4×4，必须检查运行时形状。

$$
T_{CW}=\begin{bmatrix}R&t\\0&1\end{bmatrix},\quad T_{WC}=T_{CW}^{-1},\quad p_W=-R^\top t.
$$

平移列 t 不是相机中心。例：相机无旋转、世界中心在 x=2 时，外参平移为 -2，误当中心会反转运动。

对短片段先固定视频时间基准：保留原始 PTS、采样映射和 clip_id；用 DA3 多帧推理得到一组相互一致的位姿。不要把相邻但来自不同重建窗口的轨迹直接相减，因为原点、尺度和朝向可能不同。

$$
\Delta T_t=T_{WC_t}^{-1}T_{WC_{t+1}}.
$$

如果窗口有尺度漂移，应估计有充分重叠且非退化的 Sim(3) 对齐，或直接截断；单目输出不能自动视作毫米级真值。本文建议保存 scale_status、model_revision、frame_valid、reprojection_error 和 timestamp。

## 3. 平面伪动作：从 SE(3) 到 SE(2)

![局部前进、左移、航向与通道掩码](/Embodied-AI-Roadmap/diagrams/camact-detail.svg)

以下是教学坐标约定：世界平面法向 $n$ 为单位向量，DA3 光学坐标前方为正 z；投影当前相机前向到水平面得到单位方向 $f$，定义左向 $l=n\times f$。如果摄像头垂直朝下，投影范数趋近零，此时拒绝航向标签，而不是强行置零。

$$
P=I-nn^\top,\qquad f_t=\frac{P R_{WC_t}e_z}{\|P R_{WC_t}e_z\|},\quad l_t=n\times f_t.
$$

令 $d=p_{t+1}-p_t$，伪动作定义为：

$$
a^v_t=[f_t^\top d,\ l_t^\top d,\ \operatorname{atan2}(n^\top(f_t\times f_{t+1}), f_t^\top f_{t+1})].
$$

此处假定 n 已知且有向；不能默认 DA3 的 world y 是重力轴。可使用 IMU 重力、可信地面法向或离线对齐，缺少可靠参考时需标记不可用。论文的具体轴约定与平面拟合代码未核实。

示例：世界 XY 为水平、Z 朝上；当前朝向 +X，相机中心移动 (0.2,0.1,0)，朝向向左转 90°。伪标签是 (0.2,0.1,π/2)。同一轨迹施加共同世界刚体变换且同步变换 n 后，应产生相同标签。

若步长为 $\Delta t=0.1$ 秒，0.2 m 是位移，2 m/s 是速度；不能混用。对真实机器人 20 Hz、视频 10 Hz，应明确两类时间跨度，不要将序列索引直接视为同一物理时间。

## 4. 统一模型输出并非统一动作语义

以 LIBERO 7D 环境动作为例，前三维平移、后三维旋转、末位夹爪；精确编码以具体 dataset schema 为准。另加 3D 相机伪动作，教学联合动作宽度为 10，而非把相机 yaw 塞入机械臂 yaw。

$$
A^r\in\mathbb R^{H\times7},\quad A^v\in\mathbb R^{H\times3},\quad A\in\mathbb R^{H\times10}.
$$

机器人样本拼接 [机器人动作, 0]，视频样本拼接 [0, 相机动作]，另有同形状掩码。零仅占位，不代表观测到零动作。

| 来源 | 0–6 | 7–9 | 语言 |
|---|---|---|---|
| 真实示教 | 监督 | 忽略 | 任务指令 |
| 普通视频 | 忽略 | 监督 | 空指令 |

动作块到 episode 末端时，要额外对时间位置做 valid mask；例如 H=8、实际剩余 3 帧，则仅前三帧可监督。不同来源单独估计训练集分位数，常量通道单独处理，不从测试集或无效占位值计算统计量。

## 5. Masked Flow Matching 推导

用噪声到数据的时间约定（与部分 π 系列反向时间写法不同），取 $Z\sim\mathcal N(0,I)$ 和 $\tau\in[0,1]$：

$$
X_\tau=(1-\tau)Z+\tau A,\quad U=A-Z.
$$

网络根据图像、语言、状态等条件 c 预测向量场 $v_\theta(X_\tau,\tau,c)$。

$$
M_{bhd}=m^{source}_{bd}m^{time}_{bh}m^{quality}_{bhd}.
$$

教学实现先按有效元素归一化每个样本，再对非空样本平均：

$$
L_b=\frac{\sum_{h,d}M_{bhd}(v_{bhd}-U_{bhd})^2}{\sum_{h,d}M_{bhd}},\qquad
L=\frac{1}{|\mathcal B_+|}\sum_{b\in\mathcal B_+}L_b.
$$

空 mask 必须跳过并记录。否则直接对 H×10 求均值，会使有效 3D 视频样本和 7D 机器人样本的梯度权重因 padding 不同而改变。另一合法策略是按来源分别求均值再乘显式权重；必须记录论文实现与自己选用的归一化，不可默认两者等价。

对二值掩码，有

$$
\frac{\partial L_b}{\partial v_{bhd}}=\frac{2M_{bhd}(v_{bhd}-U_{bhd})}{\sum M_b}.
$$

无效输出的直接监督梯度为零，但**共享骨干仍会受到辅助任务更新**。也不保证无效输入不影响有效输出：动作头注意力可跨维传播，填充值或噪声可能影响预测。建议做占位值敏感性实验，在训练与推理使用一致的无效通道条件约定，避免泄漏来源之外的未来信息。

推理从噪声出发做 L 步积分：

$$
X_{k+1}=X_k+L^{-1}v_\theta(X_k,k/L,c),\quad a_{exec}=\operatorname{denorm}_r(X_L[:,0:7]).
$$

相机通道绝不能进入机械臂执行接口。上述时间约定是独立推导，不宣称与 CamAct 实际训练 scheduler 一致。

## 6. 基础源码落点与实现步骤

[StarVLA 官方架构](https://starvla.github.io/)提供共同的 forward 与 predict_action 接口。其 GR00T 变体以 VLM 最后一层隐藏状态供 DiT 跨注意，π 变体逐层对接；[官方指南](https://github.com/starVLA/starVLA/blob/starVLA_dev/docs/starVLA_guideline.md)的 LIBERO 配置示例为 QwenGR00T、action_dim=7、action_horizon=8。论文报告 CamAct 使用 Qwen3-VL-4B 与 GR00T/π 类型头。不能把这个架构称为原生 openpi π₀.₅。

DA3 的 [api.py](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/src/depth_anything_3/api.py) 明确 forward 图像布局 B×N×3×H×W，inference 接受 RGB 图像列表，返回 Prediction。[specs.py](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/src/depth_anything_3/specs.py)含 is_metric、scale_factor 等字段；是否具备可靠米制尺度仍需对照已知长度验证。

实践顺序：

1. 从 StarVLA 官方稳定分支启动原始 LIBERO baseline；固定 Git SHA、环境、数据版本、评测初始状态与训练预算。
2. 在独立 DA3 环境处理授权视频片段，保留相机外参、原始 PTS、轨迹窗口和有效性。先用标定板或已知移动轨迹做正负方向验证。
3. 实现 source-aware dataset wrapper，把机器人动作和视频标签放入不同槽，返回 images、instruction、action、action_mask、source_id。对不存在的状态额外做有效性标识，不伪装为测得的零状态。
4. 修改动作头输入输出投影至联合宽度，若加载旧 head，复制原 7D 权重并单独初始化新增槽；模型其余参数与 baseline 一致。真实训练先验证梯度、loss 统计、padding 与推理切片。
5. 启动机器人/视频混合采样、保存每来源有效元素数及梯度范数。评测只执行机器人槽。

教学命令（CPU 合成测试不需安装 PyTorch）：

~~~bash
python3 examples/camact_camera_mask_cpu.py
~~~

后续 GPU 实验参考官方安装和 benchmark 入口，不提供未经验证的 CamAct 专用启动命令。

## 7. 论文结果与证据边界

| 基准 | 机器人 baseline | CamAct | 绝对变化 |
|---|---:|---:|---:|
| LIBERO | 96.40% | 98.10% | +1.70 pp |
| RoboCasa 365 | 22.96% | 29.32% | +6.36 pp |
| LIBERO-Plus | 71.90% | 74.49% | +2.59 pp |

前两行来自原始摘要，第三行来自表格镜像。RoboCasa 增益不能解释为减少 27.7 个百分点采集数据；这里测量的是成功率而非数据替代曲线。LIBERO 接近饱和，须观察不同种子及配对初始状态。第三方整理还报告分离动作槽优于直接对齐槽；由于原全文无法读取，仅作为待核实证据。作者的完整训练配方和权重未获得，本站没有复测这些数字。

## 8. 建议的四卡小规模验证

先固定训练用机器人示教规模、有效 robot batch 次数、模型初始化与评测种子。另记录等总更新数条件；混合采样会改变机器人样本曝光量，两种公平预算不能混为一谈。

| 组别 | 机器人:视频 | 视频监督 | 要回答的问题 |
|---|---|---|---|
| A | 100:0 | 无 | 基线 |
| B | 80:20 | 正确相机标签 | 辅助任务是否有效 |
| C | 80:20 | 片段内打乱标签 | 是否只是额外图像 |
| D | 80:20 | 遮挡图像、保留动作 | 视觉运动关联的价值 |
| E | 80:20 | 正确标签、直接覆盖机器人槽 | 异构槽是否必要 |
| F | 90:10 或 67:33 | 正确标签 | 数据配比敏感性 |

80:20 为第三方摘要报告的默认比例；其余是建议对照。所有视频应先按原始来源切分，不能从同一个视频裁剪 train/test。首轮采用 LoRA 或冻结骨干的小样本实验；显存峰值、吞吐和梯度累积在实际硬件测量后确定，不声称四卡能够复现作者全部规模。

记录每种子成功率、每任务样本数、最终状态保持率、配对失败转成功与成功转失败数。计算差异置信区间；仅比较平均数不足以判定收益稳定。

## 9. 工业采集管线的实际应用

厂内普通巡检视频可用于相机运动辅助学习，但必须经过授权、人员隐私检查、场景划分、畸变矫正和运动质量过滤。强反光、低纹理、动态人群、急转和运动模糊均可能破坏几何估计。鱼眼视频先确认模型的相机假设，不能直接套用针孔外参。

可先构建三级数据资产：A 类有真实控制真值；B 类有可信头手/夹爪空间轨迹；C 类仅有可信相机运动。分别建立标签契约、质量评分、来源和用途。C 类应仅当辅助监督；不能替代压装接触力、抓取闭合或精细对准所需的高精度 B/A 类数据。

## 10. 验收与练习

CPU 脚本验证相机中心反算、相对方向、航向 wrap、刚体坐标变换不变性、不同来源掩码和末尾 padding、空掩码拒绝、机器人动作切片。它不训练 VLA，也不测试 DA3 的真实位姿精度。

练习：将一个同时具有头部旋转、静止手腕和移动物体的序列分别用于头部辅助监督、手部动作监督与世界状态预测。为三个任务画出不同的有效通道。为什么同一段视频可以同时提供有价值的头部运动标签和零手部运动标签？答案取决于坐标、时间及标签语义，而非视频是否来自同一种设备。
