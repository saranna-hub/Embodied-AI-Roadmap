---
title: "EgoLAM：头手运动解耦与潜在动作预训练"
description: "从双帧 RGB、物体槽、头部相机补偿到因果策略学习的数学、实验和独立复现指南"
sidebar:
  order: 33
---

> 2026-11-29 核查：[EgoLAM 论文 v1（2026-11-20）](https://arxiv.org/abs/2611.27290)、[DINOv2 官方实现](https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py)、[EgoVerse 数据代码](https://github.com/GaTech-RL2/EgoVerse)。未定位作者专用训练仓库或权重；以下张量接口、几何推导和 CPU 算例是独立教学实现建议，不是官方源码复刻。论文结果未由本站复测。

## 1. 为什么视频预测不是动作学习

头戴相机里，静止的杯子会在转头时移动，手推动杯子时也会移动。仅让网络预测未来画面，无法保证压缩向量保留的是操作而不是视角变化。尤其是工人频繁转头检查物料的产线，模型可能把观察动作误学成腕部运动。

把图像位移拆为真实物体运动与相机自运动只是第一步。还要区分腕部运动、物体运动、手指构型、接触与力。EgoLAM 选择可测量的腕部运动作为潜变量的监督目标；该目标不是完整的人类操作状态，更不是目标机器人的关节指令。

![EgoLAM 三阶段架构](/Embodied-AI-Roadmap/diagrams/egolam-system.svg)

图1：本站原创。训练时未来帧、头手标签与预测支路共同塑造编码；上线策略只接收当前及历史观测。

## 2. 坐标约定：用同一个头部参考系测量两个时刻的手

记 T_AB 把 B 系坐标映射到 A 系。W 是稳定的世界参考系，C0、C1 是两个时刻的相机坐标，H0、H1 是同一手腕坐标。相机运动和腕部轨迹来自同步标注。由链式变换得到：

$$
T_{C_0C_1}=T_{WC_0}^{-1}T_{WC_1}
$$

$$
T_{C_0H_0}=T_{WC_0}^{-1}T_{WH_0}
$$

$$
T_{C_0H_1}=T_{C_0C_1}T_{C_1H_1}=T_{WC_0}^{-1}T_{WH_1}
$$

因此在起始相机轴上定义平移：

$$
\Delta p=p_{C_0H_1}-p_{C_0H_0}
$$

旋转采用空间相对旋转的一种明确约定：

$$
R_{\Delta}=R_{C_0H_1}R_{C_0H_0}^{T}
$$

其对数映射是一个旋转向量。若改用局部相对旋转，乘法顺序会颠倒，不能在同一训练集中混用。论文明确使用共同参考系；具体序列化旋转 ABI 应以作者实现为准，本站使用上述空间约定做算例。

相机自身运动可用 T_C0C1 的平移和旋转编码成条件 n。左右手分别计算，再拼接。假设采用旋转向量，双手共 12 个标量，相机 6 个标量；这是本教程设计，不断言论文实际网络的旋转编码维度。

![头部运动补偿示例](/Embodied-AI-Roadmap/diagrams/egolam-detail.svg)

图2：本站原创。数值案例：相机沿世界 x 正向移动 0.10 m，手保持静止。手相对当前相机的 x 坐标从 0.40 变成 0.30 m；未经补偿会产生 -0.10 m 的伪动作。把后帧腕部映射回 C0 后，两个坐标均为 0.40 m。若手同时沿世界 x 前进 0.04 m，后帧观测是 0.34 m，补偿后腕部位移恢复 0.04 m。

注意：共同参考系并不会消除标定误差。若头部姿态存在 1 度误差、腕部距离相机 0.5 m，仅旋转误差就能产生约 8.7 mm 的横向误差。头手位姿必须在同一世界系、同一时间基准；不要在 SLAM 重定位跳变前后跨段组对。

## 3. 第一阶段：DINO patch 与可跟踪物体槽

输入两帧图像，先各自得到 patch 特征 F。建议独立实现时从固定尺寸 224×224、patch 14 的 DINOv2 起步，单图 256 个 patch。官方 vision_transformer.py 的 forward_features 返回独立的归一化 patch、CLS 和 register token；不要将 CLS 或 register 重排成像素网格。模型普通 forward 默认输出全图 CLS 分支，不适合作为 slot 的空间输入。

| 教学接口 | 形状 |
|---|---|
| RGB 帧对 | B×2×3×H×W |
| patch 特征 | B×2×N×D |
| slot 特征 | B×2×8×Ds |
| slot 空间软掩码 | B×2×8×N |
| 左右手 query 权重 | B×2×2×8 |
| latent z | B×128 |
| 监督有效性 | 按来源、时间、手、通道独立布尔值 |

8 个槽及 128 维编码取自论文主模型；其他维度是示例接口。Slot Attention 的一般计算可写为：

$$
A_{ik}=\operatorname{softmax}_{k}(q_k^T k_i/\sqrt{d})
$$

$$
s_k=\frac{\sum_i A_{ik}v_i}{\sum_i A_{ik}+\epsilon}
$$

实际模块还可有循环更新、MLP 与归一化。这里描述的是基本聚合机制，不是作者逐层配置。先对槽进行解码并重建冻结的 DINO patch，再利用相邻帧的 patch 相似度约束对应关系。教学实现可用归一化点积构建软目标：

$$
P_{ij}=\operatorname{softmax}_j(\operatorname{cos}(f_i^0,f_j^1)/\tau)
$$

$$
L_{\rm sim}=-\frac1N\sum_{i,j}P_{ij}\log \hat P_{ij}
$$

重建损失为 patch 特征 MSE。相似度矩阵的存储复杂度随 patch 数平方增长，扩大分辨率时要分块或采用稀疏近邻。手部和物体颜色相近、强反光时，slot 不是可靠的实例分割真值，必须用掩码叠加和跨帧身份稳定性来排查。

## 4. 第二阶段：逆动力学编码与头部条件前向预测

冻结第一阶段前端及解码器。IDM 联合编码前后槽，两只手分别使用 query 聚合与操作相关的上下文；手部 query 也可以包含与手接触的物体信息。

$$
q_{\tau,h}=\sum_{k=1}^{8}w_{\tau,h,k}S_{\tau,k}
$$

$$
z_t=f_{\theta}(q_{t+\Delta}-q_t)
$$

z 是连续向量，不是 VQ 离散码本，也不是可执行的 128 个控制量。前向动力学 FDM 则预测下一帧 slot：

$$
\hat S_1=F(S_0,z_t,n_t)
$$

若相机标签缺失，论文采用可学习替代 token；不能把缺失相机运动当成相机静止。预测损失同时检查解码后的未来特征及槽本身。冻结解码器参数不等于切断其输入梯度：对预测槽使用 frozen decoder 时不能把整个前向放进 no_grad，否则 FDM 得不到特征重建信号。

手部关键点形成监督区域 Y。将 query 权重 W 与槽的空间掩码 M 相乘，得到手部软响应：

$$
\hat Y=WM
$$

使用正样本加权 BCE，独立处理左、右手的有效性。对隐藏腕部但仍有准确动捕标注的样本，可以保留运动监督而不使用不可信二维关键点监督。通过 g_hand(z) 解码双手位移和旋转的 MSE，促使潜变量保留运动信息，而不只保留操作类别。

## 5. 对抗去相机信息：为什么不能写负号两次

相机预测器读取 z，经梯度反转层 GRL 后回归 n。GRL 前向为恒等函数，反向将进入编码器的梯度乘以负系数：

$$
\operatorname{GRL}(z)=z,\qquad
\frac{\partial\operatorname{GRL}}{\partial z}=-\gamma I
$$

将相机 MSE 正权重加入总损失。相机头正常减小误差，编码器则收到相反梯度。若在 GRL 外再把损失乘负号，就会把编码器变成主动保留相机运动的方向。

另外，对后帧施加合成视图变换，再编码得到 z'，让它靠近原始编码的停止梯度目标：

$$
L_{\rm inv}=\|E(o_0,T(o_1))-\operatorname{sg}(z)\|_2^2
$$

合并损失的教学表达：

$$
L=L_{\rm fdm}+\lambda_hL_{\rm hand}+\lambda_aL_{\rm action}+\lambda_cL_{\rm adv}+\lambda_iL_{\rm inv}
$$

系数需要独立搜索。一个重要冲突：真实操作与转头有时高度相关。过强的对抗信号或大幅图像变换会删除真实手部运动，因此同时监测动作读出与相机敏感性，而不能只优化不变性。

## 6. 缺失标签、掩码与可学习接口

每种损失只聚合其有效标签，示例：

$$
L_{\rm masked}=\frac{\sum_{b,j}m_{bj}(\hat y_{bj}-y_{bj})^2}{\max(1,\sum_{b,j}m_{bj})}
$$

实际实现要在计算残差前筛选有效元素：NaN 乘 0 仍为 NaN。全空批次返回与图连接的零损失；分布式训练应按全局有效元素计数归一化。左右手缺失不能互相替代，也不要拿补零后的无效标签更新归一化统计。

训练建议：

~~~python
# 教学伪代码；并非官方 EgoLAM 模块或签名
with torch.no_grad():
    s0, mask0 = frontend(rgb0)
    s1, mask1 = frontend(rgb1)
z, query_weights = idm(s0, s1)
future = fdm(s0, z, camera_or_missing_token)
pred_feat = frozen_decoder(future)  # preserve input gradient
loss = feature_loss(pred_feat, target_feat)
loss += masked_mse(hand_head(z), wrist_delta, wrist_valid)
loss += hand_region_loss(query_weights, mask0, mask1, heatmaps)
loss += masked_mse(camera_head(grl(z)), camera_delta, cam_valid)
z_aug = encode_pair(rgb0, warp(rgb1))
loss += mse(z_aug, z.detach())
loss.backward()
~~~

缓存键至少含 source clip、frame timestamp、相机预处理、权重 hash、标定版本。原始 slot 可以复用；增强后的图像必须重新提取，不能将原图缓存误用于增强分支。

## 7. 从双帧标签到单向因果策略

逆动力学教师需要未来帧，这是离线标签生成，不是在线策略输入。令 z_teacher 为冻结编码器在训练轨迹上的标签：

$$
z_t^*=E(o_t,o_{t+\Delta})
$$

$$
\hat z_t=\pi_\phi(o_{\leq t}),\qquad L_z=\|\hat z_t-\operatorname{sg}(z_t^*)\|^2
$$

机器人示教再提供真实控制 u：

$$
\hat u_t=D_\psi(\hat z_t),\qquad L_u=\|\hat u_t-u_t\|^2
$$

论文的 LIBERO 实验采用 7 维指令，并在专家动作监督下联合微调策略与解码头。不要直接把潜变量或双手腕部运动写入 LeRobot 的 action 字段。对于 π₀.₅ 扩展，可另设 latent 辅助头，保持原有 Flow Matching action head：

$$
L_{\rm joint}=L_{\rm FM}^{robot}+\alpha L_z^{human,robot}
$$

这是本站提出的实验路线，不是论文中的 π₀.₅ 实验。实际采样应有不同来源的 loss mask，保持动作尺度及任务采样相同。部署去掉教师；若仅作为辅助头，部署还可以去掉 latent head。

## 8. 论文实验如何读：三个证据层级

论文 §4–5 的诊断先看 frozen code 的腕部读出，再看对人工干预的响应，最后才看策略闭环。用 R² 衡量独立读出预测：

$$
R^2=1-\frac{\sum_i\|a_i-\hat a_i\|^2}{\sum_i\|a_i-\bar a\|^2}
$$

对相同图像构造 identity、真实转移、合成视图或光照干预，用真实转移编码的维度标准差 s 进行距离归一化：

$$
d_i^\kappa=\left\|\frac{z_i^\kappa-z_i^{id}}{s+\epsilon}\right\|_2
$$

$$
IC_\kappa=\frac{\operatorname{median}(d^\kappa)}{\operatorname{median}(d^{real})}
$$

真实距离中位数为零时，IC 不定义。低 IC 可能源自编码塌缩，必须联合 AD 判断；人工 warp 不等于真实相机六自由度运动。

| 论文表2 | AD R²（越高越好） | IC-camera（越低越好） | IC-photo（越低越好） |
|---|---:|---:|---:|
| GeoLAM | 0.4312 | 1.1048 | 0.6606 |
| EgoLAM | 0.5343 | 0.7673 | 0.1699 |

论文表3的三套 LIBERO 等权平均成功率为 79.38%，比直接 BC 高 28.73 个百分点。每任务的 40 条示教一致，latent 预训练 10 epochs，动作微调 2500 updates；直接 BC 的动作数据与动作更新数相同，但前者多了 latent 阶段，不能称总计算预算完全相同。24 帧间隔在其他数据集上应改为物理时间，不要直接复制帧数。

作者的 AD 划分并未保证所有读出源视频从预训练中排除。因此工业复测必须新增按人员、原始录制和工位隔离的严格测试。缓存 slot 的亚毫秒编码速度也不包含视频解码及视觉前端开销，不能等同在线推理延时。

## 9. 从数据到训练的最小实验方案

先用同步头手轨迹建立训练样本，再扩展到无姿态 RGB。EgoVerse 官方 README 中提供 Zarr 预览与数据转换入口，latent_inspector 使用 images.front_1、left/right.obs_ee_pose、obs_head_pose 等字段；这些是数据工具的接口，不是 EgoLAM 官方训练 ABI。采集自有数据时保留相机内参、世界坐标约定、左/右手身份和时间戳；投影检查必须先通过。

| 实验 | 变量 | 观察结果 |
|---|---|---|
| A | 仅未来槽预测 | AD、IC、动作读出 |
| B | A + 腕部监督 | 静止手转头误差和真实腕部误差 |
| C | B + 头部条件 | 检查视角变化是否由 FDM 吸收 |
| D | C + GRL / 一致性，各自消融 | 比较头部干预和真实操作保留 |
| E | 固定机器人数据，增加无标签 RGB 的 latent 学习 | LIBERO 成功率、接管率、各技能差异 |

A–D 固定数据、随机种子、优化步数及模型容量，E 额外报告教师生成时间与训练成本。小规模先固定 200–500 个有效 episode（建议值），建立按源视频隔离的 train/val/test，再扩大数据量。首先检验只转头、只动手、同时动手转头三种受控情形，最后评估遮挡、手套、双手交接、相机模糊。比较姿态 GT、视觉估计、纯 RGB 三档的标签噪声。手部姿态准确度低于任务容差时，不应该直接把 latent 当精密动作监督。

## 10. 独立 CPU 验证与复现边界

仓库提供 [egolam_contract_cpu.py](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/egolam_contract_cpu.py)：

~~~bash
python3 examples/egolam_contract_cpu.py
~~~

覆盖纯相机运动、手与相机共同运动、旋转坐标还原、无效监督、IC 塌缩检测和未来帧隔离。全部为确定性合成数据，不需要模型权重。通过这些测试仅说明几何和标签约定自洽，并不能证明论文的 AD 或 LIBERO 指标。

实际 GPU 复现需要完成：获取许可范围内的 EgoVerse 数据和冻结 DINO 权重；实现时序 slot 模型与 IDM/FDM；校准手部、相机标签；训练并评估 latent teacher；用固定专家示教比较闭环策略。作者专用实现、优化器完整配置、模型权重与真实工业数据尚未核实，因此本站不声称完整复现。

## 11. 工业应用与局限

高价值方向是把少量精确头手位姿数据作为监督锚点，再对大量无本体 RGB 数据进行离线潜在动作标注。它降低了每条视频都要输出完整腕部轨迹的要求，却不保证模型可以在任意场景恢复绝对尺度；遮挡、相机运动与物体运动可能具有不可辨识性。夹爪开合、滑移、插入接触、力矩仍需要专项监督和物理验证。

对接采集管线时将 latent、teacher 版本、时间区间、置信度、来源和 action_valid 分开存储。评估时把视频帧对编码与在线控制明确分离。先证明运动解耦在 held-out 工位上稳定，再谈扩大采集规模。
