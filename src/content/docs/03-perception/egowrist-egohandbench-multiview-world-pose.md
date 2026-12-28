---
title: "EgoWrist 与 EgoHandBench：从多视角手部重建到统一评测"
description: "2026-12-27研究：头戴+双腕相机的MVHT、VGGT-Ω世界系细化、稠密接触预测，以及跨数据集手部评测协议"
sidebar:
  order: 21
---

> 研究日期：2026-12-27。权威来源：[EgoWrist论文 arXiv:2612.22525](https://arxiv.org/abs/2612.22525)、[项目页](https://narusuzuki.github.io/projects/egowrist/)、[作者代码仓库](https://github.com/narusuzuki/EgoWrist)（当前README仍写 **Code coming soon**，不能声称已能复现）；[EgoHandBench官网](https://egohandbench.github.io/)、[评测协议](https://egohandbench.github.io/eval.html)、[Leaderboard](https://egohandbench.github.io/leaderboard.html)。以下是论文级方法拆解与数据协议设计，不代表本站已完成论文GPU复现。

# 1. 为什么头戴相机不够？

头戴相机擅长观察任务全局和双手相对工位的位置，但手指常被物体或另一只手遮挡；腕部相机能近距离看到指尖与接触区域，却有视场窄、强透视、手腕附近截断的问题。EgoWrist的核心不是简单把三路图像拼起来，而是把互补视角的局部手形、各自相机姿态和腕相机固定连接约束放到一个几何优化问题中。

![EgoWrist系统](/Embodied-AI-Roadmap/diagrams/egowrist-system.svg)

## 1.1 数据组成与监督边界

- **EgoWristSynth**：从带动捕的手物交互序列渲染头戴与双腕同步视角，提供可控训练监督。
- **EgoWristReal**：真实裸手操作，5名参与者、18类物体；头戴 Aria Gen 2 + 左右腕 GoPro，另有11台固定外部相机用于独立标注；共501K张多机位图像，236段5秒测试片段。
- 真实测试标注由外部相机拟合得到，不将待评估的头戴/腕部视角直接当作自己的真值，降低评测泄漏。

注意：EgoWristReal是评测集，不要把它误写为大规模真实训练集；EgoWristSynth的合成/动捕监督与真实数据分布之间仍存在域差异。

# 2. MVHT：可变视角的手部 Transformer

令时刻 \(t\) 的可用视角集合为 \(\mathcal V_t\)，每路输入为手部 crop \(I_{t,v}\)。作者在预训练 WiLoR 单视角手模型上增加多视角融合，同时保留预训练解码器。每路编码产生：
- 16个 pose tokens：1个根朝向 token + 15个手指局部姿态 token；
- 1个 shape token、1个 camera token；
- 192个 patch tokens。

融合块交替做**单视角内部的 frame attention**和**跨视角 global attention**；缺失视角由二值 mask 屏蔽。共享评分函数为每个局部关节 token 和 shape token 学习视角权重：

\[
\alpha_{v,k}=\frac{\exp(q_k^\top z_{v,k})}{\sum_{v'\in\mathcal V_t}\exp(q_k^\top z_{v',k})},\quad
\bar z_k=\sum_{v\in\mathcal V_t}\alpha_{v,k}z_{v,k}.
\]

这里 \(k\) 是局部关节/形状 token。不同手指可以从不同相机取证：食指被头戴视角遮住时，腕相机可能有更高权重；根朝向和相机 token 保持视角特定，避免把各视角相机朝向错误平均成一个方向。

![MVHT视角融合细节](/Embodied-AI-Roadmap/diagrams/egowrist-mvht-detail.svg)

### 2.1 为什么要分开训练姿态与接触？

作者先训练姿态融合，再冻结姿态网络训练接触头。接触头使用融合特征对 MANO 网格顶点预测 contact probability。这样避免接触监督噪声反向扰动已经学到的姿态先验；代价是接触错误不能反过来修正手指姿态，尤其无法自动保证手物无穿透。

## 3. 从相机系手形到共享世界系

MVHT本身逐帧工作，世界轨迹由后续几何细化完成。对头戴相机 \(H\)、左右腕相机 \(W_b\)，先通过 VGGT-\(\Omega\) 初始化相机轨迹，再联合优化世界系手腕根位置 \(u_{t,b}\) 与小幅旋转修正。目标包含三类约束：

\[
L_{\rm world}=
\lambda_{\rm reproj}L_{\rm reproj}+
\lambda_{\rm attach}L_{\rm attach}+
\lambda_{\rm temporal}L_{\rm temporal}.
\]

- **重投影项**：将世界系手网格经每个相机的 \(T_{C_vW}(t)\) 投影回图像，匹配各视角观察。
- **腕相机附着项**：腕相机相对人体腕部的安装位置应在短时间内近似固定；若相机与手腕之间的刚性/近刚性偏移已标定，手腕位置与腕相机轨迹必须一致。
- **时间平滑项**：约束手腕世界轨迹和姿态变化，抑制逐帧抖动，但不能把快速接触动作过度平滑。

坐标链要明确写出：

\[
T_{WC_v}(t)=T_{WH}(t)T_{HC_v}(t),\qquad
X_W=T_{WC_v}(t)X_{C_v}.
\]

若腕相机随手腕转动，\(T_{HC_v}(t)\) 不是常数；不能把腕相机当成固定安装在头盔上的外参。相机内参、畸变模型、帧时间戳和相机轨迹都必须版本化。

## 4. 接触预测：顶点概率不是力传感器

EgoWrist为手网格顶点预测接触概率。数据标注中的几何接触可用手顶点到物体表面距离阈值构建，例如作者采用的约10 mm邻域定义；网络输出是视觉/几何定义下的接触类别，不是法向力、切向力或压力的物理测量。

建议数据 schema 区分：
- \`contact_prob[N_vertices]\`：网络概率；
- \`contact_geom[N_vertices]\`：由手物表面距离阈值生成的几何标签；
- \`contact_sensor\`：触觉/力传感器实测；
- \`contact_valid_mask\`：该帧物体模型和手网格都可靠时才有效。

不能把三种来源混成同一个 \`contact=true\`。物体姿态误差、网格尺度误差会直接改变距离阈值标签。

# 5. EgoHandBench：解决跨论文比较不可比

EgoHandBench将7个公开 EGO 数据集统一成 MANO 与针孔相机约定，筛除低质量标注，固定训练/测试划分。数据共4305 clips：训练3617 clips、38.95小时；测试688 clips、7.24小时。六个数据集有固定域内划分，Gen-HumanEgo只用于野外泛化测试。

其输入协议是 RGB 视频 + 相机内参，输出每帧左右手各21个 camera-coordinate 3D joints。它不是头戴+双腕多目世界系基准；EgoWrist研究互补视角和世界轨迹，EgoHandBench研究统一单目EGO手部重建评测，二者互补但不能混用榜单。

## 5.1 指标必须拆开看

| 指标 | 评价什么 | 不代表什么 |
|---|---|---|
| FAcc / F1 | 是否检测到正确左右手 | 3D绝对位置精度 |
| MPJPE-abs-p | 相机系绝对关节误差 | 世界系长期漂移 |
| MPJPE-p | wrist-aligned后关节形状误差 | 腕部根平移正确 |
| PA-p | Procrustes对齐后的形状误差 | 尺度、旋转、平移正确 |
| EPE2D-p | 可见关节投影误差 | 隐藏关节真实位置 |
| Jitter | 连续真阳性帧的二阶差分抖动 | 漂移或身份交换已解决 |

这解释了一个常见假象：模型PA-p很好，但MPJPE-abs-p很差，说明手型可能准确，根位置/尺度仍错。若只报PA-MPJPE，会掩盖工业抓取所需的腕部绝对位置误差。

未匹配手不会简单丢弃：协议将漏检手纳入带惩罚的指标（\`-p\`）。因此只对检测成功帧计算MPJPE会人为抬高成绩。排行榜的总体分数还将六个域内数据集与Gen-HumanEgo野外组等权，不能只挑容易的域内数据集。

## 5.2 同协议实验矩阵

| 对照 | 输入 | 主要问题 |
|---|---|---|
| A | Head only | 头戴视角的基础能力 |
| B | Head + left wrist | 左腕补充了多少被遮挡手指 |
| C | Head + right wrist | 右腕是否有对称收益 |
| D | Head + both wrists | 多视角融合是否超过单侧收益之和 |
| E | Head + wrists，去掉 attachment loss | 腕相机轨迹约束是否真正贡献世界系精度 |
| F | Head + wrists，去掉 temporal loss | 平滑项是否只降低抖动却牺牲快速动作 |

每组固定相同 episode、同步时间、图像尺寸、手部检测器、GT和遮挡切片。报告：FAcc/F1、MPJPE-abs、wrist/root translation error、MPJPE、PA、EPE2D、Jitter、contact F1/AP、有效帧覆盖率、单帧延迟。额外按遮挡比例、出画长度、手交叉、腕相机截断、快速转头分层。

# 6. 论文边界与工程迁移

EgoWrist论文作者仓库当前只写“Code coming soon”，因此现阶段可复现内容限于论文公式、数据合同和独立几何验证；不能写成已跑通训练脚本。EgoHandBench提供公开 evaluator 和 baselines，可优先作为真实可运行的评测入口。

对多目鱼眼 EGO 采集，需先把原始鱼眼统一到已标定的针孔/统一投影平面，并把每帧内参随 crop/resize 更新；腕部相机另建随时间变化的轨迹，不能复用头盔固定外参。LeRobot导出时保留：
- 每路原始帧索引与 \`timestamp_ns\`；
- \`T_WC_head(t)\`、\`T_WC_left_wrist(t)\`、\`T_WC_right_wrist(t)\`；
- \`hand_root_pose_world\`、\`joints_3d_world\`、MANO参数；
- per-view可见性、缺失视角mask、接触来源与valid mask；
- 标定版本、模型版本、\`is_imputed\` 和评测协议版本。

不要只保存拼接视频。拼接画面用于浏览，模型训练与几何重建必须保留各路独立帧、内参、畸变和时间关系。

# 7. 可执行复现顺序

1. **先跑 EgoHandBench baseline/evaluator**：确认数据下载、固定 split、预测格式、漏检惩罚和全部指标都能在同一环境运行。
2. **再做 EgoWrist 论文复核**：逐节核对 MVHT token、view mask、视角权重、接触头、VGGT-\(\Omega\)初始化和attachment refinement；代码发布前不伪造安装命令。
3. **先离线做几何 sanity check**：已知点投影、腕相机刚性连接、时间偏移敏感性、缺失视角mask。
4. **代码公开后复现**：固定commit、checkpoint、数据版本、设备、输入分辨率和全部配置；先跑作者demo，再跑论文协议，最后才替换自采鱼眼数据。

## 8. 关键失败模式

| 失败 | 可能原因 | 定位办法 |
|---|---|---|
| 双腕视角反而变差 | 时间不同步、腕相机运动模糊、错误crop | 按视角逐帧可视化、先禁用坏视角 |
| 手指姿态正确但世界轨迹跳 | VGGT初始化不稳、attachment位置错 | 画相机轨迹和腕根残差 |
| 接触概率高但实际未碰物体 | 物体姿态/尺度错误、遮挡先验误判 | 对比物体表面距离与独立传感器 |
| Jitter低但动作滞后 | 时间平滑过强 | 比较峰值速度、接触起点时差 |
| PA低、abs误差大 | 根位姿/尺度偏差被对齐消除 | 单独报告绝对根平移与朝向 |
| 只在某些手势失败 | 训练/测试参与者或动作分布偏差 | 按参与者、物体、动作类别拆分 |

**结论：** 对当前 EGO 手部路线，EgoHandBench适合作为“先统一评测”的入口；EgoWrist则代表“从单头戴转向头+双腕互补观测，并联合恢复世界轨迹与接触”的前沿方向。先把时间同步、每路相机位姿和腕部附着关系做对，再讨论Transformer结构收益。
