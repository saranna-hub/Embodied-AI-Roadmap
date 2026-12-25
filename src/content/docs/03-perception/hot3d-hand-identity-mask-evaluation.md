---
title: "HOT3D 实战：双手身份、可见性掩码和端到端评测"
description: "从 HOT3D 原始时码、左右手 SE3、UmeTrack/MANO 到按手按视角的可见性、拒绝策略、缺失预测分母与同协议评测"
sidebar:
  order: 19
---

> 2026-12-25：本课是对 CVPR 2025 数据集和公开代码的新一轮工程深读，不是新发表论文。原始来源：[HOT3D 论文 §3、§4.1、附录 C](https://arxiv.org/html/2411.19167v2) · [项目页](https://facebookresearch.github.io/hot3d/) · [HOT3D Toolkit](https://github.com/facebookresearch/hot3d) · [挑战工具包](https://github.com/facebookresearch/hand_tracking_toolkit)。本站独立标准库 Python 合成实验已运行；未下载真实全量数据、未执行 GPU 模型评测。公开代码 Apache-2.0 不代表数据及 MANO 权重可自由商用，须分别核查许可。

## 1. 目标：有手姿不等于看见手

上一课 [EgoSurgHands](/Embodied-AI-Roadmap/03-perception/egosurghands-jrn-metric-audit/) 区分绝对位置与对齐误差，[Aria Gen2 时钟](/Embodied-AI-Roadmap/02-data-engineering/aria-gen2-clock-exposure-world-contract/) 区分时码与曝光。本课进一步处理：哪只手在哪路相机可见、哪条真值可用、预测缺失时怎样计分，以及怎样发现左右手身份交换。

HOT3D 的标注源为外部光学动捕，并提供 Aria（RGB+双灰度）和 Quest 3（双灰度）头戴记录。官方已提供同协议的单/双视角对照，本手册 [双手课](/Embodied-AI-Roadmap/03-perception/ego-hands/) 已解释论文表2，因此这里不重复排行；重点补齐真实评测代码与数据合同。

![从原始 HOT3D 到按手按相机的评测](/Embodied-AI-Roadmap/diagrams/hot3d-hand-mask-system.svg)

*图1｜原创工程示意。绿色是能够进入监督的样本，缺失与不可见留在原始索引；不是作者神经网络结构。*

## 2. 读懂官方三种数据结构

原始 VRS 数据和精选 HOT3D-Clips（WebDataset tar）不能混用索引。原始数据按纳秒时码组织；Clips 每段 150 帧、5 秒，有专门的 frame_id；要建立显式映射而非以 frame_id 乘 33.333ms 代替时码。

| 数据 | 关键字段 | 约束 |
| --- | --- | --- |
| 原始轨迹 JSONL | timestamp_ns, hand_poses | 0 左、1 右；可能只有一只手有记录 |
| wrist_xform | q_wxyz, t_xyz | 四元数标量在前，平移单位米；不要误读 xyzw |
| 局部姿态 | pose 或 joint_angles | MANO PCA 与 UmeTrack 角度不可直接互换 |
| 每相机 CSV mask | timestamp[ns], stream_id, mask | 同一时刻不同视角可能有不同结果 |
| Clips | *.hands.json, *.cameras.json, *.hand_crops.json, __hand_shapes.json__ | 同一序列共享手形；测试集有隐藏标签 |

来源：[loader_hand_poses.py](https://github.com/facebookresearch/hot3d/blob/main/hot3d/data_loaders/loader_hand_poses.py) 与 [Clips 格式](https://github.com/facebookresearch/hot3d/blob/main/hot3d/clips/README.md)。HandPose 数据类本身只有 side、腕姿和局部关节，不是任意多人身份跟踪器。

### 2.1 如何从局部骨架得到全局手

约定 $T_{AB}$ 把 B 系变换到 A 系。给定形状 $\beta$、局部关节角 $\theta_t$、腕根变换 $T_{WH,t}$，先算骨架 FK：

$$
p_{W,j,t}=T_{WH,t}\operatorname{FK}_j(\beta,\theta_t).
$$

齐次坐标乘积后取三维坐标。将同一时刻的点回投原始鱼眼图像：

$$
u_{i,j,t}=\pi_i(T_{C_iW,t}p_{W,j,t}).
$$

$\pi_i$ 是每路实际相机模型，不是统一针孔公式。比较 MANO 与 UmeTrack 前必须明确关节语义、根坐标、左右手局部轴和手形；作者工具包指出 MANO 标注由 UmeTrack 拟合得到，二者并非独立动捕真值。

## 3. 源码级掩码语义：不能把 OR 当 AND

官方 [loader_masks.py](https://github.com/facebookresearch/hot3d/blob/main/hot3d/data_loaders/loader_masks.py) 用 stream_id 到 timestamp_ns 的二级字典读取 CSV；combine_mask_data 要求各来源的流都存在，combine_timestamped_mask_data 还检查长度和键顺序一致。自研版本应检测重复键并使用真实键连接，不应该按 CSV 行号 zip。

| 官方字段 | 实际含义 | 不能推出 |
| --- | --- | --- |
| mask_hand_pose_available | 两只手都有姿态记录 | 每只手都可见、误差小 |
| mask_headset_pose_available | 头部位姿记录存在 | 工位绝对坐标准确 |
| mask_hand_visible | 至少一只手在该相机可见 | 指定手可见、所有指尖可见 |
| mask_good_exposure | 可见手/物体曝光满足数据集条件 | 不存在运动模糊、遮挡 |
| mask_qa_pass | 人工检查未发现可见目标姿态问题 | 毫米级定量真值 |

不同版本及样本未必都有所有 mask；不要用默认 True 代替缺失文件。建议为每个来源单独保存 true/false/unknown，最终训练门控才将 unknown 拒绝。

设每只手 $h$、每路相机 $i$、每个关节 $j$，构建可观测性：

$$
m_{t,h,i,j}=m_{\rm sync}m_{\rm calib}m_{\rm identity}m_{\rm inframe}m_{\rm visible}m_{\rm label}.
$$

这些按手、关节的字段是**本站扩展**，不能由原始聚合 mask 直接得出。二维框只能作可见性候选；可使用人工标注、投影深度与物体网格遮挡检查产生更细标签。设 $n_{t,h,j}=\sum_i m_{t,h,i,j}$，$n=0$ 时不允许声称直接观测；$n=1$ 时标为单目预测；$n\ge2$ 时仍需射线夹角及重投影质量门限。

### 3.1 时间查询的真实接口

[HandDataProviderBase.py](https://github.com/facebookresearch/hot3d/blob/main/hot3d/data_loaders/HandDataProviderBase.py) 的 get_pose_at_timestamp 仅接受 TimeDomain.TIME_CODE，返回 pose3d_collection 和 time_delta_ns；acceptable_time_delta 可拒绝超时差查询。不要直接拿设备本地时钟查询，也不能将最近一帧无条件复用为标签。

建议先从各相机真实曝光时间转到 TIME_CODE，再按误差预算调用。若仅使用最近邻，允许时间误差可按腕速度 $v$ 与头转动角速度 $\omega$ 粗略设置：

$$
|\Delta t| \le \frac{\epsilon}{v+r|\omega|}.
$$

这是保守的工程近似，不包含标定、深度和真值误差；实际还应对各项分配独立预算。

## 4. 双手身份：先关联再融合

左右手不能用画面 x 坐标判断：交叉、翻腕、相机朝向改变都会破坏该规则。佩戴者与他人的区别也不是 left/right 分类器可以完成的。工程实现建议：

1. 每路检测输出手框、手侧概率、佩戴者概率、关键点和置信度。
2. 将候选映射到共同设备坐标；以手腕预测、关节形态、跨视角极线/重投影及外观建立匹配代价。
3. 同时为左、右两条 track 进行一对一分配，留出 unmatched 状态，禁止重复使用同一检测。
4. 出画时区分预测补全与观测；再入画进行多候选重关联，记录 ID switch 和恢复时延。

教学代价（不是 HOT3D 原版算法）：

$$
C_{hk}=\lambda_p\frac{\|p_k-\hat p_h\|}{\sigma_p}+
\lambda_r e_{\rm reproj}+
\lambda_s[-\log P(s_h|k)]+\lambda_a d_{\rm appearance}.
$$

当代价超过门限，应输出 missing；完全遮挡时不能仅凭平滑插值写入测量真值。多视角相机间身份交换会导致三角化错误，三角化后仍要检查回投到每路原图的残差。

## 5. 挑战指标为何不是腕部 6DoF 验收

[metrics.py](https://github.com/facebookresearch/hand_tracking_toolkit/blob/main/hand_tracking_toolkit/metrics.py) 定义 LANDMARKS_TO_EVAL：索引 0–4、6–19，共19点；明确排除腕点（5），因为 MANO 与 UmeTrack 的腕定义差异。其 pose track 先进行 MANO FK，转为毫米，再计算 MPJPE、0–50mm 范围的 PCK-AUC 与指尖 PCK-AUC。挑战评测源码 [evaluation.py](https://github.com/facebookresearch/hand_tracking_toolkit/blob/main/hand_tracking_toolkit/evaluation.py) 使用真值手形，并按每个序列的 GT 记录数加权。官方 README 明确 HOT3D 每10帧取一帧评测；不能用来证明30Hz连续跟踪没有短暂失效。

本站补充端到端指标，不修改官方 challenge 定义。对固定的合法 GT hand-frame 集合 $G$，有输出集合 $P\subseteq G$：

$$
C=\frac{|P|}{|G|},\qquad E_{\rm conditional}=\frac{\sum_{k\in P}e_k}{|P|},
$$

$$
S_{5}=\frac{\sum_{k\in P}\mathbf1(e_k\le5\ {\rm mm})}{|G|}.
$$

无输出时条件误差记为 N/A，不能记零。腕旋转使用同根定义的 SO(3) 测地角：

$$
e_R=\arccos\left(\operatorname{clip}\left(\frac{\operatorname{tr}(R_{\rm gt}^{T}R_{\rm pred})-1}{2},-1,1\right)\right).
$$

还需报告 P95、最长连续缺失、身份交换数、再关联时间。GT 无效与预测缺失必须分开统计；只允许 GT 定义分母，不能按预测挑掉难例。

![覆盖率、身份交换、稀疏采样的三种反例](/Embodied-AI-Roadmap/diagrams/hot3d-hand-mask-detail.svg)

*图2｜独立合成反例，不是论文实验结果。1mm 条件误差在覆盖率20%时仍可能不合格。*

## 6. 可复现路线

### 6.1 官方数据读取

先核对许可、版本和标注文件。下载后按作者 [安装与 viewer 教程](https://github.com/facebookresearch/hot3d#step-4-run-the-dataset-viewer) 运行，官方测试代码 [test_HandDataProvider.py](https://github.com/facebookresearch/hot3d/blob/main/hot3d/data_loaders/tests/test_HandDataProvider.py) 演示两种 provider 和时间查询。建议先用 UmeTrack 验证 wrist pose 与 landmarks，再使用已授权 MANO 资产；不必为只读腕姿强行安装全部网格资产。

~~~bash
git clone https://github.com/facebookresearch/hot3d.git
git clone https://github.com/facebookresearch/hand_tracking_toolkit.git
git -C hot3d rev-parse HEAD
git -C hand_tracking_toolkit rev-parse HEAD
# 根据两个仓库 README 分别建立环境；不要混用测试集标签
~~~

以下调用片段与官方测试接口对应，provider 由读取序列初始化获得：

~~~python
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
result = provider.get_pose_at_timestamp(
    timestamp_ns=exposure_timecode_ns,
    time_query_options=TimeQueryOptions.CLOSEST,
    time_domain=TimeDomain.TIME_CODE,
    acceptable_time_delta=4_000_000,  # 示例 4ms，按误差预算选择
)
if result is not None:
    for side, hand in result.pose3d_collection.poses.items():
        wrist = hand.wrist_pose
        # 保存 side、原始时码、result.time_delta_ns
~~~

### 6.2 本站 CPU 验证（不依赖 GPU 或数据授权）

~~~bash
python3 examples/hot3d_hand_contract_cpu.py
~~~

[脚本](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/hot3d_hand_contract_cpu.py) 从合成 CSV 演示乱序键连接、缺失拒绝、重复键拒绝、最近邻时间门限、条件误差与全帧达标率、交换左右手、每10帧采样漏掉单帧异常。本站运行结果：五类合成断言通过。**不是官方模型精度复测。**

## 7. 下一次真实同协议实验

| 组 | 固定 | 唯一变量 | 验收 |
| --- | --- | --- | --- |
| A | HOT3D 同一 clip/GT/形状 | 单目 vs 双目 | 官方 MPJPE/PCK-AUC |
| B | 同权重和相机输入 | GT box vs 自研检测 | 端到端覆盖率、条件误差、全 GT 达标率 |
| C | 同一时钟和腕姿定义 | 单视角遮挡、双手交叉/再入画 | 交换数、最长缺失、恢复时延 |
| D | 同一预测轨迹 | 全帧 vs stride-10 | P95、短时失败数、误差峰值 |
| E | 同样的手模型和图像 | GT 头姿 vs 自研 VIO | 世界系根平移、转角、静止手漂移 |

按照被试/序列划分数据，避免同一相邻片段跨训练验证。注意 HOT3D 原始动捕覆盖、精选 clip 筛选和工业现场分布不同；已有腕根坐标也不等于重定向到机器人 TCP。后续将按手状态与有效性保留到 LeRobot 的扩展 metadata/sidecar，在实际回读检查行号、时间、身份与遮挡，不写入假动作。

相关阅读：[双手位姿总课](/Embodied-AI-Roadmap/03-perception/ego-hands/) · [POEM-v2](/Embodied-AI-Roadmap/03-perception/poem-v2-multiview-hand-source-debug/) · [Aria Gen2 时钟](/Embodied-AI-Roadmap/02-data-engineering/aria-gen2-clock-exposure-world-contract/)。
