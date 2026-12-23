---
title: "POEM-v2 源码级教程：任意多目手部三维重建、坐标对齐与训练推理不一致排查"
description: "TPAMI 2025 POEM-v2：Point-Embedded Transformer、基点采样、多视角投影融合、左右手镜像、绝对手网格、GPU复现及工业EGO接入"
sidebar:
  order: 17
---

> **权威来源（核查于2026-12-23）**：[论文 *Multi-view Hand Reconstruction with a Point-Embedded Transformer*，arXiv 2408.10581](https://arxiv.org/abs/2408.10581)（2025 TPAMI 期刊版）；[官方代码 JubSteven/POEM-v2](https://github.com/JubSteven/POEM-v2/tree/release)；[官方安装](https://github.com/JubSteven/POEM-v2/blob/release/docs/installation.md)；[数据集](https://github.com/JubSteven/POEM-v2/blob/release/docs/datasets.md)；[实拍推理工具](https://github.com/JubSteven/POEM-v2/blob/release/tool/infer_hand.py)。**本站只验证了公开说明与部分源码接口，未执行作者权重、数据集或 GPU 复现；下列误差定位流程是独立工程诊断，不是作者承诺。**

# 0. POEM-v2 到底解决什么问题？

POEM = **POint-EMbedded Multi-view Transformer**。不是只预测一张图上的 2D 关节，也不是拿 MANO 参数直接回归：模型将可学习特征附着在**真实三维空间中的一组基点**上，把多个相机的观测投影融合成几何表征，再由 Transformer 恢复 3D 手部网格。论文的核心目标是：**相机数量、排列、顺序改变时仍然能够重建绝对尺度手部网格**。这和单视角 HaMeR 的主要设定不同，依赖准确的多视角相机内外参及重叠可见区域。

![POEM-v2 系统架构](/Embodied-AI-Roadmap/diagrams/poem-v2-system.svg)

*图1｜本站按论文和官方接口重绘；图中 EGO 头姿与质量门限是建议的管线扩展，非作者原版独立模块。*

## 1. 从数据进来一直到输出：张量和坐标的合同

设每个时刻共有 \(V\) 路视频，输入图像 \(I_i\)、相机内参 \(K_i\)、世界到相机变换 \(T_{C_iW}\)、左右手标识及有条件提供的手部 mask。输出网格为 \(\mathcal V\in\mathbb R^{N_{\rm vert}\times3}\)，单位与标定一致；官方实拍 README 明确输出基准为**第一路相机坐标系、米**，不是自然地输出车间固定世界系。

| 变量 | 作用 | 常见接口错误 |
| --- | --- | --- |
| \`images[V,H,W,3]\` | 多视角视觉编码 | RGB/BGR 混淆，镜头排序变化 |
| \`K[V,3,3]\` | 三维点→二维像素 | resize/crop 后没变更焦距、主点 |
| \`T_cw[V,4,4]\` | **世界→相机**外参，\(P_c=T_{cw}P_w\) | 把 \(T_{wc}\) 当作 \(T_{cw}\) 输入 |
| \`hand_side\` | 左手/右手镜像入口 | 水平翻图但没有同步变换外参 |
| \`valid_view\` | 实际可见手的相机集合 | 没有交集仍强行三角化 |
| \`mesh\` / joints | 绝对度量网格与关节 | 米和毫米混用，首相机参考漂移 |

**第一条硬规则：统一列向量约定**。若 \(T_{CW}\) 把全局点换到当前相机：

$$
\tilde p_C=T_{CW}\tilde p_W,\qquad
\tilde p_W=T_{CW}^{-1}\tilde p_C.
$$

以相机0作为输出系，则相机 \(i\) 的相对外参为：

$$
T_{C_iC_0}=T_{C_iW}T_{C_0W}^{-1}.
$$

若外部设备记录的是相机到世界 \(T_{WC_i}\)，先对矩阵求逆再给原版推理。仅对平移取负是错误的，正确逆为 \((R^\top,-R^\top t)\)。

## 2. Point-Embedded Transformer：为什么放一组3D基点？

经典多视角融合只把多张图的特征直接拼接，容易依赖固定相机数量；POEM 则让一组位于手部邻域的 3D basis points 作为桥梁。每个基点 \(q_j\) 投影到每路相机：

$$
\hat u_{ij}=\pi(K_i T_{C_iW}\tilde q_j),\qquad
f_j=\operatorname{Aggregate}_{i\in\mathcal V(j)}F_i(\hat u_{ij}).
$$

只聚合可见、投影合法的视角，在这些点上编码几何与视觉证据，然后将它们用于网格顶点或关节查询的注意力。论文 v2 强化了 MCP 关节初定位、密度更稳定的高斯采样基点、查询-基点交叉注意力，并使用随机相机配置训练以获得不同视角组合的泛化性。

$$
\operatorname{CrossAttn}(Q_{\rm mesh},K_{\rm point},V_{\rm point})
=\operatorname{softmax}\left(\frac{Q_{\rm mesh}K_{\rm point}^\top}{\sqrt d}\right)V_{\rm point}.
$$

注意这只是帮助理解的标准注意力公式，模型实际 Q/K/V 维度和采样点数必须按权重配置与 \`lib/models/POEM.py\` 核查，不应把示意值误当官方张量。

![POEM-v2 相机坐标、变换方向与训练/部署诊断](/Embodied-AI-Roadmap/diagrams/poem-v2-detail.svg)

*图2｜变换链和故障定位示意。绿色为有效投影；红色为需拒绝的错时/错外参。*

## 3. v1 与 v2：别把两个模型混为一个

| 维度 | POEM v1 | POEM v2 / TPAMI |
| --- | --- | --- |
| 主要目标 | 验证点嵌入多目手部重建 | 面向变化相机配置的更强泛化 |
| 训练摄像机 | 有限组合 | 随机数量、排列、相机位姿 |
| 基点与初定位 | 早期设计 | MCP 初定位 + 高斯基点采样 |
| 融合 | 点嵌入 Transformer | 更强查询-基点交叉注意力 |
| 训练数据 | 较小规模 | 多个公开多视角手部数据集混合 |
| 商用落地 | 需核验许可 | **仓库 README 明确非商用科研限制**，工业使用前咨询权利人 |

作者提供 \`small\`、\`medium\`、\`medium_MANO\`、\`large\` 配置；**medium_MANO 与默认 mesh 直接回归不可不加区别地替换头和权重**。

## 4. 训练推理不一致：最应该先查的10件事

用户反馈训练正常、推理表现很差时，**先查接口，再怀疑模型收敛**。

| 顺序 | 定位点 | 立刻可做的反证实验 |
| --- | --- | --- |
| 1 | \`T_cw\` vs \`T_wc\` | 用角点的 3D 真值投影到所有原图，算 Reprojection Error |
| 2 | crop/resize 后内参 | \(K' = A K\)，用与网络一致的像素仿射矩阵 \(A\) 回投 |
| 3 | 相机顺序 | 对同一组相机重排输入，同时重排内外参，输出应接近 |
| 4 | 时间同步 | 固定同一帧，对每路引入 \(\pm1,2,3\) 帧错时并画误差 |
| 5 | 单位和 Hand Root | m/mm 分开断言；根坐标别和 wrist/local 关节混淆 |
| 6 | 左右手镜像 | 图像、相机外参、mesh、side label 要一致镜像 |
| 7 | hand box / mask | 手部框/分割来自哪一帧？是否混入背景或另一只手？ |
| 8 | 训练和测试增强 | 评测关闭随机颜色、镜像、相机变换等训练 augmentation |
| 9 | ckpt / cfg 对齐 | \`medium\`、\`medium_MANO\`、\`large\` 不可交叉误载 |
| 10 | 数据分布差异 | 公开 HO3D/DexYCB 先跑官方 ckpt，再试自采鱼眼数据 |

尤其注意：**等距/鱼眼镜头不能直接使用针孔投影公式**。若训练用针孔裁剪图，推理先用同一模型去畸变，并使用去畸变后的 \(K\)；或者明确提供鱼眼投影模型，但不能直接把鱼眼 \(K,D\) 填入针孔网络约定。

### 4.1 同一张图的三条验证链

- **几何验证**：固定检测到的 2D 角点，分别用自己的 \`T\` 和官方 demo \`T\` 回投；错误应在模型之前暴露。
- **分布验证**：官方权重 + 官方 demo 数据；官方权重 + 自采数据；自训权重 + 官方数据，构成 2×2 对照。若仅自训权重崩，查训练权重、标注、归一化；若仅自采崩，查标定、预处理、场景分布。
- **精度验证**：PA-MPJPE 去除平移/旋转/尺度，**不能证明世界系手腕绝对位置准确**。同时报告 root 误差、世界系 MPJPE、覆盖率、遮挡分桶及跨相机重投影。

### 4.2 多相机错时带来的绝对误差

一只手以 \(v=1\rm\,m/s\) 移动时，\(\Delta t=10\rm\,ms\) 可产生约 \(10\rm\,mm\) 的一阶错位。即使手不动，头戴相机本身旋转也会使像素对应关系失效：

$$
\Delta p \approx v\,\Delta t,\qquad
\Delta p_{\rm rot}\approx r\,\omega\Delta t.
$$

这是工程量纲估计，不是作者对精度的保证；若目标为5mm级，应把时钟、外参、头姿、深度和手部骨架分别纳入误差预算。

## 5. 源码与复现步骤：不要跳过官方 baseline

### 5.1 原版运行（需要模型权重与 GPU）

~~~bash
git clone --branch release https://github.com/JubSteven/POEM-v2.git
cd POEM-v2
# 严格按 docs/installation.md 配环境、按 README 下载 checkpoints
python -m tool.infer_hand -c config/release/eval_single.yaml \
  --reload ./checkpoints/medium.pth.tar -g 0
~~~

先在 \`tool/infer_hand.py\` 中配置 \`DATA_FILEDIR\`、\`MASK_FILEDIR\`、\`CALIB_FILEDIR\` 和 \`HAND_SIDE_FILEPATH\`；作者提供独立的 Hugging Face 多视角示例视频、标定与标签。请先保存 demo 输出的可视化、第一相机世界坐标约定、所用权重的 SHA。

### 5.2 原版评测

~~~bash
python scripts/eval_single.py --cfg config/release/eval_single.yaml \
  -g 0 --reload ./checkpoints/medium.pth.tar \
  --dataset HO3D --view_min 2 --view_max 4 --model medium
~~~

上述视角数量是**教学示例**，需核对 HO3D 实际样本有效相机数量。官方 HO3D test 的专用脚本则是：

~~~bash
python scripts/eval_ho3d_official.py --ho3d-v 3 \
  --cfg config/release/eval_single.yaml --model large \
  --reload ./checkpoints/large.pth.tar --eval_extra ho3d_offi
~~~

原版训练入口：

~~~bash
python scripts/train_ddp_wds.py \
  --cfg config/release/train_medium.yaml -g 0,1,2,3 -w 4
~~~

训练并非只需图片目录；官方使用多数据集 + WebDataset 打包，按 [docs/datasets.md](https://github.com/JubSteven/POEM-v2/blob/release/docs/datasets.md) 准备。精确核查文件：[lib/models/POEM.py](https://github.com/JubSteven/POEM-v2/blob/release/lib/models/POEM.py)、[lib/data_wds/multiview_wds.py](https://github.com/JubSteven/POEM-v2/blob/release/lib/data_wds/multiview_wds.py)、[config/release/train_medium.yaml](https://github.com/JubSteven/POEM-v2/blob/release/config/release/train_medium.yaml)、[config/release/eval_single.yaml](https://github.com/JubSteven/POEM-v2/blob/release/config/release/eval_single.yaml)。

## 6. 接入四目鱼眼 + IMU EGO 数据管线

1. **视频同步**：每一帧记录曝光中心 \`timestamp_ns\`，而不是只保存容器播放 PTS。
2. **校准**：对每路鱼眼去畸变/统一到受控投影模型，存储 \`K,D,T_{C_iH}\` 以及标定版本。
3. **头部 VIO**：用 \`T_{WH}(t)\` 把多目局部手部网格映射到工位世界系；需要区分头位姿误差与手部重建误差。
4. **左右手跟踪**：显式区分佩戴者与他人、左手与右手；出画或全遮挡时返回 missing，不要用前帧伪造真值。
5. **HOI 质检**：回投每一帧 mesh 到所有视角；监控相机残差、可视性、接触一致性、手腕速度跳变与物体相对位姿。
6. **训练出口**：同时保存 \`hand_mesh_camera0\`、\`hand_mesh_world\`、\`hand_joints_world\`、\`valid_mask\`、\`quality_reason\` 和帧索引；再视需要提取可用的手腕 6DoF 与 UMI 动作，输出 LeRobot。**手部网格本身不是机器人末端的可直接执行动作。**

\`T_{WH}(t)\` 与 \`T_{C_iH}\` 的组合必须通过**静止手＋转头**的专门样本验证，避免头动被误识别为手动。

## 7. 同协议实验设计和失败样例

| 实验 | 固定项 | 变量 | 输出 |
| --- | --- | --- | --- |
| A 公共 benchmark | 官方 ckpt、相机协议、同任务拆分 | POEM / 单目模型 | PA-MPJPE、绝对 MPJPE、MPVPE |
| B 相机任意性 | 同一段视频、同权重 | 2/3/4 视角、换序、遮挡 | 成功覆盖率、根误差 |
| C 几何误差 | 同一帧与 GT | 外参旋转/平移扰动、K 偏差 | root 与重投影误差 |
| D 时序误差 | 同一轨迹 | \(\pm5,10,20\rm\,ms\) | 头手世界系稳定率 |
| E 训练推理差异 | 同一训练集拆分 | 权重来源、手侧翻转、数据增强 | 2×2 交叉矩阵 |
| F 商业用途 | 同来源许可 | 数据/模型许可证 | 能否内部试验与商业部署 |

**失败场景必须保留原始多目帧和 pose/camera QA**：单目仅有一只手、两只手交叉后身份交换、工业手套导致 mesh 错误、反光工件遮挡手指、鱼眼强畸变、相机失同步、相机外参反用、VIO 漂移。

## 8. 能否用于工业 5mm 手部定位？

POEM-v2 值得作为多目手部 Mesh 的强 baseline，但它**不是完整的头手世界系 6DoF 测量系统**。多目共同可视、准确外参和手部检测是前提。首相机度量网格≠工位真值；相机0自身移动时，该坐标系也在移动。对工业数据生产，最应关注有效覆盖率、遮挡分布、绝对腕位置精度及带独立基准的三维误差，不能只展示漂亮 mesh 可视化。

**建议的三步顺序：先官方 demo 成功 → 自采四目固定相机成功 → 引入头戴运动与世界系链；每一步独立保留失败样本和指标。**
