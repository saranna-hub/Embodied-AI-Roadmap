---
title: "EGO 手部位姿进阶 · EgoSurgHands 与双头残差校正"
description: "同协议拆解手形、腕部平移、检测覆盖率和伪真值精度，设计跨佩戴者验证。"
---

2026-12-23 研读。接续 [双手位姿](/Embodied-AI-Roadmap/03-perception/ego-hands/) 与 [错时实验](/Embodied-AI-Roadmap/03-perception/ego-wrist-lab/)。本课不解决鱼眼外参，而是回答一个更隐蔽的问题：手模型在新工位上看似贴合，是否真的输出了正确的绝对三维位置？选用 2026-11-20 首发的 [EgoSurgHands 论文](https://arxiv.org/abs/2611.27101)，并核对 [作者项目](https://egosurghands.github.io/)、[代码说明](https://github.com/monk1337/egoSurgHands) 和 [数据卡](https://huggingface.co/datasets/surgicalinformatics/EgoSurgHands)。本课数学和工程实验为独立设计；未下载受限数据，也未运行作者 GPU 模型。

![双头残差和独立评测流程](/Embodied-AI-Roadmap/diagrams/egosurghands-jrn-contract.svg)

## 1. 为什么选这个实验

精细工具操作带来手套、工具遮挡和训练分布偏移，适合验证模型在不同外观下的稳定性。作者采用 Aria 多传感器采集，评测却针对单目视觉模型。训练 55 段记录、41,909 个手实例，验证 13 段、9,476 个实例；四位佩戴者、13 类任务。相机原始 30 fps，发布图像为 5 Hz。每个实例是一只手而不是双手帧：同帧两行应共享 frame_id，不应被拆为两个视频时刻。

MPS 融合标签并非独立动捕真值；只有 35/68 段记录成功获得 SLAM。用外部三角化做交叉检验时，作者给出的关节误差中位数为 15.9 mm，对齐后为 9.8 mm。训练置信度阈值 0.97 不是毫米精度承诺。数据受访问审批和 CC BY-NC-SA 4.0 等许可约束，商业数据训练不能直接使用。

## 2. 输出接口：先拆根位置与相对手形

约定 P 为相机系预测的 21×3 数组，单位 m，G 为相同骨架的参考。根点为索引 0。给每一关节附 mask，且单独记录预测是否存在。作者协议用 OP_VALID 20 点排除索引 1，因为 MPS 此处是掌心而非拇指 CMC。不能直接把两个 21 点数组按顺序相减。

$$
r=P_0,\qquad Q_j=P_j-r,\qquad Q_0=0.
$$

绝对位置、骨架相对位置和根位置的误差分别为

$$
e_{\rm abs}={1\over |V|}\sum_{j\in V}\|P_j-G_j\|_2
$$

$$
e_{\rm rr}={1\over |V|}\sum_{j\in V}\|(P_j-P_0)-(G_j-G_0)\|_2,\qquad e_r=\|P_0-G_0\|_2.
$$

米转毫米只在统计输出时乘 1000。PA-MPJPE 则先求相似变换：

$$
e_{\rm PA}=\min_{s>0,R\in SO(3),t}{1\over |V|}\sum_{j\in V}\|sRP_j+t-G_j\|_2
$$

上式为对齐后平均距离的直观表达；实际 Umeyama 求解最小平方残差，再计算平均欧氏距离，并非直接优化平均距离。以行向量矩阵 X、Y 为中心化点集，分解 X 的转置乘 Y 得到 UΣV 的转置，令

$$
D=\operatorname{diag}(1,1,\det(UV^\top)),\qquad R_{\rm row}=UDV^\top,\qquad s={\operatorname{tr}(\Sigma D)\over\|X\|_F^2}.
$$

平移由两点集质心求得。禁止反射；至少三个非共线有效点才能使用该实现，退化样本单独记无效。PA 指标会消去平移、旋转和统一尺度误差，因此不能作为腕部 6DoF 验收指标。

## 3. 同协议观察：手形好不代表绝对位置好

下表摘录作者项目的同一录制隔离验证协议（毫米）；不是本站复测。各方法 JRN 是分别训练的校正器。

| 模型 | PA 原始 | PA 校正 | 绝对 MPJPE 原始 | 绝对 MPJPE 校正 |
| --- | ---: | ---: | ---: | ---: |
| JointTransformer | 14.95 | 10.70 | 352.7 | 79.0 |
| WildHands | 20.48 | 10.40 | 533.3 | 75.8 |
| HaMeR | 24.99 | 16.11 | 365.0 | 91.7 |

JointTransformer 相比 HaMeR 的零样本 PA 误差降低约 40%，不能解释为工位定位改善 40%。校正后的 PA 数字接近标签分辨能力，不适合按亚毫米差别排名。MediaPipe 只覆盖约 24% 手实例，不能用成功检测子集的误差和全覆盖方法直接比较。

## 4. JRN 架构与参数量

作者 README 描述两支 MLP，均用 128 隐层和 GELU，末端层零初始化。主干保持冻结。姿态支路对展平的相对关节做 63→128→128→63 映射；平移支路输入 66 维（相对姿态和三维根信息），输出三维公共位移。具体拼接次序与归一化以作者源码为准，本次逐文件读取未成功。

$$
Q'=Q+f_\theta(Q),\qquad r'=r+g_\phi(Q,r).
$$

工程实现若以根相对为硬契约，应显式把 Q' 的根归零或把残差重新中心到腕点，再合成 P'。这一约束是本站建议，不声称作者代码采用它。

姿态头参数计数为

$$
(63+1)128+(128+1)128+(128+1)63=32831.
$$

平移头同理为 25,475，共 58,306。根据 README，采用 AdamW，学习率 0.001、weight decay 0.0001，batch 512，60 epochs，seed 42，监督为姿态及平移的 MSE。

$$
L=\operatorname{MSE}(Q',Q^*)+\operatorname{MSE}(r',r^*).
$$

建议自己的训练实现保留关节有效位；对缺失标签不要填零后参与 MSE。归一化参数仅用训练集拟合。只启用平移头时，任何统一平移不可能改善 PA 或 RR；如果实验显示两者明显改变，应排查指标代码、样本过滤和关节排列。

## 5. 实际代码复现路径

作者公开 README 列出 eval/run_eval.py、eval/geometry.py、jrn/train_jrn.py 和 jrn/pa_p2d.py。先审核 setup.sh 的依赖和下载来源，再创建隔离环境。数据需合法申请，不要将 token 或 MANO 文件提交仓库。官方 README 数据地址与当前项目页有命名差异，且明确列出直接加载公开 HF 发布版的支持仍待完成，需先核对数据适配器，不能承诺一键跑通。

```bash
git clone https://github.com/monk1337/egoSurgHands.git
cd egoSurgHands
git rev-parse HEAD
# 审核环境和合法数据访问后才运行
bash setup.sh
python eval/run_eval.py --dataset aria_v2_train_mps --models hamer
python eval/run_eval.py --dataset aria_v2_val --models hamer
python jrn/train_jrn.py --backbone hamer --device cuda
python jrn/pa_p2d.py --backbone hamer --device cuda
```

作者还提示 WiLoR 的 MANO wrapper 已做 OpenPose 重排，二次重排曾显著增大误差。用带编号的非对称关节模板检查每个 adapter，不能仅看网格是否正常。原始评测脚本、跨人协议脚本、检查点的公开程度不同，详细依赖版本以仓库为准。

## 6. CPU 反例：100 mm 偏差为何可以得到零 PA

在本仓库根目录运行（需要 NumPy）：

```bash
python examples/egosurghands_metrics_lab.py
```

脚本生成确定性的 21 点合成数组，排除索引 1，验证平移、统一尺度、镜像、关节掩码和覆盖率。把所有点沿 X 平移 0.1 m，PA 和 RR 几乎为零，但根和绝对误差都是 100 mm。把被掩蔽点任意移动则指标不应变化。该合成脚本并非官方评测的逐行复刻。

![对齐指标盲区和覆盖率](/Embodied-AI-Roadmap/diagrams/egosurghands-metrics.svg)

## 7. 从 RGB 相机坐标到工位

预测相机系腕点、头戴轨迹和静态相机外参属于三类独立数据，按曝光时刻组成

$$
p_W(t)=R_{WB}(t)(R_{BC}p_C(t)+t_{BC})+t_{WB}(t).
$$

JRN 只修正相机系点位，不能代替 VIO、外参、时间同步或腕旋转估计。没有 SLAM 的片段只导出相机系标签；缺失不插成零位姿。单目校正器可学习设备特定深度偏置，换相机焦距、手套、操作距离后必须重新测试。手腕旋转仍需局部非共线掌部几何或可靠根姿态。

## 8. 数据契约与失败分析

建议在原始层记录 recording_id、wearer_id、frame_id、capture_ns、camera_id、calibration_id、hand_side、wearer_identity；预测层记录 joints_cam_m[21,3]、joint_valid[21]、wrist_valid、source、confidence、model_version；世界系层另存 transform_version、pose_available 和 joints_world_m。训练集只使用允许的来源与标签掩码。任何插值或补全标为 predicted，不冒充真实观测。

同一段录制只能进入一个 split；跨人验证再排除该佩戴者所有训练样本。先按录制划分再采样帧，bootstrap 以录制为单位而非邻近帧。手套颜色和人员在原数据中存在混杂，不能把差异单独归因于颜色。

## 9. 建议的消融表

| 组 | 修改 | 对照重点 |
| --- | --- | --- |
| A | 冻结主干 | 原始偏差与覆盖 |
| B | 只训练相对姿态头 | RR、PA |
| C | 只训练平移头 | root、abs；RR 与 PA 不变 |
| D | 两头同时训练 | 全指标 |
| E | 独立多目三角化参考 | 世界系误差、跨设备泛化 |

固定相同参考时间和可见性条件，报告 PA、RR、root、abs、手身份错误、腕旋转误差以及每个参考时刻同时达标的比例。若目标是 5 mm 工位腕位置，独立参考精度应显著优于该阈值。报告真实有效率与条件误差两个数，不能只挑好帧。

## 10. 接到训练数据而不是制造伪精度

对 VLA 动作监督，只有工位或规定相对坐标的有效动作才进入连续动作损失；对 Agent 工序理解，可保留几何不可靠但语义清楚的视频。对状态模型，保留接触证据与几何置信度的来源差异。5 Hz 数据并不能通过简单插值变成高频真实标签。先验证同步、根定位与有效率，再把校正器纳入自动生产流程。

本次证据范围：论文摘要、项目实验表、公开数据卡、作者 README。完整论文与逐文件源码复核、受限数据下载、GPU 复现和真实工业精度仍待验证。本站只发布公开研究解读及原创合成数据。

[专题入口](/Embodied-AI-Roadmap/ego/) · [研究记录](/Embodied-AI-Roadmap/radar/)
