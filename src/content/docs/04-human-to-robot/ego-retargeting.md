---
title: "从 EGO 手部位姿到灵巧手回放"
description: "从 WiLoR 和 Open-AoE 到接触、关节重定向和 Allegro 回放。"
sidebar:
  order: 2
---

把桌上的薄卡片捏起，抬手时头也跟着动。视频里两根手指挨得很近，回放到机器人上却可能夹空。要找出原因，先把结果拆成三条轨迹。

| 轨迹 | 要保留的量 | 验证动作 |
| --- | --- | --- |
| 腕部在空间中怎么走 | 时间戳、世界系手腕位姿、左右手、有效标记 | 手撑桌面时转头，检查腕部是否跟着头漂移 |
| 手指相对掌心怎么弯 | 手模型版本、局部关节、手形、关节顺序 | 固定腕部做张开和捏合，测拇指与食指指腹距离 |
| 物体有没有被带动 | 物体位姿、触点、接触阶段及证据来源 | 比较捏合前、抬升中和松开后的相对运动 |

一条连续的手腕轨迹只回答了第一行。即使关节回放看起来像人手，也需要单独验证第三行。

## 1. 已有视频从哪里接入

**单目 RGB** 可以先用 [WiLoR 的推理示例](https://github.com/rolpotamias/WiLoR/blob/main/demo.py)检查每帧三维手。跟读 `pred_cam`、`cam_crop_to_full`、`pred_keypoints_3d` 和 `pred_vertices`。示例在从裁剪框还原整图相机参数前修正左右手符号，也对关节和顶点的横坐标做了相应处理。下游如果再镜像左手，会让拇指跑到另一侧。示例用图像尺寸缩放焦距，接入鱼眼时应先生成有明确内参和外参的虚拟视图，再把结果投回原图验证。单帧结果还缺跨帧身份和独立的米制尺度约束。

**有现成重建结果** 可以先读 [Open-AoE 的数据规范](https://github.com/ant-research/Open-AoE/blob/main/open-aoe-2000h/README.md)。从一个片段的 `ego_process/ego_hands_reconstruction/` 目录打开 `hands.npz`。第零只手为左手，第一只为右手。腕部平移以米计，旋转是弧度轴角。局部 45 维姿态与 10 维手形用于还原 MANO。原视频上的检测框和去畸变图上的关节投影需要使用各自的像素坐标。

下面的独立练习用 NumPy 比较两种坐标下的同一腕点。先把工作目录切到上述文件夹。

```python
import numpy as np

with np.load("hands.npz", allow_pickle=False) as d:
    for side, name in enumerate(("left", "right")):
        valid = d["pred_valid"][side] == 1.0
        if not valid.any():
            print(name, "no valid frames")
            continue
        c = d["pred_trans_cam"][side, valid]
        w = d["pred_trans"][side, valid]
        R = d["R_c2w"][valid]
        t = d["t_c2w"][valid]
        residual = (R @ c[..., None])[..., 0] + t - w
        mm = np.linalg.norm(residual, axis=1) * 1000
        if not np.isfinite(mm).all():
            raise ValueError(name + " contains nonfinite data")
        print(name, valid.mean(), np.percentile(mm, [50, 95]))
```

残差很小说明两个字段符合相同约定。二者可能来自同一估计器，仍需外部真值检验绝对精度。项目文档报告手部 PA-MPJPE 为 10.5 mm，允许拟合尺度。相机轨迹允许拟合尺度时 ATE 为 4.4 mm，固定尺度后 ATE-S 为 14.1 mm。三者都不能直接用作固定工位下的腕部绝对定位误差。

## 2. 先把腕和手指分开求解

记 $T_{AB}$ 把 B 系坐标变到 A 系，W、C、H 分别为世界、相机和人手腕。只有在腕部原点、时间、尺度一致时才做下式组合。

$$
T_{WH}(t)=T_{WC}(t)T_{CH}(t),\qquad
u_i(t)=R_{WH}(t)^\top\big(p_{W,i}(t)-p_{W,H}(t)\big).
$$

$u_i$ 是腕系指尖位置。腕部目标需要另乘世界到机器人基座的标定、人与机器人掌系间的固定映射，再交给机械臂逆解。手指可以独立拟合局部形状。以下是教学目标函数，便于定位误差来源。

$$
q_t^*=\arg\min_{q_{\min}\le q\le q_{\max}}
\sum_{(i,j)\in E}w_{ij}\left\|f_i(q)-f_j(q)-sA(u_i-u_j)\right\|^2
+\lambda\|q-q_{t-1}\|^2 .
$$

$f_i$ 由机器人正运动学给出，$A$ 将人腕轴向转到机器人掌系，$s$ 按手形或标定动作确定。若 $E$ 只含拇指到食指，整体指尖对相对掌心的位置仍可能偏移。再加掌根到各指尖向量，可以压住这种偏移。任一端点不可靠就关闭该项。整帧无观测时保留缺失状态，跨断轨重置平滑项。

| 工程问题 | 参考方案 | 对接重点 |
| --- | --- | --- |
| 单一目标手，先确认能回放 | [AnyTeleop](https://arxiv.org/abs/2307.04577) 与 [dex-retargeting](https://github.com/dexsuite/dex-retargeting) | 从视觉手势得到目标手关节。先用示例手和相同的 URDF 跑通，再改输入关节索引 |
| 换手后捏合总是差一点 | [AnyDexRT](https://arxiv.org/abs/2607.08341) | 自监督学习指尖对应，用少量人工引导约束任务区域，并用接触分类细化捏合。相机到世界的标定仍需独立处理 |
| 多种手共用一个策略 | [UniDex](https://arxiv.org/abs/2603.22264) | 先将人手示范重定向到机器人手，再由 FAAS 把功能相近的执行器映射到共享维度。保留目标手的解码映射和有效维度，别按数组下标硬拼 |

## 3. 让物体检验手部轨迹

如果有一段第一视角 RGB-D 录像且没有预扫描物体模型，可参考 [EgoAERO](https://arxiv.org/abs/2606.08057)。它结合物体追踪与重建、自运动补偿和接触优化得到手物轨迹，再做两阶段残差学习。接入时先在同一时刻对齐深度和彩色图，检查手遮住物体边缘时的深度空洞。

若只有单目视频，[C2Dex](https://arxiv.org/abs/2608.07045) 把多帧候选触点转到物体规范空间进行聚合。对捏住不滑动的一小段，计算

$$
c_t=R_{WO}(t)^\top\big(p_{W,\mathrm{tip}}(t)-p_{W,O}(t)\big).
$$

同一触点在物体系中应相对稳定。用这一约束修正人手重建，再把目标触点和邻域几何传给机器人手。主动滑动和换指要切开，否则会把有效操作强制锁死。指尖靠近表面只能提供接触候选，是否施力还要补充触觉或物体运动证据。

**读表练习**。C2Dex 表 I 统计执行后物体运动的轨迹成功率。平移阈值固定为 0.10 m，旋转阈值从 1.00 rad 收紧到 0.50 rad，DexYCB 从 26/45 降到 25/45，TACO 从 8/30 降到 7/30。无效或不完整的轨迹计失败。表 III 改用真值手物轨迹作输入，因此不能拿其中的接触误差替代端到端视频结果。[作者仓库](https://github.com/K-Jie/C2Dex_code) 仍将两个核心模块列在发布待办中。

## 4. 可重新采集时怎么选

- [DexUMI](https://dex-umi.github.io/) 用外骨骼引导人手做目标机器人能实现的动作，再把录像中的人手替换为机器人手。优先检查指尖与物体接触处是否被误擦除。
- [RealDexUMI](https://arxiv.org/abs/2606.06033) 由掌侧同构手套发出关节命令，采集和部署共享灵巧手、掌内视觉及指尖触觉组件。保留命令、实测关节和触觉各自的时间戳，仍要验证机械臂工作空间。
- [HandEdit](https://arxiv.org/abs/2608.12122) 区分只编辑手和同时编辑手臂两条评测路线。换外观后，分别核对目标机构、背景、遮挡和物体边缘。图像编辑质量只能检验视觉结果。

## 5. 跟练一次 Allegro 右手回放

按[官方示例](https://github.com/dexsuite/dex-retargeting/blob/main/example/vector_retargeting/README.md)，在独立 Python 环境执行。先用随仓库提供的右手视频，固定同一个关节求解器，第二轮再替换输入。

```bash
git clone --recurse-submodules https://github.com/dexsuite/dex-retargeting.git
cd dex-retargeting
git rev-parse HEAD
python -m pip install -e '.[example]'
cd example/vector_retargeting
python detect_from_video.py --robot-name allegro --hand-type right \
  --retargeting-type dexpilot --video-path data/human_hand_video.mp4 \
  --output-path data/allegro_joints.pkl
python render_robot_hand.py --pickle-path data/allegro_joints.pkl \
  --output-video-path data/allegro.mp4 --headless
```

先读生成结果中的 `meta_data` 与 `data`，再对照原视频和回放视频。第二轮若接入 Open-AoE，应从 MANO 还原关节并核对索引后接入求解器，原始 NPZ 不能直接当作视频输入。

1. **关节顺序**。按 URDF 主动关节名从求解器结果重排到仿真器。选一帧拇指和食指屈曲程度明显不同的动作，保留原始指尖位置作对照。在离线副本里交换拇指与食指的两个关节值，验证正运动学检查能否发现指尖偏移。
2. **时间连续性**。记录原视频帧号、时间、检测成功与否、输出行号。删去中间五帧再回放，确认时间轴保留缺口，缺帧后的样本没有提前。
3. **捏取质量**。用正运动学取指腹点，记录最小间距及发生时刻、超限帧数、有效帧占比。若要判断物体是否被提起，另加物体和动力学仿真，单看手指渲染无法得出结论。

以上命令与练习是复现路径，本站未运行真实数据、渲染或真机试验。论文数字均为作者报告。

---

[专题路线](/Embodied-AI-Roadmap/ego/) · [下一课 · 论文选读](/Embodied-AI-Roadmap/02-data-engineering/ego-reading/)
