---
title: "EGO 视频解码进阶：VFR→CFR 帧血缘、LeRobot v3 回读与侧车防错"
description: "从 PTS/time_base、逐帧曝光映射、CFR 补帧、视频偏移、双手标签 join 到 MP4 实际编解码负例"
sidebar:
  order: 25
---

> **2026-12-30 工程课程，不是新论文。** 依据 [FFmpeg fps 滤镜](https://ffmpeg.org/ffmpeg-filters.html#fps)、[PyAV 时间定义](https://pyav.org/docs/stable/api/time.html)、[LeRobot 视频读取源码（固定 bba596a）](https://github.com/huggingface/lerobot/blob/bba596a450a12705ae1641bd7e42354af137d54f/src/lerobot/datasets/video_utils.py)、[EgoExplorer 数据生产文档第10章](https://internrobotics.github.io/EgoExplorer-Guidelines/en/10_lerobot_v3/)；参考 [ACE-Ego-Hand-Pipeline 侧车说明](https://github.com/julien-blanchon/ACE-Ego-Hand-Pipeline/blob/main/docs/lerobot.md)。后两者的完整实现和真实数据未在本站运行。本文独立合成测试实际用 FFmpeg 编解码小 MP4，并不声称已经运行 LeRobot 完整数据集。

前置：[MCAP→LeRobot 时序与动作契约](./mcap-lerobot-v3-temporal-action-contract/) → [Aria Gen2 曝光对齐](./aria-gen2-clock-exposure-world-contract/) → [Kalibr 时间外参](./kalibr-offset-observability-contract/)。本课专门解决它们之后的一个漏洞：**视频时钟和行数都对了，像素可能仍然来自错误的曝光。**

## 1. 为什么 30 FPS 的视频也可能没有 30 Hz 真实观测？

压缩视频中，解码顺序与呈现顺序可能不同；B 帧尤其容易暴露把 packet DTS 当成曝光的错误。PyAV 中 time_base 是有理数，PTS 是计数：

$$
t_{\rm media}=p_{\rm pts}\frac{n_{\rm tb}}{d_{\rm tb}}.
$$

例如 PTS=3000、time_base=1/90000 对应 33.333 ms。这个是媒体时间，不是相机物理时钟。原始曝光时间 $e_i$ 应从采集元数据恢复，经独立时钟映射进入统一时间域。若源只有视频 PTS 而没有曝光锚点，无法证明亚毫秒级真实同步。

![从解码到标签回读的双时间轴](/Embodied-AI-Roadmap/diagrams/ego-video-lineage-system.svg)

图1｜蓝色为容器/播放时间，绿色为原始物理观测。两条链都要检查。不要用重编码产生的时间替换原始曝光。

## 2. 重新编码的本质是时间网格上的帧选择

FFmpeg 的 fps 滤镜通过丢帧或复制帧达到固定帧率；start_time、round 和 eof_action 会影响首尾。它不保证传感器每个网格点真实采集过一次。EgoExplorer 文档报告其原始可变帧率视频与目标时间差可达约25ms，因此进行严格30fps重编码并做行数和网格检查。这是该项目的实践，不是通用数据必然具有同样误差。

定义目标网格和因果帧选择：

$$
g_k=t_0+k/f,\qquad
i_k=\max\{i:e_i\le g_k\},\qquad a_k=g_k-e_{i_k}.
$$

仅当帧存在、质量合格且年龄 $a_k\le\tau$ 时输出有效标记；允许为保持文件结构暂时写入旧像素，但必须将其标为失效。离线最近邻可改为 $\arg\min_i|e_i-g_k|$，但它可能选未来帧，不能直接用于在线策略因果输入。二者应有不同的 mode。

| k | 网格 (ms) | 源帧 ID | 原始曝光 (ms) | 年龄 (ms) | 有效（20ms 示例门限） |
|---|---:|---:|---:|---:|---|
| 0 | 0 | 10 | 0 | 0 | 是 |
| 1 | 33.333 | 11 | 33.333 | 0 | 是 |
| 2 | 66.667 | 11 | 33.333 | 33.333 | 否，保持上一帧 |
| 3 | 100 | 13 | 100 | 0 | 是 |
| 4 | 133.333 | 14 | 133.333 | 0 | 是 |

输出 MP4 仍有5帧且网格完全合法。真实新鲜观测覆盖率只有 $4/5=80\%$。在 0.6 m/s 的手部运动下，第2行时差对应一阶位置错配约20mm。20ms 是教学值，不是建议直接用于毫米级定位的门限。

![CFR 有效 PTS 仍掩盖丢帧的反例](/Embodied-AI-Roadmap/diagrams/ego-video-lineage-detail.svg)

图2｜独立合成序列；原始 12 号帧缺失。编码中的重复图像不能被当成新的传感器测量。

## 3. 从多目曝光到手部 3D 标签：分别检查每一视角

在第 k 个网格，各视角选到曝光 $e_{k,v}$。定义相机间实际时间跨度：

$$
s_k=\max_{v\in V_k} e_{k,v}-\min_{v\in V_k}e_{k,v}.
$$

不能因为两路 MP4 的 PTS 完全相等就认为 $s_k=0$。几何质量门限应由速度、旋转和误差预算决定，例如一阶保守估计

$$
E_{\rm time}\lesssim (v+r|\omega|)s_k.
$$

多目三角化在小视差时会放大错时误差，因此这不是严格的最终三角化误差上界；需配合[射线三角化与透视裁剪](../03-perception/fisheye-hand-ray-perspective-crop/)的视差、正深度和重投影检查。拼接图用于观看或语义模型可以另做，但手关键点几何必须有原视角、原曝光及可逆投影定义；不要把拼接图直接当成单针孔图。

## 4. LeRobot v3 读回到底保证什么？

当前固定版本视频工具提供 PyAV 与 TorchCodec。PyAV 跳到先前关键帧并向前解码，利用已解码帧的 PTS 与查询时间的绝对差选择最近帧，并按 tolerance_s 拒绝过远匹配；TorchCodec 路径根据平均 FPS 计算候选索引，再用解码得到的 PTS 校验误差。源码使用 float64 做时间差比较，避免长视频绝对时间在 float32 精度下量化。上述只是视频读取一致性，不是源曝光或帧内容一致性。

v3 可将多个 episode 放进一个 MP4。每次查询需以该 episode 的视频起点偏移换算：

$$
t_{\rm query}=t_{\rm file,start}^{(e,v)}+k/f .
$$

上述为接口语义，字段名及偏移定义必须按安装版本 meta/episodes 的真实 schema 校验，不要把它当作所有版本唯一实现。不同视角可能位于不同视频文件或偏移。

- 解码输出典型形状为 [N,3,H,W]；RGB 归一化与 uint8 选项需看版本。
- 视频 tolerance 是读取媒体帧的容差；真实曝光年龄门限是另一套质量指标。
- 若真实源丢帧，切勿通过放宽 tolerance 让所有数据“通过”。
- 训练前随机回读第一、中间、最后及相邻 episode 的边界；比较原始可追溯 ID，而不是仅检查张量大小。

## 5. 数据接口：将物理来源与训练索引分开

推荐自定义 sidecar（不是 LeRobot 标准强制字段），每一行、每一视角写：

| 字段 | 类型 | 作用 |
|---|---|---|
| dataset_revision, source_clip_id, episode_index, index, frame_index | str/int | 防止跨数据版本和任务串行 |
| video_key, video_file_id, file_pts, time_base_num, time_base_den | str/int | 定位真实编码帧 |
| source_frame_id, exposure_ns, clock_map_version | int/str | 追溯原始观测 |
| grid_ns, age_ns, repeated, image_valid | int/bool | 标记保持、错时 |
| calib_id, crop_transform_id | str | 鱼眼投影与裁剪 |
| hand_side, track_id, pose_valid, is_imputed | str/bool | 双手标签的身份及测量/预测区别 |

索引相同不代表像素相同。重采样、删除/重排帧或重编码后，旧的手部估计结果必须按 revision、源帧和几何变换验证；不允许仅凭 index 直接拼接。ACE-Ego-Hand-Pipeline 文档提供按数据集 index 写侧车的示例；这里增加的 revision/source_id 是本站建议防错项。若标签是 3D 世界坐标，还需关联头姿与标定版本。

建议保持 raw 不可变，输出目录原子写入，完成行数、键唯一性、图像与标签一致性检查后再发布 manifest。缺帧要么保留并 mask，要么重新切段重建所有媒体与索引。不能只删 Parquet 行而保留旧视频。

## 6. 实际可运行的 CPU 负例

[完整脚本](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/ego_video_lineage_cpu.py) 仅依赖 Python 标准库、FFmpeg/ffprobe 及 libx264rgb。生成 16x16 RGB 合成帧，每个像素带源 ID，明确选择因果保持策略后编码为无损 MP4，再用 ffprobe 取实际整数 PTS 和 time_base，解码原始像素，断言帧 ID 完全匹配。

~~~bash
python examples/ego_video_lineage_cpu.py
~~~

本地运行输出：

~~~text
PASS exact grid and stale hold rejection; physical coverage 4/5
PASS index reorder, duplicate, stale revision, cross-episode and source swap checks
PASS actual CFR MP4 PTS and lossless pixel IDs: [10, 11, 11, 13, 14]
PASS ALL: EGO video lineage synthetic contracts
~~~

此脚本不复现 FFmpeg fps 滤镜所有舍入细节；它验证一种明确的因果映射。生产有损视频不能直接比较像素哈希；应使用可信原始帧索引、可追溯测试标记和允许压缩误差的内容检查，不能把合成无损 fixture 的哈希结论照搬。

实际文件排查命令：

~~~bash
ffprobe -v error -select_streams v:0 -show_frames -show_streams \
  -show_entries frame=pts,best_effort_timestamp,pkt_dts:stream=time_base,avg_frame_rate \
  -of json input.mp4 > probe.json
~~~

再通过实际 writer/reader 验证训练视图。不要仅依靠 avg_frame_rate 或 nb_frames；逐帧解码和 sidecar 关联是独立检查。

## 7. 同协议实验与验收

| 条件 | 固定条件 | 主要指标 |
|---|---|---|
| A 原始 VFR 直接按 index | 同源视频与真值 | 图像/标签错配、读回失败率 |
| B CFR 无血缘 | 相同 FPS/编码 | 媒体 PTS 合格率、物理观测覆盖率 |
| C CFR + 源帧血缘 | 相同原始曝光 | 重复率、年龄 P95、跨视角时间跨度 |
| D C + 标签 revision 联合校验 | 同一手模型/标定 | 错配拒绝率、世界系腕误差 |
| E 重编码/剪辑后重跑 | 原始 clip 与固定评测集 | 边界串帧数、旧标签混入率 |

真实设备需补测 B 帧、VFR、重连、滚动快门、视角缺失和长录制 seek；同一任务按源 clip 切分训练/验证。质量报告需同时记录总目标帧数、有效帧数、真实新增曝光数、拒绝原因及所用算法/解码器版本。只有媒体回读通过，不得把它写成手部位姿精度通过。

**应用结论：** 将读取、同步和几何有效性做成不同的门控，能避免坏像素被当作新观测进入手部网络、VLA 或技能标注。真实 LeRobot dataset 创建、不同 decoder 同协议测试及物理动捕复测尚未执行。
