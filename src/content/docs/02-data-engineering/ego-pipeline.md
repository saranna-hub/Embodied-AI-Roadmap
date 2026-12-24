---
title: "EGO 数据处理 · 从双鱼眼到 LeRobot v3"
description: "将原始 VRS、IMU、双手关键点对齐成 50 帧样本，做质量检查和回读。"
sidebar:
  order: 2
---

先做一个 5 秒的样本。随便挑出第 17 帧，你应该能找回左右眼原图、这段时间内的全部 IMU 测量，并解释为什么某只手的标签不能参与训练。能做到这三件事，再批量转数据。

本课用 [Project Aria Gen 1 官方 MPS 样例](https://facebookresearch.github.io/projectaria_tools/docs/data_utilities/installation/download_mps_sample_data)。依照该页下载并解压原始 VRS、SLAM 和手部 v2 结果。手部和设备轨迹都是算法估计，可用于调通管线，验证绝对精度还需要独立参考。下列 Python 片段按顺序运行，依赖 NumPy、pandas、projectaria-tools 和支持数据格式 v3 的 LeRobot。完整样例和视频编解码环境需在本机准备。

![双目、IMU、关节标注如何组成一行训练数据](/Embodied-AI-Roadmap/diagrams/ego-packet.svg)

## 1　相机对齐靠曝光时刻

用左侧 SLAM 相机做时间锚。单设备采用 `DEVICE_TIME`，保留 int64 纳秒。MPS 的 `tracking_timestamp_us` 先乘 1000 再关联。写盘的主机时刻会混入传输延迟。换成多设备时，先用同步脉冲或共享时码建立时钟映射，检查开头、中间、结尾的残差，存在漂移时分段拟合。

下面只读取前一小段，把 10 Hz 当作训练采样频率。视觉惯性里程计仍用原始频率。最近邻比较查询点两边的时间戳，超限时保留失败状态。示例给左眼到网格 30 ms、双目间 2 ms、标签到左眼 1 ms 的容差。这些数值用于练习，实际应根据采样间隔、运动速度和允许误差确定。

```python
from pathlib import Path
import numpy as np
import pandas as pd
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain

root = Path("/tmp/mps_sample")
p = data_provider.create_vrs_data_provider(str(root / "sample.vrs"))
assert p is not None
left, right, imu = [p.get_stream_id_from_label(x)
                    for x in ("camera-slam-left", "camera-slam-right", "imu-right")]

def times(stream, seconds=8):
    out = []
    for i in range(p.get_num_data(stream)):
        t = p.get_sensor_data_by_index(stream, i).get_time_ns(TimeDomain.DEVICE_TIME)
        out.append(t)
        if t - out[0] > seconds * 10**9:
            break
    a = np.asarray(out, dtype=np.int64)
    assert len(a) and np.all(np.diff(a) > 0)
    return a

L, R, U = map(times, (left, right, imu))
hands = pd.read_csv(next(root.rglob("hand_tracking_results.csv")))
H = hands.tracking_timestamp_us.to_numpy(dtype=np.int64) * 1000
assert len(H) and np.all(np.diff(H) > 0)

def nearest(a, t, tol_ns):
    j = int(np.searchsorted(a, t))
    i = min((k for k in [j-1, j] if 0 <= k < len(a)), key=lambda k: abs(a[k]-t))
    return i if abs(a[i]-t) <= tol_ns else None

start = max(L[0], R[0], U[0]) + 100_000_000
pairs = []
for t in start + np.arange(50, dtype=np.int64) * 100_000_000:
    i = nearest(L, t, 30_000_000)
    assert i is not None, f"左眼缺帧 {t}"
    j = nearest(R, L[i], 2_000_000)
    assert j is not None, f"右眼缺帧 {L[i]}"
    pairs.append((i, j, nearest(H, L[i], 1_000_000)))
```

若断言触发，定位原始缺口并改选连续窗口。批处理时在断点切段并记下丢弃原因，避免把隔着一段空白的两帧拼成相邻动作。窗口没有有效手标注时，先查看时间范围，再选手出现的窗口。

## 2　IMU 保留整段，图像按需解码

对第 17 帧（索引 16），用 `a, b = np.searchsorted(U, [L[pairs[k][0]] for k in (15,16)], side="right")` 得到区间 `(t₁₅,t₁₆]` 的原始 IMU 索引 `[a,b)`。逐条保留三轴角速度、加速度、单位及时间，检查最大间隔和饱和。真正做预积分时还要取包围区间端点的测量，插值到边界并按实际时差积分。Aria Gen 1 的惯性测量精校涉及工厂时间偏移和半个采样周期，先确认 SDK 已做过哪些处理。原始索引可追溯，不能直接等同于精校时间。

解码 VRS 用下文的 `get_image_data_by_index`。导入其他设备的 MP4 时，按展示时间戳 PTS 与 time_base 恢复时间，另存曝光时刻映射。含 B 帧的视频，解码顺序可能与展示顺序不同。抽查首、中、尾三段有无重复、跳帧和颜色通道颠倒。

## 3　先把指尖画回原图，再做拼接

Aria 手部 v2 的第 0 点是拇指尖，1 是食指尖，5 是腕关节，20 是掌心。先取同一行的设备系三维点，单位为米。约定 `T_A_B` 把 B 系坐标变换到 A 系。用相机标定算 `p_C = inverse(T_D_C) · p_D`，再用该镜头的鱼眼投影函数求像素。设备在世界中的位姿为 `T_W_D`，因此 `T_W_wrist = T_W_D · T_D_wrist`。手腕的旋转要从腕部变换读取，单个腕关节点只给位置。

左右眼各画同一时刻的骨架，抽查边缘、快速转头和双手交叉。画面旋转或裁剪后，像素坐标也要施加相同变换。单眼始终偏向一侧时检查外参方向，越靠边偏得越多时检查畸变模型，快速运动才错位时先查时间戳。

全景预览可以从目标球面像素反查单位射线，旋转到各相机后投影采样，重叠区按离光轴的角度加权。不同光心带来视差，近手容易重影。训练保留各路原图、标定和有效区域，预览图单独保存。若必须对近处手做无重影拼接，先估深度再进行三维重投影和遮挡判断。

## 4　分开记录身份、可见性和标签有效性

| 字段 | 如何填 | 典型误用 |
|---|---|---|
| owner、side、track_id | 区分佩戴者、旁人、未知，记录解剖学左右手与轨迹编号 | 依据画面左右重排，两手交叉就换人 |
| visibility[view] | 对每个视角记录可见、遮挡、出画或未知 | 仅凭跟踪失败认定出画 |
| present、usable、source | 标注存在、训练可用、来源分别保存 | 把插值结果当作测量值 |

MPS 面向佩戴者，旁人的手需要额外标注。置信度为 −1 表示该手数据缺失。投影落在有效视野内只表明几何上可能可见，仍可能被物体遮挡。下例仅演示有无可解析的 21 点标注。正式训练还要根据人工复核集校准置信度阈值，按遮挡和误差生成独立的可用掩码。

## 5　写入 LeRobot v3 后重新打开

这里写两个视频流、设备系双手关节和存在掩码。关节按左手、右手、点号、xyz 展平。两路单通道图复制成三通道以适配视频编码。原始纳秒时间、IMU 区间和标签行号单独存放，避免训练时间轴丢失来源。人类示范没有对应的机器人控制指令，保留观测数据即可。

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

def image(s, i):
    a = p.get_image_data_by_index(s, i)[0].to_numpy_array()
    assert a.ndim == 2 and a.dtype == np.uint8
    return np.repeat(a[..., None], 3, axis=2)

def labels(h):
    xyz = np.zeros((2, 21, 3), np.float32)
    present = np.zeros(2, np.float32)
    if h is not None:
        row = hands.iloc[h]
        for n, side in enumerate(("left", "right")):
            if not 0 <= row[f"{side}_tracking_confidence"] <= 1:
                continue
            pts = np.array([[row[f"t{c}_{side}_landmark_{k}_device"]
                             for c in "xyz"] for k in range(21)], np.float32)
            if np.isfinite(pts).all():
                xyz[n], present[n] = pts, 1
    return xyz.ravel(), present

repo, dst = "local/ego-practice", Path("ego-practice-v3")
assert not dst.exists()
shape = image(left, pairs[0][0]).shape
features = {f"observation.images.{s}": dict(dtype="video", shape=shape,
            names=["height","width","channels"]) for s in ("left","right")}
for key, size in [("joints", 126), ("present", 2)]:
    features[f"observation.{key}"] = dict(dtype="float32", shape=(size,), names=None)
ds = LeRobotDataset.create(repo_id=repo, root=dst, fps=10, features=features)
audit = []
prev = start - 100_000_000
for k, (i, j, h) in enumerate(pairs):
    x, m = labels(h)
    a, b = np.searchsorted(U, [prev, L[i]], side="right")
    audit.append([0, k, i, j, L[i], R[j], a, b, -1 if h is None else h])
    prev = L[i]
    ds.add_frame({"observation.images.left": image(left, i),
                  "observation.images.right": image(right, j),
                  "observation.joints": x, "observation.present": m,
                  "task": "观察第一视角下的双手运动"})
ds.save_episode()
ds.finalize()
pd.DataFrame(audit, columns="episode frame li ri left_ns right_ns imu_a imu_b hand_row".split()
             ).to_csv("ego-practice-index.csv", index=False)
reader = LeRobotDataset(repo_id=repo, root=dst)
assert len(reader) == 50
for k in (0, 16, 49):
    f = reader[k]
    x, m = labels(pairs[k][2])
    np.testing.assert_allclose(f["observation.joints"], x)
    np.testing.assert_array_equal(f["observation.present"], m)
    assert tuple(f["observation.images.left"].shape) == (3, *shape[:2])
```

多条示范每条调用一次 `save_episode()`，全部写完调用一次 `finalize()`。v3 的视频和 Parquet 文件可容纳多条示范，读取时使用元数据中的区间。如果所用版本要求 action 字段，先核实读取器是否支持纯观测集，禁止把腕轨迹填成机器人实测动作。缺失位置上的零仅用于占位，统计均值、方差和计算损失时都要排除。将源文件校验值、标定版本、SDK 版本、手部模型与逐段质检结果写入独立的 `meta/qc.json`，并保留源 VRS。以上为教学代码，尚未在该样例上实跑。

## 6　验收练习

将右眼时间戳整体延后 8 ms 再配对。对原本精确同步的双目序列，2 ms 门限应拒绝错配。若仍能导出完整片段，检查是否按数组下标绑定，或使用了旧缓存。再将一帧左手置信度改成 −1，重算标签，确认右手未变，左手掩码为 0。若原本 50 帧左手均有效，该手覆盖率应从 100% 变成 98%。

最终为每段报告原始应采帧数、左右眼配对率、左右手分别可用率、双手同时可用率、最长连续缺失、IMU 最大间隔与重投影误差分位数。手部标注回投自身图像只能检查几何和时序的一致性，绝对位置与旋转仍要另测。

## 原始资料

- [VRS 读取接口](https://facebookresearch.github.io/projectaria_tools/docs/data_utilities/core_code_snippets/data_provider) · [设备时间](https://facebookresearch.github.io/projectaria_tools/docs/data_formats/aria_vrs/timestamps_in_aria_vrs) · [IMU 时间补偿](https://facebookresearch.github.io/projectaria_tools/docs/tech_insights/temporal_alignment_of_sensor_data)
- [鱼眼相机模型](https://facebookresearch.github.io/projectaria_tools/docs/tech_insights/camera_intrinsic_models) · [手部字段、腕姿和关节顺序](https://facebookresearch.github.io/projectaria_tools/docs/data_formats/mps/hand_tracking)
- [LeRobot 数据集 API](https://huggingface.co/docs/lerobot/en/api/datasets) · [v3 文件结构和写入结束处理](https://huggingface.co/docs/lerobot/v0.5.0/lerobot-dataset-v3)

---

[专题路线](/Embodied-AI-Roadmap/ego/) · [下一课 · 头戴定位与失跟排查](/Embodied-AI-Roadmap/03-perception/ego-head-tracking/)

## 2026-12-24｜跨设备时钟进阶

[Aria Gen2 多设备时钟、曝光及世界系对齐](/Embodied-AI-Roadmap/02-data-engineering/aria-gen2-clock-exposure-world-contract/)。按时钟映射→实际曝光差→空间参考三道质量门排查，保留重复帧、映射缺口及原始纳秒索引；附标准库 CPU 验证与真实数据对照设计。
