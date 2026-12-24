---
title: "Aria Gen2 多设备时钟映射：曝光对齐、世界系对齐与 LeRobot 回读"
description: "从 SubGHz Time Domain Mapping、整数纳秒插值到多目 EGO 训练数据质检：官方接口、反例、CPU 实验及同协议复现"
sidebar:
  order: 19
---

> **核查日期：2026-12-24。** 本课新增的是工程级时钟合同，而不是另一份 VIO 算法清单。依据 [Aria Gen2 硬件说明](https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/device/hardware)、[多序列时间对齐官方教程](https://facebookresearch.github.io/projectaria_tools/gen2/research-tools/dataset/pilot/tutorials/multi_sequences_timestamp_alignment)、[MPS](https://facebookresearch.github.io/projectaria_tools/gen2/ark/mps)、[SDK 更新记录](https://facebookresearch.github.io/projectaria_tools/gen2/ark/client-sdk/changelog)及 [Project Aria Tools](https://github.com/facebookresearch/projectaria_tools)。本站标准库 Python 合成验证已通过；未在 Aria Gen2 真机或真实 VRS 上运行。MPS 算法本身是专有服务，开源读取工具不等于开源 SLAM 模型。

## 1. 为什么“微秒同步”仍然可能导致厘米级误差？

先复习 [EGO 数据处理主课](/Embodied-AI-Roadmap/02-data-engineering/ego-pipeline/)。此前用单设备 DEVICE_TIME 做近邻匹配。本课扩展到两个独立设备，例如头戴多目与外部参考相机，或 EGO 与带独立时钟的动作记录器。

Gen2 有四路 CV 相机、RGB 相机及两路 IMU。官方 SubGHz 机制将接收端的设备时刻映射至广播端的参考时钟，而**不强制让两个相机在同一瞬间触发曝光**。官方硬件示例中，时钟对齐误差测得 2.18 微秒（测量精度 ±5 微秒），但两个所选图像的实际触发时间相差 57.325 毫秒。这两项不能混为一个精度数字，更不能把它们转述成手部定位精度。

![时钟、曝光与空间三个独立合同](/Embodied-AI-Roadmap/diagrams/aria-gen2-clock-system.svg)

*图1：本站重绘。A 是跨时钟映射，B 是曝光配对，C 是世界系对齐；三者有独立质量门。*

| 合同 | 输入 | 输出 | 无法保证的事情 |
| --- | --- | --- | --- |
| 时钟映射 | 同时记录的两域时刻对 | 参考域纳秒 | 实际曝光同步 |
| 图像配对 | 已映射的实际曝光时间、帧编号 | 多目有效观测 | 相机内外参准确 |
| 空间映射 | 标定、设备轨迹、共享空间锚 | 世界系三维点与腕姿 | 独立真值精度 |
| 数据导出 | 上述合同、训练时间网格 | 可回读观测与有效性掩码 | 人类手轨迹是机器人实测动作 |

## 2. 时间域：先保存原始时刻，再构造统一时轴

DEVICE_TIME 是单设备捕获时刻；RECORD_TIME 是 VRS 索引时间；HOST_TIME 是接收/写入链路相关时间，不宜用于几何匹配。多个设备之间使用 SUBGHZ 映射。Gen2 官方教程明确说明映射流只在客户端 VRS 中存在，转换函数应在客户端 provider 上调用，而不是主设备 provider。

给定接收端时刻 $x_k$ 和广播端参考时刻 $y_k$，在连续、严格单调的单个时钟段中，先用局部仿射模型理解漂移：

$$
y=\alpha(x-x_0)+y_0,\qquad
d_{\rm ppm}=(\alpha-1)10^6.
$$

20 ppm 的未补偿相对频差在 600 秒内形成 12 ms 偏差。用纳秒整数保存时间，避免把绝对大时间戳直接转换成 float32 或用 epoch 浮点做相减。独立教学实现用相邻映射对做分段插值：

$$
\hat y=y_k+\frac{(x-x_k)(y_{k+1}-y_k)}{x_{k+1}-x_k}.
$$

$$
\epsilon_{\rm holdout}=y_{\rm heldout}-\hat y(x_{\rm heldout}).
$$

插值端点的训练残差为零不代表准确；应留出时刻对计算 p50/p95/max，并用闪灯或时码板做独立检查。记录广播者 ID、会话 ID、映射版本，跨断电/重启/时钟跳变分段。无映射、超出支持区间或映射间隔太大时拒绝填充。这里的分段插值是本站实现示例，不声称复刻 SDK 私有细节。

## 3. 官方 API：查询时刻不是图像实际时刻

官方 Gen2 Pilot 多序列教程中的 Python 入口如下。先按 [官方代码与教程入口](https://github.com/facebookresearch/projectaria_tools) 下载匹配版本的 Pilot Dataset、安装工具并构建主/客户端数据 provider。下列代码是已读入 host/client VRS provider 后的接口片段，不是完整安装脚本。

~~~python
from projectaria_tools.core.sensor_data import (
    TimeDomain, TimeQueryOptions, TimeSyncMode
)

# host_time_ns 是广播端 DEVICE_TIME；client 是接收端 VRS provider
client_t = client.convert_from_synctime_to_device_time_ns(
    host_time_ns, TimeSyncMode.SUBGHZ)
host_roundtrip = client.convert_from_device_time_to_synctime_ns(
    client_t, TimeSyncMode.SUBGHZ)

# 使用客户端 RGB stream ID；直接在共享时间域请求近邻
image, rec = client.get_image_data_by_time_ns(
    client_rgb_id, host_time_ns,
    TimeDomain.SUBGHZ, TimeQueryOptions.CLOSEST)
actual_ref = client.convert_from_device_time_to_synctime_ns(
    rec.capture_timestamp_ns, TimeSyncMode.SUBGHZ)
delta_ns = actual_ref - host_actual_capture_ns
valid = abs(delta_ns) <= tolerance_ns
~~~

上述实际曝光差要以主设备**实际被选中的**捕获时刻为参照；不是两次 query 都传相同的 host_time_ns 就算对齐。检查 SDK 对缺数据和越界的返回行为，确认记录有效后再访问 rec。先记录原始帧编号和实际捕获时间，避免把查询时刻写成 capture timestamp。CLOSEST、BEFORE、AFTER 分别用于离线配对、因果查询、边界定位；不能把未来图像当在线决策的观测。

## 4. 从曝光误差到腕部误差：用运动自适应门限

![曝光相位与训练网格反例](/Embodied-AI-Roadmap/diagrams/aria-gen2-clock-detail.svg)

*图2：合成示意。两路共享时钟但曝光不同相位；重复最近邻也会产生伪造的零速度。*

在平移速度 $v$、角速度 $\omega$、杠杆臂 $r$ 下，一阶保守估计：

$$
e_{\rm time}\lesssim (v+r|\omega|)|\Delta t|.
$$

为时间误差单独留出 $b$ 米预算时：

$$
|\Delta t|_{\max}=\frac{b}{v+r|\omega|}.
$$

例如 $r=0.4$ m、角速度 1 rad/s、无平移时，10 ms 就可能贡献 4 mm。若另外有 0.5 m/s 平移且时间预算仅 2 mm，则门限约为 2.22 ms。这是上界式教学估计，不是测量保证；rolling shutter 应根据图像行位置和读出时间补偿，具体读出方向与曝光中心要核对设备元数据。

| 阶段 | 门限示例（非作者推荐） | 失败处理 |
| --- | --- | --- |
| 时钟映射 | 独立参考误差 p95 不超过项目预算 | 切段，拒绝无映射区间 |
| 多目几何 | 动态片段按运动速度缩紧曝光差 | 不足两视角则降低可信等级 |
| 训练采样 | 网格间隔、源帧是否复用、最大间隙 | 保留掩码，不造假帧 |
| IMU 预积分 | 实际采样间隔、端点插值、饱和 | 不跨长缺口积分 |
| 在线执行 | 只接受当前或过去观测 | 禁止未来帧泄漏 |

## 5. 世界系对齐是另一个问题

同一时钟不代表同一世界坐标原点。官方 Pilot 数据的 play/walk 多设备序列使用 Multi-Sequence Trajectory 对齐；eat 场景因为视场重叠有限而分别运行 Single-Sequence Tracking，时间可对齐但空间不共系。因此加载两段轨迹前必须确认 MPS 的坐标参考及所属地图。

设客户端设备系 D、自己的地图 C、共同世界 W：

$$
T_{WD}(t)=T_{WC}T_{CD}(t),\qquad
T_{Wwrist}(t)=T_{WD}(t)T_{Dwrist}(t).
$$

没有独立可观测空间变换 $T_{WC}$ 时，不允许把两段的 xyz 直接相减或融合。可选工位 AprilTag、多序列 SLAM 或独立动捕配准；保留配准残差、参考 ID、单位和状态。如果用同一算法产生两路手和头位姿，只能做一致性验证，不可当作独立毫米级 GT。

## 6. CPU 合成验证：四类错误一次查清

~~~bash
git clone https://github.com/saranna-hub/Embodied-AI-Roadmap.git
cd Embodied-AI-Roadmap
python3 examples/aria_gen2_clock_contract_cpu.py
~~~

[脚本源码](https://github.com/saranna-hub/Embodied-AI-Roadmap/blob/main/examples/aria_gen2_clock_contract_cpu.py) 不依赖 GPU、Aria SDK 或第三方库。本次独立本地 Python 运行全部通过：

| 检查 | 结果 |
| --- | --- |
| 20 ppm 仿射时钟偏差，整数纳秒正反向转换 | PASS |
| 断钟、缺少映射、外推 | PASS，拒绝 |
| 57.325 ms 曝光相位反例，2 ms 门限 | PASS，拒绝 |
| 最近邻产生重复原帧 | PASS，发现重复 |
| 0.4 m / 1 rad/s / 10 ms | PASS，4 mm 一阶误差 |

此脚本有意不实现 SDK、视觉重建和硬件时钟精度。下一步在 Pilot 数据和外部闪灯实验复核，分别报告采样匹配误差与独立时钟误差，不得把合成测试称为真机精度。

## 7. LeRobot 回读：一行训练样本必须可追溯

建议在原始数据索引或 sidecar 中保存 capture_device_ns、capture_ref_ns、query_ref_ns、frame_number、stream_id、clock_segment_id、clock_mapping_version、delta_anchor_ns、valid_view、duplicate_frame、world_frame_id、calibration_version。LeRobot 行号和视频索引另存关联；相对训练时间使用同一 episode 原点。整数原始时间不应被相对浮点秒覆盖。

对手腕轨迹定义训练间隔：

$$
\Delta T_t=T_{Wwrist}(t)^{-1}T_{Wwrist}(t+h).
$$

只有首末有效且中间未跨断点、真实时差符合约定、没有重复帧导致伪零速度时才将这段作为有效动作候选。它是人手相对运动，仍需重定向才能进入机器人动作空间。读取第17行，反查原始帧、映射段、曝光差和有效性，再复算相同变换。相关格式见 [MCAP → LeRobot v3](/Embodied-AI-Roadmap/02-data-engineering/mcap-lerobot-v3-temporal-action-contract/)。

## 8. 同协议复现实验与边界

固定设备、录制会话、运动、独立参考和时间网格；只改变一个变量：

| 组别 | 改动 | 应比较 |
| --- | --- | --- |
| A | 直接比较各设备原始时钟 | 漂移曲线、错误匹配率 |
| B | 只补固定 offset | 起末偏差、10分钟漂移 |
| C | 完整时钟映射、曝光门限 | p95 实际曝光差、有效配对率 |
| D | C + 世界系独立锚点 | 静止手转头漂移、腕根误差 |
| E | C/D + LeRobot 回读 | 重复帧率、无效动作率、往返一致性 |

公开资料： [硬件规格](https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/device/hardware) · [VRS读取及时间查询](https://facebookresearch.github.io/projectaria_tools/gen2/research-tools/dataset/pilot/tutorials/vrs_loading) · [多设备时钟与空间对齐](https://facebookresearch.github.io/projectaria_tools/gen2/research-tools/dataset/pilot/tutorials/multi_sequences_timestamp_alignment) · [Timecode Bridge](https://facebookresearch.github.io/projectaria_tools/gen2/ark/device/timecode-bridge) · [Gen1 MPS 手部坐标字段](https://facebookresearch.github.io/projectaria_tools/docs/data_formats/mps/hand_tracking)。Gen1 与 Gen2 的流名、字段和输出版本需分别核对。

[返回 EGO 课程入口](/Embodied-AI-Roadmap/ego/) · [下一步：多目 POEM-v2 与标定反例](/Embodied-AI-Roadmap/03-perception/poem-v2-multiview-hand-source-debug/)。
