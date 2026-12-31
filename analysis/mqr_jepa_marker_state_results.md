# 只存首段正交环末键能节省多少

[方案](mqr_jepa_marker_state_protocol.md) · [紧凑适配器](../mqr/jepa/marker_state.py) · [交替计时](../experiments/mqr_jepa_marker_state.py) · [复算](mqr_jepa_marker_state.py) · [原始计时](results/mqr_jepa_v4/route_a/e1_development/secants/marker_state/timing/first.json) · [第二遍](results/mqr_jepa_v4/route_a/e1_development/secants/marker_state/timing/repeat.json) · [汇总](results/mqr_jepa_v4/route_a/e1_development/secants/marker_state/timing/audit.json) · [复核凭据](results/mqr_jepa_v4/route_a/e1_development/secants/marker_state/timing/audit.verified.json)

正交环分配后段动作时，只需首段末键与后段各前缀的内积。双精度末键含 193+D 个数，D 为动作宽度。两轴单槽从首段的 5,217 字节降到 **1,969 字节**，减少 62.3%。二次规划后的两种实现都占 441 字节。这里计入了名义命令副本、目标核验与槽位等常驻数值缓冲，未计上游模型、审计记录、Python 对象和临时工作区。每个槽在首段都要预先计算，即使它之后会提前结束。基于完整历史的 lag 对照存储五个事件，改用双精度键反而占用更多。

## 原适配器与紧凑版同批计时

每轮交替方法顺序，预热四次，每个条件测 24 次，重复两遍。表中时间单位为毫秒，合计覆盖两次准备和 50 次分发，未计 JEPA 和仿真。P50 和 P95 基于合并的 48 次，差值按同轮相减再取中位。重复的输入来自接线来源，不能算成 48 个独立任务。Cube 在这批接线样本中未进入第二次求解。

| 任务与槽位 | 原环 P50 / P95 | 紧凑环 P50 / P95 | 同轮差值中位 | 紧凑环较快次数 | 紧凑版统一斜坡 P50 |
|---|---:|---:|---:|---:|---:|
| PushT 1 | 21.72 / 39.67 | 12.07 / 25.90 | −10.22 | 47/48 | 8.12 |
| TwoRoom 1 | 25.47 / 128.44 | 13.37 / 51.77 | −11.73 | 46/48 | 8.57 |
| TwoRoom 6 | 91.08 / 220.17 | 33.83 / 71.66 | −55.32 | 48/48 | 29.89 |
| Reacher 1 | 24.11 / 49.04 | 12.78 / 29.95 | −11.01 | 46/48 | 8.75 |
| Reacher 7 | 109.05 / 174.25 | 39.63 / 102.93 | −64.18 | 47/48 | 33.66 |

两轮记录结束时系统一分钟平均负载为 47.0 和 47.3。计时方法和[旧单独测量](mqr_jepa_marker_cost_results.md)的采样时段不同，只比较本表同轮结果。紧凑版本同时改变 RGB 极值计算和输入检查，统一斜坡也明显加速。时间差不能单独归因于首段末键。P95 与中位数相差较大，不能由此推算真机控制频率。

## 已发现的可复现性边界

计时批次中的完整命令和诊断量一致。推广到包含提前停止的 16 槽批次后，TwoRoom 首批的原全字段核验在时间权重处失败。首段 16 行预先计算、次段取存活的 4 行，与原版只对 4 行重算，末键最大差约 1.11×10⁻¹⁶，时间权重最大差约 7.11×10⁻¹⁵。本批 float32 动作一致。[补充核查](mqr_jepa_marker_precision_protocol.md)区分完整后段计划与真实执行，单列各字段差异。原版继续用于控制复测。

在每项任务的 768 个开发来源中，按首段早停只比较实发。后段对每个仍活跃的槽比较 25 条完整请求，不使用成功标签截断计划。下表按主环统计，已通过[两次采集](../experiments/mqr_jepa_marker_precision.py)和[两次独立核算](mqr_jepa_marker_precision.py)。

| 任务 | 首段实发 | 重规划来源 | 后段计划条数 | 末键不同的来源 | 时间权重不同的来源 | 准入或请求不同 |
|---|---:|---:|---:|---:|---:|---:|
| [TwoRoom](results/mqr_jepa_v4/route_a/e1_development/secants/marker_precision/tworoom/audit.json) | 9,199 | 79 | 1,975 | 22 | 17 | 0 |
| [PushT](results/mqr_jepa_v4/route_a/e1_development/secants/marker_precision/pusht/audit.json) | 16,383 | 182 | 4,550 | 68 | 51 | 0 |
| [Reacher](results/mqr_jepa_v4/route_a/e1_development/secants/marker_precision/reacher/audit.json) | 13,028 | 356 | 8,900 | 82 | 56 | 0 |

三组共 2,304 个来源，617 个进入重规划。八种时间分配的命令和准入均逐位一致。五种分配出现浮点差异，包括主环、交换、即时、累加、完整滞后。主环时间权重最大差 1.42×10⁻¹⁴，Reacher 上为 1.07×10⁻¹⁴。两种批量下原始事件全部相同，在同一后段分别读取两种末键可以逐位重现各自的时间权重。证据定位到首段编码，未把它归给某一条 GPU 指令。不能据此保证对所有输入的命令等价。
