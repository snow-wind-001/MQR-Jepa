# CLEAR-LeWM v0.8 的逐任务复核

[方案和独立停止检查](mqr_jepa_clear_protocol.md)与原始 E1 协议分开。固定进度环以第一次实际预测误差修正第二段控制。Direct、仅记录和进度环的源权重、任务、动作历史、初始状态及查询预算相同。每一行在两套划分均完成后复算两次。每个标准各含三份权重和三套清单，每套 100 个起点，保留公开清单的重复来源。选择摘要为 `ba1a8d5130bf8964ea726efac095c6f83c8487c7d49ce594ab0ce5d17a147be3`。

| 任务和标准 | Direct / 900 | 进度环 / 900 | 真实重规划 | 挽救 / 损失 | 净差（百分点） | 条件来源区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| [PushT Strict](results/mqr_jepa_v4/route_a/clear_v08/pusht/strict/summary.json) | 734 | 734 | 329 | 0 / 0 | 0 | [0, 0] |
| [PushT Moderate](results/mqr_jepa_v4/route_a/clear_v08/pusht/moderate/summary.json) | 813 | 812 | 257 | 0 / 1 | −0.11 | [−0.34, 0] |
| [TwoRoom Strict](results/mqr_jepa_v4/route_a/clear_v08/tworoom/strict/summary.json) | 852 | 848 | 389 | 1 / 5 | −0.44 | [−1.01, 0] |
| [TwoRoom Moderate](results/mqr_jepa_v4/route_a/clear_v08/tworoom/moderate/summary.json) | 880 | 876 | 155 | 0 / 4 | −0.44 | [−1.01, 0] |
| [Reacher Strict](results/mqr_jepa_v4/route_a/clear_v08/reacher/strict/summary.json) | 700 | 682 | 325 | 31 / 49 | −2.00 | [−4.35, +0.22] |
| [Reacher Moderate](results/mqr_jepa_v4/route_a/clear_v08/reacher/moderate/summary.json) | 565 | 555 | 405 | 34 / 44 | −1.11 | [−3.36, +1.23] |
| [Cube Strict](results/mqr_jepa_v4/route_a/clear_v08/cube/strict/summary.json) | 789 | 789 | 339 | 0 / 0 | 0 | [0, 0] |
| [Cube Moderate](results/mqr_jepa_v4/route_a/clear_v08/cube/moderate/summary.json) | 900 | 900 | 48 | 0 / 0 | 0 | [0, 0] |

剔除预先标注的 E1、开发和选型来源后，PushT 两套标准从 669/822、743/828 变为 669/822、742/828。TwoRoom 从 729/774、751/768 变为 726/774、748/768。Reacher 从 628/801、514/801 变为 613/801、499/801。公开模型训练时是否见过这些来源不能由此判定。

PushT 中交换写入、累加、只看末点和原序方案的完整成功数均为严格 734、中等 812。复核确认逐回合成败相同，无法据此断言逐条动作一致。Reacher 在严格划分的 325 次重规划中既有 31 次挽救，又有 49 次损失。中等划分按关节角，严格划分按末端距离，同时清单起点也有变化。两套成功率不应合并或当成同一物理事件的阈值扫描。四个任务的八行比较中，五行净损失，三行逐回合同成败。

Cube 剔除上述来源后，两种控制器同为严格 700/801、中等 801/801。严格组仍有 111 个失败组合，339 次重规划仅 21 次改变了实发命令。中等组 48 次中有 11 次改变，原版已全部成功。没有成败翻转，重抽区间退化到零，不能据此推断总体等效。Cube 首次运行在已生成 40 项时退出，退出码为 143。继续使用同一选择摘要，逐项核对已有记录并补齐 54 项，再完整运行两次独立复核。

## Reacher 的干预幅度

[逐回合诊断](results/mqr_jepa_v4/route_a/clear_v08/reacher/mechanism.json)重新计算了第二次求解时的门、旋转平面、实际发出命令和物理命中。Strict 按末端与目标相距不超过 0.01 米连续两步，Moderate 按肩部周期化、肘部直接比较的最大关节误差小于 0.05 弧度一次。两套标准都用同一个 Mesa 后端。

| 指标 | Strict | Moderate |
|---|---:|---:|
| 真实重规划 / 触发 / 动作改变 | 325 / 325 / 325 | 405 / 405 / 405 |
| 转角达到 0.525 弧度上限 | 221 | 292 |
| 上限组救 / 损 | 23 / 34 | 23 / 35 |
| 未达上限组救 / 损 | 8 / 15 | 11 / 9 |
| 到达误差和负剩余目标的余弦中位数 | .9997 | .9997 |
| 把误差换成负剩余目标后，首次意图修正的相对差中位数 | .0059 | .0054 |
| 共同执行时段内的相对命令差中位数 | .9376 | .9638 |

共同执行时段从第 26 步开始，到较早停止的策略为止。相对命令差为两个动作数组之差的范数除以 Direct 的范数。控制器看不到仿真物理距离。两套标准的到达误差几乎沿着负剩余目标，且门控对全部重规划放行，表明该门未能挑出需要纠偏的回合。按角度分组是事后分析。未触顶组在 Strict 下同样净损失，不能断言仅降低上限便能解决问题。更换后端对开发起点的强烈影响见[渲染核查](mqr_jepa_reacher_results.md)。本项未在同一 CLEAR 清单改变后端，因而无法拆分两者的因果作用。

## 复核

使用[主实验环境](mqr_jepa_v4_route_a_control.md)，在根目录按任务调用下列命令。原始轨迹和各自请求记录均须保留。

```bash
sha=ba1a8d5130bf8964ea726efac095c6f83c8487c7d49ce594ab0ce5d17a147be3
for task in pusht tworoom reacher cube
do
    "$V" analysis/mqr_jepa_clear_audit.py --task "$task" --selection "$sha" --verify
done
"$V" analysis/mqr_jepa_clear_reacher.py --verify
```
