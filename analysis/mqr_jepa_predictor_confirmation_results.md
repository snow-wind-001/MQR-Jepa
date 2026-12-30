# 多步预测记忆没有在新增 PushT 起点上提高成功率

[两批开发对照](mqr_jepa_predictor_control_results.md)各净增 6 次，换到预先安排的 2,400 个来源后，三份冻结权重合计从 **6,379/7,200 降至 6,375/7,200**。交换两次写入使 6,356 个组合的实发命令发生变化，却没有翻转任何一次最终成败。公开复跑中也未见收益。这组证据不支持把开发组的小幅上升归因于正交历史或写入次序。

## 完整 50 步内首次达标

唯一主比较为[新增来源](mqr_jepa_predictor_confirmation_protocol.md)上 multi_ring 减 Direct。两者读取相同初始 RGB、目标和已有五条命令，用各自的已执行命令和真实画面重规划。各次求解保持 2 次视觉编码、5 次动作头、5 次预测和 11 次动作编码，不搜索候选。额外小模块在 4,096 条片段上训练，运行中不更新。调用次数相等不能推出训练或部署成本相等。

| 方案 | [公开复跑](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/confirmation-published/scores.json) / 900 | [新增来源](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/confirmation-novel/scores.json) / 7,200 | 新增来源，权重 0、42、3072 各 / 2,400 |
|---|---:|---:|---|
| 原版 Direct | 788 | 6,379 | 2,117、2,131、2,131 |
| 关闭全部改动 | 788 | 6,379 | 2,117、2,131、2,131 |
| **多步预测环** | **788** | **6,375** | **2,115、2,128、2,132** |
| 同权重，每块重置 | 790 | 6,375 | 2,116、2,128、2,131 |
| 同权重，交换第二、三次写入 | 788 | 6,375 | 2,115、2,128、2,132 |
| 同权重，仅读当前 q | 790 | 6,383 | 2,117、2,131、2,135 |
| 独立训练短记忆 | 786 | 6,382 | 2,118、2,131、2,133 |
| 独立旋转平面 | 788 | 6,375 | 2,117、2,129、2,129 |
| GRU | 788 | 6,374 | 2,115、2,128、2,131 |
| 低秩线性 | 789 | 6,377 | 2,118、2,128、2,131 |

- 新增来源的多步环挽救 26 次、损失 30 次。完整成功率从 88.60% 到 88.54%，净差 −0.056 个百分点。前后各 1,200 个来源的净差为 −1 和 −3 次，三个权重分别 −2、−3、+1 次。按来源整体联合重抽 10,000 次，固定权重下 95% 区间为 [−0.278, +0.153] 个百分点。未达到[登记](mqr_jepa_predictor_confirmation_registration.md)中的一致改善条件。按权重双侧精确符号翻转 p=.50，按来源合计后为 24 胜、26 负、2,350 平，[来源检验](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/confirmation-novel/source_signs.json) p=.704。数据也不足以断言方法普遍有害。
- 公开复跑同为 788/900，原序环挽救 5 次、损失 5 次。三个权重净差 +1、−3、+2，p=1。300 个起点实际来自 299 个来源，按来源配对为 4 胜、4 负、291 平，区间 [−0.660, +0.557] 个百分点。原版和原序环均用上游 World 实跑并与原生分叉逐项核对，Direct 与原 E1 记录相同。新增组只用同一原生仿真和接口复核。二者不合并。
- 新增来源共改变 7,073 条实发序列，最早在第 6 步。原版前 25 步命中 5,409 次，环为 5,382 次。含失败者的总命令从 177,871 增至 178,191。公开组改变 897 条，前 25 步命中从 663 增至 670，总命令从 22,722 增至 22,754。两组均在首次达标时停止，分母包括所有未干预和已早停的起点。

## 历史与顺序没有通过机制检验

- 在新增组，原序环和同权重重置实际改变 6,761 条命令序列，相互挽救 9 次、损失 9 次。相对交换写入的 6,356 条变化逐条同成败。公开组交换写入改变 795 条，同样无一翻转。历史能改变动作，在这些起点上没有显示出稳定的成功收益。
- [单独登记的当前输入读出](mqr_jepa_predictor_current_protocol.md)保留同权重 q，去掉当前旋转和跨步记忆两项。原序环相对它在[新增组](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/confirmation-novel/current.json)救 11 损 19，三个权重分别少成功 2、3、3 次。当前读出相对 Direct 救 24 损 20，净增全部来自权重 3072。不能事后改用当前读出来认领主比较。重置仅去掉早期写入，和只读 q 的干预含义不同。
- 原序与独立短记忆在新增组的净差为 −7，和独立旋转平面为 0，和 GRU 为 +1，和低秩为 −2。两组的六项结构对照按权重检验，Holm 校正后均为 1。三个权重的双侧精确检验最小 p=.25，无法排除小幅真实效应。来源区间只描述固定这三套模型时的起点波动。未把上千个回合当作重新训练。

## 范围和复算

此前的部分尺度计算读过整列动作。新增来源使用排除它们的 4,852 来源尺度，额外训练窗口与控制来源按回合编号分离。无法据此证明原版预训练从未使用这些录像。[公开登记及边界](mqr_jepa_predictor_confirmation_registration.md)说明两种尺度与既往读取。此次没有为剩余 1,200 个来源指定用途，也没有以这一项局部比较替代[四项 E1](mqr_jepa_e1_results.md)。没有跨回合学习、增环或硬件动作。

主流程、原生控制、独立复算、附加当前读出及来源配对均已完成重复核验。运行既有环境下的以下命令可以重查原记录。

```bash
for group in published novel; do
    folder="analysis/results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/confirmation-$group"
    selection=$(sha256sum "$folder/design.json" | cut -d' ' -f1)
    auxiliary=$(sha256sum "$folder/auxiliary.json" | cut -d' ' -f1)
    "$V" analysis/mqr_jepa_predictor_confirmation.py "$group" --selection "$selection" --verify
    "$V" analysis/mqr_jepa_predictor_current.py "$group" --selection "$selection" --verify
    "$V" analysis/mqr_jepa_predictor_source_signs.py "$group" --selection "$selection" --verify
    "$V" analysis/mqr_jepa_predictor_ledger.py "$group" --selection "$selection" --auxiliary "$auxiliary"
done
```
