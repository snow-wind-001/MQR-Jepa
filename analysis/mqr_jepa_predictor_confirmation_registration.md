# PushT 多步预测环的本地登记

2026-12-29 17:18 UTC。[主比较](mqr_jepa_predictor_confirmation_protocol.md)、[来源配对](mqr_jepa_predictor_source_signs_protocol.md)和[只读当前输入](mqr_jepa_predictor_current_protocol.md)的实现已在 12 个旧开发起点试跑。已对两套确认来源锁定九种主要方法和一个附加方法，原版和主方法在公开样本还要经过上游 World。此时未启动两套正式运行。只作本地版本绑定，无第三方注册或训练人群优越性保证。

| 来源 | 主设计文件摘要 | 附加分析与干预文件摘要 |
|---|---|---|
| [公开组](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/confirmation-published/design.json) | `b8510f15e20569de4f6f3a9e0523a66d17dcb8721db77a265e2287c8108d7d56` | [`f8fed555b34a88fba8b01e6ba840436eed4d85ab0c9b2c849021563c95ec5b0a`](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/confirmation-published/auxiliary.json) |
| [新来源](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/confirmation-novel/design.json) | `c772f9b6edf45709eb575024b0c5c6c89f028673aa6bbca332193decfd0dda0a` | [`0d63be98a5a472dbc15d2b7d28274d778b07c3ec0b8144980b208da775fd0c47`](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/confirmation-novel/auxiliary.json) |

- 公开输入在既有 E1 主评估中已使用。补充确认来源此前未用作这项方法的控制评估，但整列动作在既往统计和本轮上游公开尺度计算中读取过。历史数据处理不能保证物理上从未接触，见[采集边界和更正](mqr_jepa_innovation_inputs_protocol.md)。新来源比较采用排除它们的既定 4,852 来源尺度。追加训练只使用其中 4,096 个来源。不将上游预训练是否见过这些来源作为已知条件。
- 公开 300 个起点，新来源 2,400 个来源，共用三份冻结权重。附加来源配对在同来源内按起点和权重汇总。三个权重不是数百或数千次独立训练。保留其余 1,200 个来源，不分配新用途。
- 运行后用[额外交叉检查](mqr_jepa_predictor_ledger.py)复核辅助登记、来源整数符号分布、每份训练权重净差、方向和挽救损失。任何中断据实保留。任何组的结果不改变另一组的算法或终点。
