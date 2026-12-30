# 时间环在 Cube 的开发复核

**100 个起点上 16 个方法最终全部成功。** Direct 和预定时间环都在前 25 步完成 95 个，另外同样的 5 个在第二段达标。时间环与 Direct 在 100 条共同存活的轨迹上都改变了发出的命令。固定环第一段后，保留或去掉观测反馈会改变那 5 条轨迹的命令，全程成败未变。该批没有区分成功率的空间。

沿用 [E1 开发协议](mqr_jepa_temporal_replan_protocol.md)，固定权重 3072、抽样 32171 和 Mesa。只补充[平面开发报告](mqr_jepa_temporal_development_results.md)缺失的 Cube 一格，与正式四任务汇总分开。首次命中包含第 25 步与第 50 步，后者按原生达标标志判断。表中步数为 100 条轨迹真实下发命令的总数，早停可能造成步数变化。

| 方法 | 首段 / 全程成功 | 实际命令步数 |
|---|---:|---:|
| Direct | 95 / 100 | 1050 |
| 只在第一段用普通反传、两段普通反传 | 各 95 / 100 | 各 1045 |
| 只在第一段用环 | 95 / 100 | 1048 |
| 时间环加一次实测反馈 | 95 / 100 | 1047 |
| 相同首段的五种反馈与梯度对照 | 各 95 / 100 | 各 1047 |
| 常量平滑 | 95 / 100 | 1048 |
| 累加、完整滞后缓存 | 各 95 / 100 | 各 1047 |
| 仅当步 | 96 / 100 | 1047 |
| 全轨迹、交换两次写入 | 各 96 / 100 | 各 1046 |

[首段原复核失败与配对方案](mqr_jepa_cube_replay_protocol.md)保留了旧文件。首段两份生产数组沿用原记录，独立复算两遍重设完整随机源。两次重规划提交和两次独立复核均通过，独立阶段每次核对 1,642 个重置。连续物块坐标允许最大绝对差 10⁻⁸，真实动作、图像、达标和停止严格一致。另按逐项成败与首次停止时刻重算 16 张三类首达交叉表，全部吻合。

[首段复核凭据](results/mqr_jepa_v4/route_a/cube_audit/confirmed/temporal_prefix.json) · [完整复核凭据](results/mqr_jepa_v4/route_a/cube_audit/confirmed/temporal_replan.json) · [实发和成败](results/mqr_jepa_v4/route_a/e1_development/temporal-trust/replan/cube/outcomes.json) · [交叉表](results/mqr_jepa_v4/route_a/e1_development/temporal-trust/attribution-cube.json)
