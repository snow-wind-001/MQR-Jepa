# 补入 JEPA 预测器的过去两帧有没有改善控制

**不把补帧设为默认策略。** E1 的旧开发起点上，三个平面任务合起来少成功 3 次。NVIDIA Reacher 多成功 6 次，只涉及 3 个来源。用简单的时间插值代替环，两组每一行的成败都相同。这组实验支持补帧能改变控制，尚无证据表明正交顺序能独立提高成功率。

[事前方案](mqr_jepa_context_protocol.md) · [控制器](../mqr/jepa/forecast_context.py) · [采集](../experiments/mqr_jepa_context.py) · [独立重放](mqr_jepa_context.py) · [汇总程序](mqr_jepa_context_table.py) · [汇总](results/mqr_jepa_v4/route_a/e1_development/temporal-trust/context/counts.json) · [二次凭据](results/mqr_jepa_v4/route_a/e1_development/temporal-trust/context/counts.verified.json)

## 首次可能生效的时刻

保持第 1 至 25 步的 Direct 不变。第 25 步尚未命中，才使用实测编码与名义末点之差，在本回合内以一个样本估计之前第 15、20 步的编码。将它们与实际命令历史补入第二段预测器。第 26 至 30 步仍由原演员直接决定，最早从第 31 步起才可能受记忆影响。所有早停行保留在分母。第二次求解仍有 2 次图像编码、5 次演员、5 次预测器和 11 次动作编码。预测器实际处理的位置从 12 增为 15，动作编码位置从 18 增为 21。

| 开发起点 | Direct | 补帧环 | 进入次段 | 可在第 31 步改令 / 实际改变 | 救回 / 损失 | 0、42、3072 各净增 |
|---|---:|---:|---:|---:|---:|---|
| [Mesa 平面组](results/mqr_jepa_v4/route_a/e1_development/temporal-trust/context/planar/outcomes.json) | 768/900 | 765/900 | 255 | 188/188 | 3/6 | +1、0、−4 |
| [NVIDIA Reacher](results/mqr_jepa_v4/route_a/e1_development/temporal-trust/context/nvidia/outcomes.json) | 290/300 | 296/300 | 141 | 28/28 | 6/0 | +2、+3、+1 |
| [配对重置 Cube](results/mqr_jepa_v4/route_a/e1_development/temporal-trust/context/cube/outcomes.json) | 100/100 | 100/100 | 5 | 0/0 | 0/0 | 只有 3072，0 |

平面组 TwoRoom 295 → 294，PushT 281 → 279，Reacher 192 → 192，各 300 行。相同来源跨三份权重绑定重抽 10,000 次，平面组差 −0.33 个百分点，95% 区间 [−0.89,+0.22]，NVIDIA Reacher 差 +2.00 个百分点，区间 [0,+4.67]。按三份权重的双侧精确符号翻转分别为 1 和 .25。两个后端复用了 Reacher 起点，禁止合并计算独立样本数。Cube 在所有可改令时刻前均已成功。

## 哪部分有用

| 保持其他步骤一致 | Mesa 平面组成功 | NVIDIA Reacher 成功 |
|---|---:|---:|
| 原版 | 768 | 290 |
| 正交环 | 765 | 296 |
| 只按时间、即时、前缀和、滞后缓存、交换、径向核、完全平移或反序，各自 | 765 | 296 |
| 直接用原预测或用当前实测帧补齐，各自 | 764 | 296、295 |
| 反向施加观测误差 | 763 | 296 |
| 只补一个位置 | 766 | 296 |
| 预测器过去动作置标准化零 | 764 | 293 |

环与时间、交换、前缀和在所有可改变的 188 及 28 行均改变了实发，但没有一行翻转成败。NVIDIA 组把过去动作置零比主方法少成功 3 次，不能说明正交记忆独有贡献。直接使用原预测、不做误差更新，在该组与主环逐行成败相同。预测器位置编码、滑动窗口长度和历史动作都可能影响差值。

## 核验范围

13 格 × 15 种配置 × 100 条共 19,500 项，逐行重算全分母、共同存活时段、首次改变和成败。第 50 步首次命中有效，平面组的 Direct 有 1 例。两遍采集与两遍独立物理重建后，再按来源重计两遍。第一版汇总在 Mesa 进程内检查 NVIDIA 的物理设备失败，未生成成绩。改为独立进程按原 NVIDIA 驱动和 EGL 序号复核 PCI，其余仍按 Mesa。未改变控制、样本或计分。

在[运行环境](mqr_jepa_v4_route_a_control.md)的物理 GPU 0 与 Mesa EGL 配置下，使用项目根目录、原驱动目录与上游解释器复核。

```bash
"$V" -m unittest test_mqr_jepa_context test_mqr_jepa_context_table
"$V" analysis/mqr_jepa_context_table.py --verify
```
