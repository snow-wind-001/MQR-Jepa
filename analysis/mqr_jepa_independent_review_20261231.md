# MQR-JEPA 独立评审与复核记录

评审日期为 2026 年 12 月 31 日。本文保存当次评审采用的证据快照。后续新实验单独核对，不追溯替换本表。项目持续更新见[研究总览](mqr_jepa_v4_route_a_control.md)。

**结论**　部分控制方案在同机配对中超过 INTACT-JEPA Direct。当前证据不足以证明一套统一的 MQR-JEPA 控制器整体超过 INTACT-JEPA 或近期 JEPA 方法。持续历史有助于长遮挡预测，正交写入、在线更新、按需增环各自带来的额外控制收益仍未确立。真实机器人验证止于离线录像。

## 1. 如何使用这份评审

- **复算范围**　从逐行记录复算 E1 视觉标定的成功数与按录像聚合的符号翻转检验，逐条比对公开 PushT 在线和冻结版本，重算 TwoRoom 遮挡预测均值。检查 LeWM 公开 PushT 归档。第 9 节提供可重复运行的只读代码。
- **引用范围**　其他本地结果采用所链实验报告和统计表。外部数字按论文或官方仓库列出，未在本次评审中重训模型、重跑仿真或执行实机实验。文献检索覆盖主要相关工作，不保证穷尽。
- **比较单位**　pp 表示百分点。表中每一行有自己的基线、权重、观测和计算预算。不同方案的分数不能按任务挑选后合并。公开起点已反复使用，不能视作新盲测。重复执行相同试验可检查实现一致性，不会增加独立训练种子数。
- **四类证据**　分别看上游原任务闭环、带额外训练或观测的闭环、自建机制实验和真实录像离线预测。前者也须区分同模型调用次数、同候选数和同总耗时。

## 2. 与 INTACT-JEPA 的同机对照

| 实验与本地报告 | 对照成功数 | 被评方案成功数 | 净差（pp） | 适用范围 |
|---|---:|---:|---:|---|
| [E1 初始进度环](mqr_jepa_e1_results.md) | 3144/3600 | 3116/3600 | −0.78 | Mesa 四任务，三权重均下降 |
| [E1 视觉标定环](mqr_jepa_marker_panel_results.md) | 3144/3600 | 3166/3600 | +0.61 | Mesa 四任务，模型调用不变，额外图像测量与校准 |
| [E1 仅即时校正](mqr_jepa_marker_panel_results.md) | 3144/3600 | 3167/3600 | +0.64 | 同一标定实验的简化对照 |
| [E5 时间环](mqr_jepa_e5_results.md) | 3281/3600 | 3170/3600 | −3.08 | 另一套权重与修订方案，另加反传，四任务均下降 |
| [E1 PushT 联合路径校正](mqr_jepa_feedback_repeat_results.md) | 788/900 | 833/900 | +5.00 | 额外监督、训练、反传及预测调用 |
| [E1 PushT Guarded A](mqr_jepa_g1_results.md) | 836/900 | 841/900 | +0.56 | 对照为原版 Guarded A，同搜索预算，累加也为 841，末点为 844 |
| [NVIDIA Reacher E1 余速补偿](mqr_jepa_coast_public_results.md) | 865/900 | 878/900 | +1.44 | 两项主比较 Holm p=0.015625 |
| [NVIDIA Reacher E5 余速补偿](mqr_jepa_coast_public_results.md) | 875/900 | 879/900 | +0.44 | 两项主比较 Holm p=0.25，跨版本联合条件未过 |
| [NVIDIA Reacher E1 视觉标定环](mqr_jepa_marker_panel_results.md) | 865/900 | 858/900 | −0.78 | 相同标定方案换后端后方向反转，来源检验 p=0.125 |

[INTACT 官方说明](https://github.com/zju3dv/INTACT-JEPA/tree/69f8a2e96c00417a1df1b321e736d2e2634ebe30)报告 E1 Direct 95.61%、Guarded A 96.58%。本地 Mesa Direct 是 87.33%。官方摘要、下载的评测归档及本机复测是不同记录。Reacher 原版在 Mesa 和 NVIDIA 分别为 575/900 和 865/900。不能把单项 NVIDIA 结果替入 Mesa 四任务主表。官方 Direct 使用因果动作历史，不能笼统地将其视为无历史策略。

### E1 视觉标定的逐任务核对

[预设协议](mqr_jepa_marker_panel_protocol.md) · [Mesa 汇总](results/mqr_jepa_v4/route_a/e1_marker/mesa/outcomes.json) · [NVIDIA 汇总](results/mqr_jepa_v4/route_a/e1_marker/nvidia/outcomes.json) · [额外耗时](mqr_jepa_marker_cost_results.md)

| Mesa 任务 | Direct | 标定加环 | 挽救 / 损失 | 净增加 |
|---|---:|---:|---:|---:|
| TwoRoom | 881 | 896 | 15 / 0 | 15 |
| PushT | 788 | 790 | 2 / 0 | 2 |
| Reacher | 575 | 580 | 9 / 4 | 5 |
| Cube | 900 | 900 | 0 / 0 | 0 |
| 合计 | 3144 | 3166 | 26 / 4 | 22 |

每任务 900 个组合，三份发布权重分别净增 12、4、6 次。按任务和原录像合并起点、权重后，共 1182 个来源，其中 23 个净差非零。在各录像簇差值可以独立对称翻转的假设下，复算双侧 p=0.0009565353。归档中 12 项 Holm 校正 p=0.009565，按来源重抽的 95% 区间为 [+0.274, +0.994] pp。该校正只覆盖本实验的比较族，未覆盖整个项目历次方案选择。

以独立训练权重为单位时，三份权重的双侧精确检验最小 p=0.25。固定权重下的提升有证据，跨重训推广仍不确定。TwoRoom 贡献了 22 次净增加中的 15 次。均匀分配、仅即时和完整滞后均为 3167 次。交换写入与主环逐条成败相同。当前无法把增益归给非交换正交写入。

## 3. 控制收益与记忆收益分别来自哪里

### 3.1 PushT 路径修订

[原生配对记录](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/joint/feedback/repeat/outcomes.json) · [公开组上游 World 复核](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/joint/feedback/repeat/world/audit.json)

| 方法 | 公开组 /900 | 补充组 /7200 |
|---|---:|---:|
| 完整 Direct | 788 | 6379 |
| 联合首段修订 | 815 | 6556 |
| 加位置校正 | 826 | 6628 |
| 加物块路径并冻结新增读出 | 833 | 6666 |
| 加物块路径并在线更新 | 833 | 6666 |
| GRU | 834 | 6668 |
| 仅末块记忆 | 835 | 6667 |

完整组合相对 Direct 增加 5.00 和 3.99 pp。公开组在线版与冻结版 900 条逐一成败相同，停止时间可不同。补充组使用原生重放，在线相对冻结挽救 3 次、损失 3 次。六个面板与时间组合中在线预测均方误差均升高。证据支持联合路径修订，尚未支持新增在线读出的独立净收益。该方法每次求解另加五次预测，并使用额外监督和导数。

[另留 Reacher 3072 个来源](mqr_jepa_coast_results.md)中，余速补偿让 E1、E5 分别多成功 20、10 次。保留命令历史、只用末姿态估计阻尼则多 21、10 次。这支持运动补偿，也显示了简化对照的解释力。

### 3.2 长遮挡预测与 LeWM 闭环

[TwoRoom 开发报告](mqr_jepa_window_dev_results.md) · [逐来源记录](results/mqr_jepa_v4/route_a/lewm_erasure/tworoom/innovation/dev/audit.json) · [闭环协议](mqr_jepa_window_control_protocol.md)

三套权重使用同一批 200 条开发录像。两张可见帧之后遮挡 50 个实际步。检索指标是在同一时刻的 200 个真实编码中找回对应录像。下表的准确率不能当作机器人到达目标的成功率。

| 方法 | 第十块潜码 MSE ↓ | 同刻检索率 ↑ |
|---|---:|---:|
| 发布 LeWM 连续滚进 | 0.26166 | 69.00% |
| 重训三帧窗口 | 0.06911 | 89.67% |
| 窗口加交错正交环 | 0.05883 | 93.33% |
| 同权逐块重置 | 0.06751 | 90.33% |
| 同权关闭显式在线回归 | 0.05881 | 93.33% |
| 加法重训 | 0.05953 | 93.17% |
| 独立平面重训 | 0.05938 | 93.17% |
| GRU 重训 | 0.05819 | 93.50% |

相对重训窗口，主环 MSE 降约 14.9%，检索提高 3.67 pp，逐项 95% 区间 [+1.33, +6.17] pp。相对同权重置提高 3.00 pp。相对 GRU 为 −0.17 pp，区间 [−0.83, +0.50] pp。区间未校正多重比较。关闭回合内一次显式岭回归后检索不变。持续状态有用，优势能否归因于正交结构仍待验证。本快照未将这一开发结论延伸至新闭环或独立确认集。

[发布 LeWM 的原生 PushT](mqr_jepa_lewm_pusht_results.md)另有独立结果。公开抽样种子 42 的 50 个起点上，原版 49 次，经验频谱 42 次，原版加在线环 48 次。在线版每次重规划同样评价 9000 个候选，额外编码五张图，其中四张为新增中途观测。该组没有超过原版，原版本身也只剩一次提升空间。

## 4. 动态增环、旧记忆复用与正交结构

[执行器偏移实验](mqr_jepa_motor_lattice_results.md) · [混合流统计](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/motor/lattice/execution/outcomes.json) · [旧读出版本追踪](mqr_jepa_neural_control_results.md)

| 方法 | 混合流 A /1800 | 混合流 B /1800 |
|---|---:|---:|
| 原版 Direct | 1025 | 982 |
| 冻结后段校正 | 1074 | 1029 |
| 动态增阶正交环 | 1212 | 1177 |
| 固定同角三级 | 1216 | 1188 |
| 固定三路指数 | 1216 | 1190 |
| 相同动态增阶，换为普通指数坐标 | 1212 | 1177 |

这是人为改变动作传输的仿真流，不能并入原生 E1。按需方案相对冻结校正明显改善。固定三级更高，同极点的等价指数坐标实发逐条一致。上述数字显示历史辨识和在线校准的价值，尚未证明动态增阶优于预置容量，也不能由等价坐标得分相同推出所有正交模型都无效。

[自建状态 PushCube 评审](mqr_jepa_v4_outcome_control.md)中，预置同一事件环并保留在线规则学习后，2048 个回合的动作与动态增环逐条一致。另有神经策略重访实验，保留闲置读出在反馈前成功 255/288，清空为 137/288。288 次冻结测量来自六份读出，只有六次首次在线重访。旧读出可用、旧环被准确唤醒、新增容量不可替代是三个不同命题。

## 5. 表征坍塌和真机迁移

### 5.1 视觉表征

[短训对照](mqr_jepa_rgb_memory_boundary_results.md) · [形状与朝向读出](mqr_jepa_shape_lift_results.md) · [训练内容指标](results/mqr_jepa_v4/route_a/e1_development/pusht-predictor/rgb/spatial/content/scores.json)

| 128 步短训 | 编码熵有效秩 | 中心化能量占比 |
|---|---:|---:|
| CLS，有参照 | 4.45 | 4.67% |
| CLS，有参照加环 | 4.52 | 5.46% |
| 空间图块，有参照 | 25.49 | 99.48% |
| 空间图块，有参照加环 | 25.39 | 99.42% |
| 空间图块，无参照 | 48.37 | 99.05% |
| 空间图块，无参照加环 | 49.58 | 99.06% |

图块空间信息和训练配方改变带来主要改善，无环也能受益。朝向读出仍弱。长遮挡第十块的预测熵秩从重训窗口的 68.64 变为加环的 68.63。该指标没有随检索率一起上升。

正交矩阵满足 \(Q^\top Q=I\)。同一变换保持 \(\|Qh\|_2=\|h\|_2\) 和 \(\|Qh_1-Qh_2\|_2=\|h_1-h_2\|_2\)。若两个输入已被编码为相同状态，且其余历史与输入相同，后续同一旋转无法恢复丢失的差异。不同输入触发不同旋转、门控或额外写入时，也不能直接套用同一变换的距离等式。

后续需要分别测量整体表征退化、任务关键内容丢失、跨步记忆衰减。正交性对保范有直接数学保证，不能据此断定控制需要的信息得到保留。

### 5.2 UR5 真实录像

[录像报告](mqr_jepa_video_memory_results.md) · [原始计分表](results/mqr_jepa_v4/route_a/real_pusht/lewm/adapt/scores.json)

| 方法 | 第 25 步相对误差 ↓ | 记录动作辨认率 ↑ |
|---|---:|---:|
| 仿真 LeWM 未适配 | 5.9655 | 15.79% |
| 交错环逐批学习 | 0.3815 | 50.90% |
| 支持期后冻结 | 0.3898 | 51.68% |
| 加法重训 | 0.3719 | 52.96% |
| 保留视觉编码，去掉仿真预测器重训 | 0.3682 | 52.45% |
| 只看动作平滑度 | 不适用 | 70.33% |

136 个已记录回合中，前 80 个用于支持，后 56 个按每四回合先预测再更新。相对误差以保持当前图的 MSE 为分母。主环减冻结的误差差值 −0.0083，按批重抽的 95% 区间 [−0.0244, +0.0094]。记录动作由操作者提供，录像没有替代动作的物理结果。当前能验证真实数据上的预测适配，无法据此推算实机闭环成功率、零示范迁移、安全性或延迟。

## 6. 近期相关工作与比较边界

| 工作及来源 | 公开证据或研究问题 | 本项目缺少的同条件证据 |
|---|---|---|
| [INTACT-JEPA](https://arxiv.org/abs/2607.26056) | 零搜索的 Direct 和可选 Guarded A | 统一方法在匹配后端、训练预算和未使用来源上的四任务稳定领先 |
| [LeWM](https://arxiv.org/abs/2603.19312) | 像素预测、潜空间规划 | 原生 PushT 未超过发布模型，遮挡预测和控制分开报告 |
| [MemJEPA](https://corl2026-memory.github.io/papers/051.pdf) | 遮挡训练、RSSM 记忆、候选各自延续历史 | 本地 GRU/LSTM 直接动作组不能代替原论文 RSSM 与 CEM |
| [JEPA-TTT v2](https://arxiv.org/abs/2610.00722v2) | 8 种动力学偏移，跨回合持续自监督训练 | 对齐奖励可见性、持久重放和规划预算 |
| [SADL](https://arxiv.org/abs/2611.21596) | 训练期防坍塌 | 对齐视觉训练规模和正则化后比较任务相关内容及控制 |
| [LeMémoire](https://arxiv.org/abs/2611.38780) | 跨回合条件记忆，论文报告 PushT 范围外成功率 50% → 72% | 对齐交互量、字节和延迟后比较动态记忆 |
| [SE-JEPA](https://arxiv.org/abs/2611.39434) | 无域标签的预测器发现、持续学习和复用 | 同一切换流下的旧版本重用、误切换、遗忘与增容成本 |
| [DR-JEPA](https://arxiv.org/abs/2612.35193) | 低频视觉下的动作推演、信念更新及 LIBERO 40 任务 | 同级长程操作和视觉失效闭环 |
| [LS-JEPA](https://arxiv.org/abs/2612.40732) | 长短期正逆动力学和执行中重规划 | 对齐观测时刻、训练量、抽样和每次决策总成本 |
| [Tunnel Room](https://arxiv.org/abs/2612.42557) | 位置可读与关键线索可读之间的差异 | 在控制几何相同的配对中辨别决定后果的线索 |
| [Rank-JEPA](https://arxiv.org/abs/2612.42507) | 通过相对预测差评估动作排序 | 检验预测改善是否实际改变正确动作的排序 |
| [JEPA's Last Exam](https://arxiv.org/abs/2612.45727) | 成对检验历史、目标、风险与决策差异 | 可作为独立评测候选 |
| [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) | 机器人动作条件预测与实机规划 | 实体机器人同任务、同数据许可范围的闭环比较 |

LS-JEPA 的 TTR 论文表格报告 PushT 96.00%、Cube 100.00%、Reacher 99.67%、TwoRoom 100.00%，宏均值 98.92%。作者使用三份训练种子、每种子 100 回合，在第 20 步获得新观测并修订末块。本地 INTACT 评测在第 25 步仍未成功时重规划，不能用两张表直接相减。外部论文包括近期预印本，文中数字均为作者报告。

## 7. 技术成熟度判断

下表保留当次评审的主观五分制判断。分值用于解释证据强弱，没有统一的量表校准，不代表完成百分比、论文录用概率或算法排名。

| 维度 | 评分 /5 | 依据 |
|---|---:|---|
| 数学结构与实现 | 4.0 | 有结构、不变量及可运行实现 |
| 实验工程与审计 | 4.5 | 有配对、消融、原始记录和负结果 |
| JEPA 预测增强 | 3.5 | 遮挡及部分短期预测改善 |
| 正交环独特性 | 2.0 | 普通累加、GRU、等价滤波器可以解释多项收益 |
| 在线学习 | 3.0 | 有实际更新，独立闭环收益有限 |
| 动态增环 | 2.5 | 可扩容，尚未稳定超过固定容量 |
| 内容坍塌防护 | 2.5 | 部分视觉内容得到保护 |
| 官方基准竞争力 | 3.0 | 局部领先，缺少统一稳定优势 |
| 真机部署 | 1.5 | 只有离线录像证据 |
| 原创性证据 | 2.5 | 有可检验的差异化问题，与近期方法存在重合 |

**研究定位**　具备开展原创算法研究的实验基础。尚缺乏把正交记忆、持续学习、按需扩容与稳定控制优势连成同一条因果链的证据。

## 8. 哪些新证据会改变结论

以下为建议，尚未登记为新实验的通过条件。

1. **P0，同协议对标。** 固定一套控制器与主终点，在未参与选择的来源上比较 INTACT、LS-JEPA。记忆任务加入 LeMémoire、MemJEPA、SE-JEPA，坍塌任务加入 SADL。分别计入训练、观测、规划、墙钟延迟和存储。
2. **P1，隔离正交环的贡献。** 同条件重训 GRU、加法、状态空间模型、固定缓存，另做同权重撤除和换序。若成功率相近，可检验同精度下能否以更低的存储、交互或计算成本维持表现。
3. **P2，验证增容和旧环复用。** 比较唤醒旧槽、调整价值读出、校准动力学、增加记忆容量四种选择。在下一批未参与拟合的交互上记录实际启用版本、实发动作、挽救、损失、误切换、遗忘与成本。区分同物理不同规则和同规则不同物理。
4. **P3，验证决策信息。** 在同一批轨迹上同时记录预测误差、正确动作的相对排序、最终闭环成功。只有关键内容保留能经动作选择影响控制，才能将其归因到控制收益。真机结论另需实体闭环数据。

## 9. 可执行的最小复核

在仓库根目录执行下列命令。只使用 Python 标准库，读取既有 JSON，核对归档摘要并检查本快照中的关键数字。摘要匹配只验证文件一致性。代码不会重训、运行仿真或重新生成置信区间。若断言失败，先确认是否换了数据版本，再对照本节记录的归档。

~~~bash
python3 -B - <<'PY'
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

root = Path("analysis/results/mqr_jepa_v4/route_a")

def checked(path):
    data = path.read_bytes()
    record = json.loads(path.with_suffix(".verified.json").read_text())["record"]
    assert sha256(data).hexdigest() == record, path
    return json.loads(data)

for backend, expected in [("mesa", (3144, 3166, 26, 4, 1182)),
                          ("nvidia", (865, 858, 0, 7, 294))]:
    directory = root / "e1_marker" / backend
    counts, flips = Counter(), Counter()
    delta = defaultdict(int)
    for path in sorted(directory.glob("audit-*.json")):
        if path.name.endswith(".verified.json"):
            continue
        for cell in checked(path)["cells"].values():
            methods = cell["summary"]
            for key, info in methods.items():
                counts[key] += sum(info["hits"])
            for start, r, d in zip(cell["starts"], methods["ring"]["hits"],
                                   methods["direct"]["hits"], strict=True):
                change = int(r) - int(d)
                flips[change] += 1
                delta[cell["task"], start[0]] += change
    summary = checked(directory / "outcomes.json")
    assert counts == summary["counts"]
    assert (counts["direct"], counts["ring"], flips[1], flips[-1], len(delta)) == expected
    distribution = Counter({0: 1})
    for x in delta.values():
        if x == 0:
            continue
        nxt = Counter()
        for value, n in distribution.items():
            nxt[value + x] += n
            nxt[value - x] += n
        distribution = nxt
    observed = abs(sum(delta.values()))
    p = sum(n for x, n in distribution.items() if abs(x) >= observed) / sum(distribution.values())
    assert abs(p - summary["macro"]["ring_minus_direct"]["source_p"]) < 1e-12
    print(backend, expected, "source p", p, "instant", counts["instant"])

world = root / "e1_development/pusht-predictor/joint/feedback/repeat/world"
checked(world / "audit.json")
hits = []
for path in sorted(world.glob("s*-feedback.json")):
    online = json.loads(path.read_text())
    frozen = json.loads(path.with_name(path.name.replace("feedback", "frozen")).read_text())
    assert online["starts"] == frozen["starts"]
    assert online["success"] == frozen["success"]
    hits.extend(online["success"])
assert (sum(hits), len(hits)) == (833, 900)
print("PushT online and frozen", sum(hits), len(hits))

dev = checked(root / "lewm_erasure/tworoom/innovation/dev/audit.json")
for name, target in {"base": (0.069115, 89.67), "ring": (0.058833, 93.33),
                     "no_update": (0.058812, 93.33), "gru": (0.058190, 93.50),
                     "reset": (0.067513, 90.33), "sum": (0.059529, 93.17)}.items():
    rows = [row for k, v in dev["details"].items() if k.endswith("-l10")
            for row in v["per_source"][name]]
    assert len(rows) == 600
    result = round(mean(x[0] for x in rows), 6), round(100 * mean(x[1] for x in rows), 2)
    assert result == target, (name, result)
    print("TwoRoom", name, result)

search = checked(root / "lewm_push/public/audit.json")["methods"]
adapt = checked(root / "lewm_push/response/public/audit.json")["results"]
scores = search["original"]["success"], search["spectrum"]["success"], adapt["original"]["methods"]["ring"]["success"]
assert scores == (49, 42, 48)
print("LeWM PushT", scores)
PY
~~~

该复核使用 Python 3.10 或更高版本。四个关键归档在评审时的 SHA-256 如下，路径均相对 `analysis/results/mqr_jepa_v4/route_a/`。

| 文件 | SHA-256 |
|---|---|
| `e1_marker/mesa/outcomes.json` | `bdfa141d11bf463540b96c2933fb868dfaf96176fec1714402b4c57680aefd11` |
| `e1_marker/nvidia/outcomes.json` | `f9f109e8dff6f02d375ba9da9aea23efcec9fc3b03daebd1ebe3fa7a07148e04` |
| `e1_development/pusht-predictor/joint/feedback/repeat/world/audit.json` | `f466508583dd9f6957f89dcabb4091bfecc4ff0de743bd24c78f68308a6585e9` |
| `lewm_erasure/tworoom/innovation/dev/audit.json` | `2d6b9efef6fb36d1a6f3f41b4de4dd752330588263248087c8bd474d914d22e7` |

后续引用建议注明评审日期、章节、实验组、分母和原始记录。若出现新结果，保留旧结论适用条件，另列新协议、数据来源、独立训练重复、相同预算对照及改变判断的依据。
