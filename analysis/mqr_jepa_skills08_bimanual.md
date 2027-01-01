# 双臂多任务与增环实验 · 节点 08

[方法篇 · 5 分钟](../artifacts/bimanual08/method.mp4) · [实验篇 · 5 分钟](../artifacts/bimanual08/experiment.mp4) · [方法字幕](../artifacts/bimanual08/method.srt) · [实验字幕](../artifacts/bimanual08/experiment.srt) · [实验汇总](skill_checkpoints/bimanual08/summary.json) · [部署权重](skill_checkpoints/bimanual08/deployment.json)

[![四种双臂操作](../artifacts/bimanual08/experiment.jpg)](../artifacts/bimanual08/experiment.mp4)

## 先说结论

这次在 MuJoCo 3.3.7 中验证了**不同任务共用一项转角校准能力**。给定任务名时，有偏差的四任务回访从单槽覆盖的 12/24 提升到分开存储的 24/24。隐藏校准条件后，保留旧环比反复覆盖多完成 20 局，和简单缓存逐局打平，比立即校准少完成 8 局。新环使用相同的固定旋转核，学到的差异在读出。模型没有从零发现四套抓取动作，现有证据也未证明正交结构具有不可替代的优势。

## 一、四项操作分别验证什么

沿用 [11M-ACT 双 PiPER](https://github.com/rippuzzle/11M-ACT/tree/8533bf30343477ed0408229fa8af19685395bbd8) 的手臂与执行器，使用抓取点、逆运动学、接触摩擦和 400 Hz 物理积分。评分依赖仿真测量。以下为不同协议的结果，不能合并为一个成功率。拼字首段用原神经模型，三个新增任务的主镜头用后文的校准模型。展示相机、补光和剪辑不参与控制。

| 任务 | 操作、验收与独立对照 |
|---|---|
| [等间距拼 JEPA](mqr_jepa_letter_demo.md) | 顶部及腕部 RGB-D 定位，两臂交替。原 11,547 参数模型在夹起后用历史对 545 个相对转角排序。重新运行演示 9/9、另两轮全排列 48/48，后者间距平均绝对误差 0.410 mm，目标间距 89 mm。9 局重积分复核 8,820 条关节指令。既有两帧缓存与几何对照也均为 48/48。 |
| [三层叠塔](skill_checkpoints/stack08/README.md) | 左、右、左臂依次搬运三个边长 42 mm 的方块。独立几何面板 24/24，禁用相对转角 0/24。两组都能提起三块，差别主要在最后一秒的朝向要求。 |
| [双握木棍](skill_checkpoints/rod08/README.md) | 两臂共同夹持长 390 mm 的自由圆柱，抬升、转到水平并放入标线。独立几何面板 24/24，平均双握抬升 80.60 mm，中心误差 0.473 mm。禁用转角 1/24。单臂拖移仍能满足终点要求，但不能满足双握抬升条件。 |
| [双面魔方](skill_checkpoints/cube08/results.json) | 支架固定中层，夹爪通过接触驱动左右两片同轴被动关节。两片各有四个直角状态，除已复原外共 15 种。几何策略 15/15，另加 ±4° 起始扰动 15/15，禁用转角 0/15。要求松手后连续一秒两片误差均小于 5°，并检查双指接触、异常碰撞与数值安全。尚未覆盖任意三阶打乱、换轴或自由手持复原。 |

**魔方有两套传感协议。** [主录像](skill_checkpoints/cube08/learned.json)和跨任务统计直接读取初始关节角。独立[视觉版](skill_checkpoints/cube08/vision.json)用原顶部相机读贴纸颜色和深度斜率，已知相机、支架位置、轴向和尺寸。入手姿态和转角均在执行前由视觉确定，真值用于初始化与计分。有意给转角读数加 12° 后，未经校正 0/30，沿用状态实验的增环权重 30/30。无偏几何及仅按象限取整的对照也各 30/30。扰动组后两者的末角平均绝对误差分别为 0.031°、1.390°，当前通过门槛区分不了这个差别。

![真实相机裁剪](skill_checkpoints/cube08/vision.png)

## 二、转角模块如何学习

[控制模块](../mqr/jepa/bimanual_memory.py)复用[节点 05 的交错 Givens 旋转](../mqr/jepa/interaction_ring.py)。这是一个低维、带刚体旋转先验的动作条件预测实验，目标表征固定为单位圆。各场景抓取流程由外部选择。拼字原版 JEPA 编码器、价值头和高维策略没有在这条流里共同训练。

1. 输入角为 y，动作是相对转角 a。环先写入方向三元组 (cos y, sin y, 0)，再写入无角度的决策标记 (0, 0, 1)。读出预测为 R(y+a) 作用于向量 (1,0) 加基座及局部修正后的结果。模型求解最接近水平目标的转角，机械控制器另做限幅。已知的刚体变换显式保留 y，模型不需要仅从环恢复角度。
2. 以 8 局拼字、32 次实际几何转向作为公共校准数据。每个 8 维正交环有 8×3 固定旋转权重和 8×2 拟合读出。使用实际执行转角与仿真器的末角做岭回归，训练固定物理 GPU 0。旋转核种子相同的分支可共享特征，分配新对象本身不代表发现新动作。简单缓存保留公共环，只把局部修正缩成两个数。
3. [有任务名的实验](../experiments/mqr_jepa_bimanual_stream.py)按拼字、积木、木棍、魔方顺序运行。测角偏差分别为 0°、+9°、−9°、+12°，仅进入转角决策，夹取定位和末角测量不变。每项前三局拟合，后两局独立验证。原预测平方误差高于 3° 的单位圆弦长平方，且候选误差低于原来一半才准入。正常标定下无新增环，偏置条件下准入三个。校准阶段动态方案只通过 5/20，不能把下面的部署成绩当成从第一局起的成功率。
4. 各任务刚学完和全部学完后都测 8200 至 8205，构成同初态保留对，不重复计为独立样本。随后倒序测 8300 至 8305，共 24 个新回访起点。魔方用独立随机序列生成左右角。控制任务的判据与上文相同，拼字还要求所有字母都抬起且无采样到的臂间接触。

| 有人为偏差 | 刚学完 | 学完四项再测同一批 | 新起点回访 | 回访平均方向向量平方误差 |
|---|---:|---:|---:|---:|
| 冻结基座 | 6 | 6 | 6 | 0.018324 |
| 只覆盖一个局部读出 | 24 | 12 | 12 | 0.028302 |
| 动态增环 | 24 | 24 | 24 | 0.000022 |
| 预置同权容量 | 24 | 24 | 24 | 0.000022 |
| 每项缓存两个数 | 24 | 24 | 24 | 0.000024 |

分母各为 24。对增环实测输入屏蔽新增读出，60 次转角决策中 36 次变化超过 1°。与实际运行的冻结组配对，挽回 18 局、损失 0 局。回访阶段的输入、动作和末角均不参与拟合。能确认读出进入了动作链，不能据此把收益归因于非交换性或动态分配。

## 三、不告诉校准器发生了切换

[盲流脚本](../experiments/mqr_jepa_bimanual_blind.py)在四条流里分别安排 0°、+11°、−10° 的八段变化。偏差与任务独立，段序相同，每段包含四个任务的随机排列和零到两次追加。模型看不到任务名、阶段、偏差值或切换时间，只在一局结束后看到已执行转角和末角。外部仍选用指定宏控制器，保留回合复位。当前头超阈值时先找可解释结果的旧头，找不到才暂存候选，等下一局验证。所有学习期失败均计入。

| 校准机制 | 成功 / 163 | 相对增环的逐局差异 |
|---|---:|---|
| 冻结 | 64 | 增环救回 71 局、损失 8 局 |
| 覆盖单环，同样等验证 | 107 | 增环救回 20 局、损失 0 局 |
| 新增并复用旧环 | 127 | 四条流分别 34/43、33/42、29/38、31/40 |
| 检索两数缓存 | 127 | 全部成败相同 |
| 即时更新单个校准量 | 135 | 增环额外失败 8 局，集中在新偏差第二局 |

旧偏差重现 20 次，增环方案首局 0/20、第二局 20/20。覆盖方案第二局 0/20。这里证明了**收到结果后的旧读出复用**。这些重复偏差、固定段序与四条流不足以推断任意环境中的泛化或统计优势。下一步应让简单校准先接管，同时在后台验证复杂候选，再测读出无法覆盖的接触历史和多步技能。

## 四、同主流 JEPA 的可比范围

[节点 07 逐项对照](mqr_jepa_skills05_07.md)使用发布权重，各自对齐观测、规划调用与环境步数，统计 50 步内首达。计算量、辅助手段和历史数据预算仍不完全相等。**双臂四项没有官方同协议对手**，以下数字仅来自独立的 Reacher。

- [LeWM](skills07_lewm.md) 单帧预测配合搜索，能显式比较动作结果。加二维运动先验和在线环后从 39/50 到 46/50，关闭跨批更新也有 46/50。另有 550 局先行历史，配对双侧 p=0.06543。
- [INTACT-JEPA](skills07_intact.md) 直接输出动作，已有近期历史。原版 865/900，全局在线环 866/900，反序写入 868/900。三份权重复用起点，按权重流双侧 p=1。
- [V-JEPA 2-AC](https://github.com/facebookresearch/vjepa2) 有大规模视频预训练与实体操作研究。本项目的优势是能逐次检查小规模读出何时更新、何时复用，代价是依赖几何先验和精确测量。没有与其同条件真机对决。保持环状态范数也不能证明编码器避免表征坍塌。

## 五、核验与重制

原始观测、轨迹、声音模型和仿真资产只保留在本地。公开版带部署读出、逐组效果、成片和核验脚本。先按[字母说明](mqr_jepa_letter_demo.md)准备固定版本资产。使用 Python 3.12、PyTorch 2.4、MuJoCo 3.3.7、NumPy 1.26、SciPy 1.15。设备号只对应本机，其他主机须核实 EGL 映射。字母、方块、木棍感知用 Mesa llvmpipe，魔方视觉原记录来自 NVIDIA 570.144。两个后端的 150 局魔方成败一致，读角绝对误差最大差 0.02466°。逐值校验需要匹配原后端。

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=2 MUJOCO_EGL_DEVICE_ID=4
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B -m unittest test_mqr_jepa_letters test_mqr_jepa_bimanual_{cube,cube_vision,memory,rod,stack}
python -B -m analysis.mqr_jepa_bimanual_audit --verify
python -B -m experiments.mqr_jepa_bimanual_stack verify
python -B -m experiments.mqr_jepa_bimanual_rod --verify
python -B -m experiments.mqr_jepa_bimanual_cube --learned --verify
MUJOCO_EGL_DEVICE_ID=3 python -B -m experiments.mqr_jepa_bimanual_cube_vision --verify
```

无原始文件时，核算器只检查发布汇总内部一致性和权重摘要。完整重跑可在新目录执行以下命令，原始文件已存在时请使用各程序的 `--verify`。

```bash
D=$(mktemp -d)
cp analysis/skill_checkpoints/bimanual08/{summary,deployment}.json "$D/"
python -m experiments.mqr_jepa_bimanual_stream source --output "$D"
python -m experiments.mqr_jepa_bimanual_stream grow --output "$D"
for mode in grow geometry single frozen cache fixed; do
  python -m experiments.mqr_jepa_bimanual_stream "$mode" --stress --output "$D"
done
for mode in ring replace cache frozen immediate; do
  python -m experiments.mqr_jepa_bimanual_blind "$mode" --output "$D"
done
python -m analysis.mqr_jepa_bimanual_audit --root "$D" --verify
```

两片均为 1280×720、25 fps、中文女声。采用 sherpa-onnx 2.0.4 与 [Kokoro v1.1-zh](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2) 的 zf_007，按完整段落生成，JEPA 连读“杰帕”。成片另用 FFmpeg、OpenCV、Pillow、SoundFile、qrcode、Noto Sans CJK 和 DejaVu。先按字母说明生成含九个机位、特写及代价曲线的缓存 `$C`。原素材为按同一控制轨迹渲染的画面。

```bash
V=$(mktemp -d)
O=$(mktemp -d)
python -m analysis.mqr_jepa_bimanual_sources "$C" "$V"
python -m experiments.mqr_jepa_bimanual_stack record --cache "$V/stack" --learned
python -m experiments.mqr_jepa_bimanual_stack render --cache "$V/stack" --learned --video "$V/stack_learned.mp4"
python -m experiments.mqr_jepa_bimanual_rod --learned --film "$V/rod_learned.mp4"
python -m experiments.mqr_jepa_bimanual_cube --learned --verify --film "$V/cube_learned.mp4"
python -m analysis.mqr_jepa_bimanual_voice "$KOKORO_MODEL_DIR" "$V" "$O"
python -m analysis.mqr_jepa_bimanual_film "$V" "$C" "$O"
python -m analysis.mqr_jepa_bimanual_video_check "$O" --write
```

## 贡献与发布计划

算法贡献单位为**沈阳理工大学装备工程学院深度学习实验室**。[MQR 基础仓库](https://github.com/snow-wind-001/M-bius-Quantum-Ring-Network)提供底层正交记忆与在线学习实现。[MQR-JEPA](https://github.com/snow-wind-001/MQR-Jepa)提供机器人预测、仿真、对照与复核工具。真机实验正在开发与验证中。论文计划首先在预印本平台发布。
