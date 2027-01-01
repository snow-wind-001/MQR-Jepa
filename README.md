# MQR-JEPA

**简体中文** · [English](README.en.md) · [网络结构](analysis/mqr_jepa_v4_network_architecture.md) · [实验记录](analysis/mqr_jepa_v4_route_a_control.md) · [MIT 许可](LICENSE)

MQR-JEPA 是一个用 PyTorch 研究机器人记忆与在线适配的项目。它把莫比乌斯量子环（MQR）的正交记忆接入联合嵌入预测架构（JEPA），研究机器人能否用过去的动作和刚收到的观测，改善下一次预测与控制。

仓库提供算法源码、仿真环境、实验脚本、核验程序、研究报告和双臂实验的转角预测权重。数据集、逐回合记录、第三方仓库及上游模型需另行准备。下方快速验证只使用 CPU 和程序生成的输入。

## 双臂多任务与增环 · 节点 08

[方法篇 · 5 分钟](artifacts/bimanual08/method.mp4) · [实验篇 · 5 分钟](artifacts/bimanual08/experiment.mp4) · [报告与复现](analysis/mqr_jepa_skills08_bimanual.md) · [部署读出](analysis/skill_checkpoints/bimanual08/deployment.json)

双臂完成拼字、叠塔、木棍定点搬运和固定中层的魔方双面回正。四项共用转角校准，夹取和路径由几何程序控制。在隐藏测角偏差切换的 163 局仿真中，增环通过 127 局，简单缓存同为 127 局，即时校准通过 135 局。真机实验正在开发与验证中。

## 双臂抓放演示

[![九组不同初态的双臂抓放仿真](artifacts/letters/media/MQR-JEPA-grid.jpg)](artifacts/letters/media/MQR-JEPA-grid.mp4)

[60 秒横版](artifacts/letters/media/MQR-JEPA-grid.mp4) · [竖版](artifacts/letters/media/MQR-JEPA-portrait.mp4) · [中文字幕](artifacts/letters/media/MQR-JEPA.srt) · [模型权重](artifacts/letters/turn_ring.npz) · [效果数据](artifacts/letters/metrics.json) · [实验说明与复现](analysis/mqr_jepa_letter_demo.md)

两台 PiPER 在 MuJoCo 3.3.7 中交替抓起四个字母，按 J、E、P、A 排列，目标中心距为 89 mm。顶部与双腕 RGB-D 相机提供观测。MQR-JEPA 用抓取前的朝向信息给 545 个手腕转角评分，几何控制器负责夹持、移动与放下。

九组演示全部完成。另测 48 组乱序起点，严格达标 **48/48**，末帧中心距平均绝对误差 **0.410 mm**。清空历史为 0/48，两帧缓存和几何反转也都达到 48/48。该结果表明模型利用了历史，尚未证明正交环优于简单缓存。成绩仅适用于这项仿真任务。

## 从预测到控制

[持续技能学习的版本节点和复核步骤](analysis/mqr_jepa_skill_checkpoints.md)。在自建 MuJoCo 推块任务中，将旧动作头与传动方向校准组合，追加一组新初态的两个反向工况合计从 1/288 提高到 165/288。用三步推手速度替换纵向 JEPA 检索也达到 164/288。该结果支持复用旧动作，尚未证明正交增环具有独立优势。

[节点 05–07 的复现与回退记录](analysis/mqr_jepa_skills05_07.md)涵盖交互正交环、无切换通知的持续学习和发布版 Reacher 对照。新环能改变预测与发令，严格旧环重访出现净损。官方两组均没有实际启用新增局部环。

1. 编码当前观测和目标。模型可处理物理状态，也支持 RGB 图像与本体感知输入。
2. 比较上一步的预测与当前观测。事件环记录历史，动力学环处理动作执行后的预测残差。
3. 将活动环投影到固定宽度的共享记忆。预测器和动作头可以复用同一接口，新增环的输出投影默认从零开始。
4. 先提交动作，再用后续观测更新读出。各实验分别检验预测误差、实际发出的命令和任务成功率，区分记忆、反馈与控制修订的贡献。

[控制路径图](docs/figures/mqr_jepa_grow_v4_architecture.svg) · [记忆与增环图](docs/figures/mqr_jepa_grow_v4_memory.svg)

## 快速验证

在 Linux 和 Python 3.12 上，从仓库根目录运行以下命令。示例使用 PyTorch CPU 版本和自建仿真环境的 MuJoCo 3.3.7。

```bash
git clone https://github.com/snow-wind-001/MQR-Jepa.git
cd MQR-Jepa
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 mujoco==3.3.7 scipy==1.15.2 scikit-learn==1.6.1
python -m unittest test_mqr_jepa_core test_mqr_jepa_grow test_mqr_jepa_motor_lattice test_mqr_jepa_context
python -m analysis.mqr_jepa_proof_verify
```

四组测试覆盖正交性、增环时的输出一致性、在线更新的因果顺序和预测上下文。缺少 Go24 历史归档时，对应的复算测试会跳过。最后一条命令在 `analysis/results/mqr_jepa/` 下生成数值验证摘要。

### 用一个控制步检查增环

```python
import torch
from mqr.jepa.grow_world_model import MQRJEPAGrowConfig, MQRJEPAGrowWorldModel

torch.manual_seed(7)
cfg = MQRJEPAGrowConfig(obs_mode="state", obs_dim=16, action_dim=2)
model = MQRJEPAGrowWorldModel(cfg).eval()
obs, goal = torch.randn(2, 16), torch.randn(2, 16)
previous = torch.zeros(2, 2)

before, _ = model.step_control(obs, goal, previous, mode="direct")
model.grow_ring(seed=11)
after, info = model.step_control(obs, goal, previous, mode="direct")
torch.testing.assert_close(before, after, rtol=0, atol=0)
print(model.n_rings, tuple(after.shape))
```

预期输出为 `2 (2, 2)`。两次调用都从空历史开始，以相同输入检查插入瞬间的动作是否一致。连续控制时，把 `info["state"]` 传给下一步的 `state` 参数，并提供实际执行的上一条动作。随机初始化的示例只验证接口性质。

## 代码导航

| 研究问题 | 入口 |
|---|---|
| MQR 的基础参数化、固定点计算与梯度保护 | [unitary.py](mqr/unitary.py) · [ring.py](mqr/ring.py) · [online.py](mqr/online.py) |
| 历史如何影响 JEPA 的预测与动作 | [grow_world_model.py](mqr/jepa/grow_world_model.py) · [predictor_fusion.py](mqr/jepa/predictor_fusion.py) · [forecast_context.py](mqr/jepa/forecast_context.py) |
| 何时更新、复用旧读出或扩容 | [grow_online.py](mqr/jepa/grow_online.py) · [grow_admission.py](mqr/jepa/grow_admission.py) · [motor_lattice.py](mqr/jepa/motor_lattice.py) |
| 如何诊断表征坍塌 | [sadl.py](mqr/jepa/sadl.py) · [spatial_training.py](mqr/jepa/spatial_training.py) · [RGB 短训报告](analysis/mqr_jepa_rgb_content_results.md) |
| 如何检验物理迁移与持续学习 | [动力学校准](experiments/mqr_jepa_exp2_calibration.py) · [持续增环](experiments/mqr_jepa_exp3_continual_grow.py) |
| 如何复查控制结果 | [实验脚本](experiments/) · [评测方案与复算程序](analysis/) · [执行器复算测试](test_mqr_jepa_lattice_execution.py) |

## 当前实验证据

各行使用各自的实验方法和任务标准。表中分母为权重与起点组合数。正式 E1 使用三份公开训练权重，同机 Direct 是对照。不同渲染后端、开发流和真实录像分开报告。

| 实验 | 参照 | 对应方法 | 结论边界 |
|---|---:|---:|---|
| [E1 四任务，预选进度环](analysis/mqr_jepa_e1_results.md) | 3,144 / 3,600 | 3,116 / 3,600 | 净少 28 次成功，损失集中在 Reacher |
| [E1 四任务，视觉标定](analysis/mqr_jepa_marker_panel_results.md) | 3,144 / 3,600 | 3,166 / 3,600 | Mesa 后端，额外标记测量与标定。仅即时校正为 3,167 / 3,600 |
| [LeWM Reacher，视觉与命令历史](analysis/mqr_jepa_visual_port_results.md) | 409 / 500 | 473 / 500 | 追加起点，额外训练读出。末图加完整命令同为 473，GRU 为 477 |
| [E1 四任务，末段反馈](analysis/mqr_jepa_kernel_adjoint_results.md) | 3,144 / 3,600 | 3,148 / 3,600 | 净多 4 次，差值区间跨零 |
| [PushT，两段动作校正](analysis/mqr_jepa_staged_repeat_results.md) | 788 / 900 | 820 / 900 | 使用了额外仿真示范与反传。相同校正的无环对照为 814 / 900 |
| [PushT，接触路径校正复测](analysis/mqr_jepa_feedback_repeat_results.md) | 788 / 900 | 833 / 900 | 使用额外监督、求导和预测。冻结新增在线读出后同为 833 次，逐回合成败一致 |
| [PushT，两个无工况标签的仿真开发流](analysis/mqr_jepa_motor_lattice_results.md) | 冻结校正 1,074、1,029 / 1,800 | 动态级联 1,212、1,177 / 1,800 | 同极点的指数滤波给出相同命令，固定三级略高 |

[UR5 录像实验](analysis/mqr_jepa_ur5_horizons_results.md)使用已记录的动作预测末端位移。项目尚无实体机器人自主闭环成绩。现有结果支持继续研究在线校正，尚未证明正交环在所有任务上优于简单记忆，也未证明已经解决表征坍塌。

## 可选的上游视觉评测

复现 [INTACT-JEPA E1 方案](analysis/mqr_jepa_e1_protocol.md) 时，请另建环境，按[上游说明](https://github.com/zju3dv/INTACT-JEPA)安装依赖。记录中的视觉评测使用 Python 3.10、PyTorch 2.6.0、MuJoCo 3.8.1、NVIDIA GPU 和 EGL。读取 HDF5 录像的脚本还需要 `h5py` 和 `hdf5plugin`。评测入口按物理 GPU 0 的 UUID 绑定设备。请记录渲染后端及权重版本。

```bash
git clone https://github.com/zju3dv/INTACT-JEPA.git UsedCode/JEPA/INTACT-JEPA
git -C UsedCode/JEPA/INTACT-JEPA checkout 69f8a2e96c00417a1df1b321e736d2e2634ebe30
python -m experiments.mqr_jepa_intact_assets --help
python -m experiments.mqr_jepa_intact_eval --help
```

[资源准备脚本](experiments/mqr_jepa_intact_assets.py)默认在 `.external/jepa-study/` 下离线校验本地资源。只有显式使用 `--fetch` 才会请求下载。完整对照需要相应的上游模型、环境和任务数据。报告中指向 `analysis/results/`、`UsedCode/` 的路径引用本地实验产物或外部来源。复算前需先生成对应记录。

项目代码按 [MIT 许可证](LICENSE)发布。外部代码、模型与数据分别适用各自的许可条款。
