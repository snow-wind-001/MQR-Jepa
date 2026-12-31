# 四个字母能摆多齐？双臂 MQR-JEPA 实验

[60 秒横版九宫格](../artifacts/letters/media/MQR-JEPA-grid.mp4) · [60 秒竖版](../artifacts/letters/media/MQR-JEPA-portrait.mp4) · [中文字幕](../artifacts/letters/media/MQR-JEPA.srt) · [模型权重](../artifacts/letters/turn_ring.npz) · [效果数据](../artifacts/letters/metrics.json)

![九种乱序初态的同步抓放](../artifacts/letters/media/MQR-JEPA-grid.jpg)

两台 PiPER 交替把蓝 J、绿 E、红 P 和黄 A 从桌面的不同位置搬到同一排。九组演示全部完成，36 次均记录到双指同时接触且字母中心高度超过 32 mm，初始高度 12 mm。27 个相邻中心距相对 89 mm 的平均绝对误差为 **0.387 mm**。这是理想标定的 MuJoCo 3.3.7 仿真测量，真实机械臂精度仍待验证。

## 片中可以核查的三个细节

- 08.8 秒的顶部、左腕和右腕图像来自同一局的 0.85、2.05、8.80 秒。深度按各相机的量程着色。三张图的姿态读数都与控制过程一致。
- 12.8 秒的曲线使用中央组第一次夹起 A 的真实预测值。545 个候选相对转角在 ±1.36 弧度间等距采样，最小预测误差对应 +0.54 弧度，约 +30.9°。此镜头慢放至 0.75 倍。
- 17.6 至 46.6 秒连续原速展示九组。按初态生成器的 film 索引 0 至 8 全取，中央组初始从左到右为 A、P、E、J。全片 25 fps，九宫格 725 帧。每局 980 条关节指令，20 Hz 控制，400 Hz 物理。主动搬运共 27.85 秒，余下时间保持待命。计分取最后连续十个控制时刻。回放重跑全部 8,820 条指令，与记录的实际执行器命令及终态一致。视频额外使用展示相机和补光，不参与控制。

[回放与精度汇总](../artifacts/letters/metrics.json) · [成片逐格检查及摘要](../artifacts/letters/video_audit.json)

## 哪部分靠学习

场景使用 [11M-ACT 固定版本](https://github.com/rippuzzle/11M-ACT/tree/8533bf30343477ed0408229fa8af19685395bbd8) 的双臂、实体字母、控制驱动和目标。逆运动学及笔画夹点参考 [jepa-hl](https://github.com/HHFBM/jepa-hl)。本实验依据公开场景近似复现双臂整理任务，原视频的控制器未得到确认。该公开场景中的 JEPA 也指四个字母，原 ACT 仓库的模型成绩不能用作本实验的 JEPA 对照。

原场景的 80 个起点都已按 JEPA 从左到右排列。新增任务每 24 局覆盖全部排列，位置、偏航独立随机，字母互不重叠，目标区留空。无堆叠、无移动桌面。按几何外形及颜色辨识字母，已知相机外参和桌高，使用彩色和深度图恢复顶面姿态。目标按字母参考中心等距，外轮廓间隙随字形变化。

1. [视觉定位](../mqr/jepa/letter_vision.py)和[控制器](../mqr/jepa/letter_control.py)用顶部粗定位、腕部复测、固定笔画夹点和逆运动学实现接近、闭合、抬升与松手。仅初始化时设置自由物体状态，无焊接、瞬移或隐藏抓附。两臂轮流使用工作区。
2. [预测器](../mqr/jepa/letter_predictor.py)复用仓库的 MQRJEPAGrowWorldModel。12 维正交环按顶部、腕部、携带三个事件更新。携带时模型只得到字母身份和阶段标记，初始角度经记忆传递。JEPA 对每个候选转角预测松手后的表征，与摆正目标表征比较后下发相对转角。关节求解器仍保有执行所需的夹爪基准。未启用动态增环或部署时参数更新。
3. 192 局探索中独立采样转角，768 次尝试里 688 次能复测，这些观测用于训练。另 80 次缺测。探索中 1 局越过速度阈值。训练从有复测的动作取样，存在可见性选择偏差。另取 24 局开发数据。物理 GPU 0 上训练 1,500 步，11,547 个可训练参数，包含表征重建和朝向辅助损失。[训练曲线](../artifacts/letters/metrics.json)记录了正交环、无环与两帧缓存三种拟合。九宫格与额外测试均不参与训练。

## 对照和局限

额外 48 局共两轮全排列。严格成功要求连续十帧四个中心误差各小于 5 mm、每段中心距误差小于 5 mm、偏航绝对值各小于 5°，并通过原场景的数值及到位检查。表中间距和朝向误差取全部末帧。触碰以 20 Hz 采样，不能据此保证连续无碰撞。

| 同起点控制 | 严格成功 | 双指提起 | 平均间距绝对误差 | 平均绝对偏航 |
|---|---:|---:|---:|---:|
| MQR-JEPA | 48/48 | 192/192 | 0.410 mm | 0.286° |
| 同权重清空历史 | 0/48 | 192/192 | 51.32 mm | 32.88° |
| 同数据无环重训 | 0/48 | 190/192 | 49.93 mm | 32.12° |
| 两帧特征缓存重训 | 48/48 | 192/192 | 0.394 mm | 0.328° |
| 直接保留摄像头姿态并几何反转 | 48/48 | 192/192 | 0.282 mm | 0.225° |

当前转角预测用到了历史，简单缓存和解析几何也能完成。无历史组失去角度输入，这个对照不能证明正交结构具有独有优势。单次小规模训练无法估计训练种子方差。还没有证明端到端视觉抓取、在线学习增益、克服内容坍塌或超越官方 JEPA。

追加使用原场景 80 个同序起点，按原到位阈值 20 mm 和 20° 计算，无扰动为 80/80，轻扰动为 59/80，强扰动为 18/80。后两组分别 16、19 局触发不安全标记，计为失败。存在 MuJoCo 加速度不稳定警告，触发后继续积分的末帧不宜用于解释误差幅度。原作的引擎版本和图像管线不同，扰动结果仅供排障。下一步先检查外力和数值稳定性，再比较落位复检、二次抓取以及更长遮挡下的历史记忆。

## 发布内容

[turn_ring.npz](../artifacts/letters/turn_ring.npz) 是九宫格和另测 48 局使用的 MQR-JEPA 转角模型。训练按固定步数停止，只保存最后一次拟合。没有按测试集或检查点排名选优。[汇总文件](../artifacts/letters/metrics.json)保留了下列结果。

| 字段 | 含义 |
|---|---|
| `training` | 探索和开发集的规模、训练超参数及三种模型的开发集指标曲线 |
| `film`、`replay` | 九组视频的控制效果、重新积分的指令总数与夹持统计 |
| `test` | 五个控制器各自运行相同的 48 个乱序起点。表中严格成功对应 `precise` |
| `upstream_starts` | 原场景的三个扰动条件。原判据对应 `success`，出现不安全标记的组省略末帧误差均值 |

仓库不分发训练和评测数据集、逐回合记录、原始控制轨迹、外部仿真资产及对照权重。可用脚本在本地生成记录。两版视频均为成片，校验信息见 [SHA256SUMS](../artifacts/letters/SHA256SUMS)。

## 加载已发布权重并复现

从仓库根目录运行，先按[快速验证](../README.md#快速验证)安装 Python 3.12、PyTorch 2.4、NumPy 1.26、SciPy 1.15 和 MuJoCo 3.3.7。下面两条命令离线核对文件摘要，并用两组相反的合成朝向测试已发布的模型。

```bash
(cd artifacts/letters && sha256sum -c SHA256SUMS)
python -m unittest test_mqr_jepa_letters.Letters.test_published_checkpoint
```

首次仿真用 `--fetch` 从固定版本的 11M-ACT 获取场景、网格和原始评测资源，之后可省略该选项进行离线校验。请先阅读[上游项目](https://github.com/rippuzzle/11M-ACT)的使用条款。下例在支持 EGL 的 Linux 上运行，推理使用 CPU。原测量用 Mesa 渲染，其他后端的相机读数可能略有不同。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python experiments/mqr_jepa_letter_assets.py --fetch
D=$(mktemp -d)
cp artifacts/letters/turn_ring.npz "$D/"
python experiments/mqr_jepa_letters.py --split film --mode ring --workers 3 --output "$D"
python analysis/mqr_jepa_letter_replay.py --folder "$D"
python experiments/mqr_jepa_letters.py --split test --mode ring --workers 4 --output "$D"
```

`$D` 中保留本轮生成的轨迹与统计。对同一目录的记录做逐项复核时，再给对应命令加 `--verify`。清空历史用 `--mode clear`，解析对照用 `--mode geometry`，都可沿用 `$D`。重新采样训练和开发集后才能获得无环、两帧缓存这两组对照权重。

## 可选的训练和视频重制

使用支持 CUDA 的 PyTorch。在同一个 shell 里沿用上面的渲染设置，另外建立输出目录，训练脚本会核对物理 GPU 0。不同硬件和渲染器可能带来数值差异。

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
T=$(mktemp -d)
for panel in train dev; do
  python experiments/mqr_jepa_letters.py --split "$panel" --mode explore --workers 4 --output "$T"
done
python experiments/mqr_jepa_letter_train.py --source "$T" --output "$T"
for mode in ring clear no_ring cache geometry; do
  python experiments/mqr_jepa_letters.py --split test --mode "$mode" --workers 4 --output "$T"
done
python experiments/mqr_jepa_letters.py --split film --mode ring --workers 3 --output "$T"
```

成片制作另需 FFmpeg、OpenCV、SoundFile、Pillow、Noto Sans CJK、DejaVu Sans Mono 和 Lato。中文合成语音使用 sherpa-onnx 2.0.4 与 [Kokoro v1.1-zh](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2) 的 58 号声音。将 `KOKORO_MODEL_DIR` 设为解压后含 `model.onnx` 的目录。下面使用本地重训输出 `$T`。剪辑和解说引用本次测量，重新制作前须核对本地统计与[文案](mqr_jepa_letter_story.py)。

```bash
C=$(mktemp -d)
python analysis/mqr_jepa_letter_replay.py --folder "$T" --cache "$C" --render
python analysis/mqr_jepa_letter_shots.py --folder "$T" --cache "$C" --stage sources
python analysis/mqr_jepa_letter_shots.py --folder "$T" --cache "$C" --stage shots
python analysis/mqr_jepa_letter_audio.py --cache "$C" --kokoro "$KOKORO_MODEL_DIR"
python analysis/mqr_jepa_letter_film.py --folder "$T" --cache "$C"
python analysis/mqr_jepa_letter_film.py --folder "$T" --cache "$C" --portrait
```
