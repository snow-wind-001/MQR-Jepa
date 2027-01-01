# 双臂积木叠塔

场景沿用 [11M-ACT 的双 PiPER 机械臂及执行器](https://github.com/rippuzzle/11M-ACT/tree/8533bf30343477ed0408229fa8af19685395bbd8)，将字母替换为边长 42 mm 的三个自由方块。三块相互接触并受重力影响。桌面方框和正面点数只供显示，积木没有执行器、焊接或运动捕获约束。只有初始化和离线画面回放设置物体位姿。

左臂搬蓝块，右臂叠绿块，左臂封顶红块。双臂轮流使用共享工作区。目标中心位于桌面坐标 (0, −74) mm，各层中心高度分别为 21、63、105 mm。每次从各自指定的可达区域随机采样初态，初始偏航在 ±0.65 弧度以内。控制器用一帧 800×600 的顶部 RGB-D、已知方块大小、颜色和相机标定估计初态，用正方形四阶矩和边缘拟合求偏航。已知偏航范围消除了正方形的四重歧义。顺序、夹点、逆运动学和运送轨迹由程序指定。回调只在各块提起后决定相对转角。释放后的真值朝向由仿真器测量，仅用于评分和跨局反馈。

## 单项核对

[24 个新起点的逐局结果](scores.json)使用 801 至 824 号种子。相同起点及感知读数配对，每组两遍物理运行逐项一致。

| 相对转角 | 成功 | 三块均双指提起 | 末帧平均三维误差 | 末帧平均绝对偏航 |
|---|---:|---:|---:|---:|
| 几何反转 | 24/24 | 24/24 | 0.397 mm | 0.008° |
| 相对转角为零 | 0/24 | 24/24 | 0.384 mm | 18.130° |

成功要求最后连续 20 条指令均满足逐块中心误差小于 5 mm、绝对偏航小于 5°、竖直轴与世界竖直轴点积大于 0.995。每块至少一次在对应夹爪两指同时接触时比初始位置抬高 30 mm 以上。出现双臂互碰、采样速度绝对峰值达到 50 或缺少任何一次抓放都判失败。物理积分 400 Hz，指令和接触检查 20 Hz，短于采样间隔的碰撞可能漏检。

关闭回转主要损失朝向精度，两组均能把方块堆在一起。该对照说明相对转角会改变规定的任务分数。已标定的简单几何法足以完成本面板，无法据此主张必须学习或使用正交环。

## 视频与复现

[学习版](learned_takes.json)在已知任务键条件下重放增环模型，转角决策输入人为加 9°。夹取定位仍使用未加偏置的顶部相机读数。前 26.72 秒是重访编号 8300 的完整过程，后 9.28 秒切入编号 8301 的第三层操作。两局均成功。录制核对了原重访记录中的偏置后输入角、执行转角、末帧角和成败。[几何版](geometry_takes.json)使用编号 7 与 8，不含学习模块，两版起点不同。展示相机和补光不参与控制。100 Hz 记录每隔四帧抽取一帧得到 25 fps 原速画面，第二局从第 436 个视频帧开始。

从仓库根目录运行，使用 MuJoCo 3.3.7。先按字母场景说明准备固定版本资产。在本次机器上使用 Mesa EGL 设备 4 进行感知。其他主机请按实际设备调整，精确轨迹核验依赖一致的渲染与数值环境。

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=4 LP_NUM_THREADS=2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
python -B experiments/mqr_jepa_letter_assets.py
python -B test_mqr_jepa_bimanual_stack.py
python -B experiments/mqr_jepa_bimanual_stack.py verify
C=$(mktemp -d)
python -B experiments/mqr_jepa_bimanual_stack.py record --cache "$C" --checkpoint analysis/skill_checkpoints/bimanual08/deployment.json
python -B experiments/mqr_jepa_bimanual_stack.py render --cache "$C" --learned --video "$C/stack_learned.mp4"
```

几何版复现时从录制命令中删除 `--checkpoint` 和路径，渲染命令中删除 `--learned`，使用另一个缓存目录和视频文件名。展示可改用独立的 EGL 设备。录制步骤逐局核对完整轨迹摘要及评分，渲染步骤再次检查缓存完整性。若使用不同渲染后端，请用 `evaluate --report <新路径>` 独立导出对照测量。
