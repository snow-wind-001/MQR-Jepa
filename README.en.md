# MQR-JEPA

[简体中文](README.md) · **English** · [Architecture](analysis/mqr_jepa_v4_network_architecture.md) · [Research notes](analysis/mqr_jepa_v4_route_a_control.md) · [MIT license](LICENSE)

MQR-JEPA is a PyTorch research project on memory and online adaptation for robotic control. It combines orthogonal memory from the Möbius Quantum Ring (MQR) with a Joint Embedding Predictive Architecture (JEPA). The central question is whether a robot can use past actions and newly observed outcomes to improve its next prediction and its next action.

The repository includes algorithms, simulators, experiment runners, checks, research reports and the wrist-turn checkpoint for the dual-arm demo. Datasets, episode logs, third-party repositories and upstream models are separate. The quick checks below use a CPU and synthetic inputs.

## Dual-arm transfer and online calibration · Milestone 08

[Method film](artifacts/bimanual08/method.mp4) · [Experiment film](artifacts/bimanual08/experiment.mp4) · [Report in Chinese](analysis/mqr_jepa_skills08_bimanual.md) · [Deployment weights](analysis/skill_checkpoints/bimanual08/deployment.json)

Two five-minute Mandarin films cover letter placement, block stacking, cooperative rod transport and a fixture with two independently turning cube faces. A shared learner calibrates orientation commands while scripted routines handle grasping and motion. Across 163 simulated episodes with unannounced measurement shifts, growing memory and a small cache each passed 127 episodes. Immediate calibration passed 135. Physical robot tests are under development.

## Dual-arm pick and place

[![Nine simulated starting layouts](artifacts/letters/media/MQR-JEPA-grid.jpg)](artifacts/letters/media/MQR-JEPA-grid.mp4)

[60-second landscape video](artifacts/letters/media/MQR-JEPA-grid.mp4) · [Portrait video](artifacts/letters/media/MQR-JEPA-portrait.mp4) · [Chinese captions](artifacts/letters/media/MQR-JEPA.srt) · [Checkpoint](artifacts/letters/turn_ring.npz) · [Metrics](artifacts/letters/metrics.json) · [Study and commands](analysis/mqr_jepa_letter_demo.md)

Two PiPER arms take turns arranging J, E, P and A at 89 mm center spacing in MuJoCo 3.3.7. An overhead camera and two wrist cameras provide RGB-D observations. MQR-JEPA uses pre-grasp orientation history to score 545 wrist turns. A geometric controller handles grasping, transport and release.

All nine filmed trials passed. On a separate set of 48 shuffled starts, the model passed the strict test **48/48** times with **0.410 mm** mean absolute spacing error at the final frame. Clearing history yielded 0/48. A two-frame cache and a geometric baseline both achieved 48/48. The experiment shows use of history. An advantage specific to orthogonal memory and performance on physical robots remain unproven.

## From prediction to control

1. Encode the current observation and goal. The model supports physical state vectors as well as RGB images with proprioception.
2. Compare the previous prediction with the observation. An event ring stores history. A dynamics ring processes prediction errors after an action has been executed.
3. Project active rings into a shared memory of fixed width. The predictor and action head keep the same interface when a ring is added. Its output projection starts at zero by default.
4. Commit actions before updating the readout with later observations. The experiments measure prediction errors, commands sent to the simulator and task success separately to isolate the effects of memory, feedback and action correction.

[Control diagram](docs/figures/mqr_jepa_grow_v4_architecture.svg) · [Memory and growth diagram](docs/figures/mqr_jepa_grow_v4_memory.svg)

## Quick checks

These commands target Linux with Python 3.12. They use the CPU build of PyTorch and MuJoCo 3.3.7 for the local simulation tasks. Run the Python commands from the repository root.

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

The four suites check orthogonality, output preservation at ring insertion, causal online updates and predictor context. One test skips when the historical Go24 archive is absent. The last command writes a numerical verification summary to `analysis/results/mqr_jepa/`.

### Check ring insertion in one control step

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

Expected output is `2 (2, 2)`. Both calls start with empty history to check that adding a ring preserves the action at insertion. To run a continuous episode, pass `info["state"]` as the next call's `state` argument and supply the last action actually executed. The randomly initialized example tests the interface only.

## Code guide

| Research question | Entry points |
|---|---|
| How does MQR implement its parameterization, fixed points and gradient protection? | [unitary.py](mqr/unitary.py) · [ring.py](mqr/ring.py) · [online.py](mqr/online.py) |
| How does history affect JEPA predictions and actions? | [grow_world_model.py](mqr/jepa/grow_world_model.py) · [predictor_fusion.py](mqr/jepa/predictor_fusion.py) · [forecast_context.py](mqr/jepa/forecast_context.py) |
| When should the controller update a readout, retrieve an old one or grow memory? | [grow_online.py](mqr/jepa/grow_online.py) · [grow_admission.py](mqr/jepa/grow_admission.py) · [motor_lattice.py](mqr/jepa/motor_lattice.py) |
| How is representation collapse measured? | [sadl.py](mqr/jepa/sadl.py) · [spatial_training.py](mqr/jepa/spatial_training.py) · [Short RGB training study](analysis/mqr_jepa_rgb_content_results.md) |
| How are physical transfer and continual learning evaluated? | [Calibration](experiments/mqr_jepa_exp2_calibration.py) · [Continual growth](experiments/mqr_jepa_exp3_continual_grow.py) |
| How are control outcomes checked? | [Runners](experiments/) · [Protocols and independent checks](analysis/) · [Execution tests](test_mqr_jepa_lattice_execution.py) |

## Evidence so far

Each row describes a separate comparison. Counts refer to combinations of model weights and starting states. The primary E1 experiment used three released checkpoints and a Direct baseline run on the same machine. Rendering backends, development streams and real recordings are reported separately. Most linked research notes are in Chinese.

| Study | Reference | Tested method | Interpretation |
|---|---:|---:|---|
| [E1, four tasks, preselected progress ring](analysis/mqr_jepa_e1_results.md) | 3,144 / 3,600 | 3,116 / 3,600 | 28 fewer successes, with losses concentrated in Reacher |
| [E1, four tasks, visual calibration](analysis/mqr_jepa_marker_panel_results.md) | 3,144 / 3,600 | 3,166 / 3,600 | Mesa rendering with additional visual tracking and calibration. Immediate correction alone reached 3,167 / 3,600 |
| [LeWM Reacher, image and command history](analysis/mqr_jepa_visual_port_results.md) | 409 / 500 | 473 / 500 | Extra starts and readout training. The final image and full commands also reached 473, GRU reached 477 |
| [E1, four tasks, late feedback](analysis/mqr_jepa_kernel_adjoint_results.md) | 3,144 / 3,600 | 3,148 / 3,600 | Four more successes. The interval for the difference includes zero |
| [PushT, two-stage action correction](analysis/mqr_jepa_staged_repeat_results.md) | 788 / 900 | 820 / 900 | Uses additional simulated demonstrations and backpropagation. The matched correction without a ring reached 814 / 900 |
| [PushT, contact path correction](analysis/mqr_jepa_feedback_repeat_results.md) | 788 / 900 | 833 / 900 | Uses extra supervision, derivatives and prediction calls. Freezing the new online readout left every success and failure unchanged |
| [PushT, two simulated development streams without regime labels](analysis/mqr_jepa_motor_lattice_results.md) | Frozen correction 1,074 and 1,029 / 1,800 | Dynamic cascade 1,212 and 1,177 / 1,800 | Exponential filters with the same poles issued identical commands. A fixed three-stage model scored slightly higher |

The [UR5 study](analysis/mqr_jepa_ur5_horizons_results.md) predicts end-effector displacement from recorded commands. Physical closed-loop robot control remains untested. The evidence supports further work on online correction. A general advantage over simpler memories and a solution to representation collapse remain open research questions.

## Optional upstream visual evaluation

Use a separate environment for the [INTACT-JEPA E1 protocol](analysis/mqr_jepa_e1_protocol.md). Follow the [upstream installation instructions](https://github.com/zju3dv/INTACT-JEPA). The recorded experiments used Python 3.10, PyTorch 2.6.0, MuJoCo 3.8.1, an NVIDIA GPU and EGL. Scripts that read HDF5 recordings also need `h5py` and `hdf5plugin`. The evaluation runner selects physical GPU 0 by UUID. Record the renderer and checkpoint revision when comparing results.

```bash
git clone https://github.com/zju3dv/INTACT-JEPA.git UsedCode/JEPA/INTACT-JEPA
git -C UsedCode/JEPA/INTACT-JEPA checkout 69f8a2e96c00417a1df1b321e736d2e2634ebe30
python -m experiments.mqr_jepa_intact_assets --help
python -m experiments.mqr_jepa_intact_eval --help
```

The [asset preparation script](experiments/mqr_jepa_intact_assets.py) checks local files under `.external/jepa-study/` offline by default. Downloads require an explicit `--fetch`. Full comparisons require the corresponding upstream models, environments and task data. References to `analysis/results/` and `UsedCode/` in reports point to locally generated records or external sources. Generate the relevant records before running their independent checks.

The project code is released under the [MIT license](LICENSE). External repositories, models and datasets retain their own licenses.
