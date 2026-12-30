"""Evaluate the original E1 INTACT Direct and a causal MQR adapter with LeWM.

Use the released checkout without editing it. The checkpoint archives contain
weights only. Prepare their model config from config/train/intact_goal.yaml,
then call upstream eval.run with its own DirectSolver, transforms, history,
episode sampler and environment. Development uses a separate episode manifest.
"""
from __future__ import annotations

import argparse
import base64
import csv
import gc
import hashlib
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (ROOT / "UsedCode" / "JEPA" / "INTACT-JEPA").resolve()
DEFAULT_HOME = ROOT / ".external" / "jepa-study"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REFERENCE))

if TYPE_CHECKING:
    from mqr.jepa.intact_frame import FrameConfig
    from mqr.jepa.intact_ring import RingConfig
    from mqr.jepa.intact_transport import TransportConfig

CANONICAL_SEEDS = (0, 1, 42)
TRAINING_SEEDS = (0, 42, 3072)
TASKS = ("tworoom", "pusht", "reacher", "cube")
ACTUATORS = ("nominal", "cw20", "ccw20", "gain075", "lag1", "cw12", "ccw12", "cw32", "ccw32")
MODES = ("direct", "identity", "ring", "endpoint", "additive", "reverse", "ema",
         "motor_ring", "motor_cache", "motor_reverse", "motor_additive", "motor_mean",
         "motor_random", "path_ring", "path_swap", "path_sum", "path_last")


def sha256_file(path: Path) -> str:
    with path.open("rb") as src:
        digest = hashlib.sha256()
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_hashes() -> dict[str, str]:
    names = ("jepa.py", "module.py", "sdpa_policy.py", "utils.py", "eval.py", "direct_solver.py",
             "history_policy.py", "evaluation_contract.py")
    return {**{name: sha256_file(REFERENCE / name) for name in names},
            "script": sha256_file(Path(__file__)),
            "world": sha256_file(ROOT / "experiments/mqr_jepa_intact_world.py"),
            "frame": sha256_file(ROOT / "mqr/jepa/intact_frame.py"),
            "adapter": sha256_file(ROOT / "mqr/jepa/intact_ring.py"),
            "transport": sha256_file(ROOT / "mqr/jepa/intact_transport.py"),
            "motor": sha256_file(ROOT / "mqr/jepa/intact_motor.py")}


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def array_digest(values: np.ndarray | torch.Tensor) -> str:
    """Hash dtype, shape and storage order independent contents."""
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    arr = np.ascontiguousarray(values)
    h = hashlib.sha256(f"{arr.dtype.str}:{arr.shape}:".encode())
    h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def packed_array(values: np.ndarray) -> dict:
    """Serialize a diagnostic array losslessly after the policy has returned."""
    a = np.ascontiguousarray(values)
    return {"shape": list(a.shape), "dtype": a.dtype.str, "sha256": array_digest(a),
            "zlib_base64": base64.b64encode(zlib.compress(a.tobytes())).decode("ascii")}


class HiddenActuator:
    """Development-only step wrapper, inside the SWM command-history wrapper.

    The solver sees its own commands, never the perturbation or the realized
    inputs. The delay queue starts at rest. One instance per unreset rollout.
    """

    def __init__(self, step, kind: str):
        if kind not in ACTUATORS[1:]:
            raise ValueError("Unknown development actuator")
        self.step = step
        self.kind = kind
        self.previous = np.zeros(2, dtype=np.float32)
        self.applied: list[np.ndarray] = []
        degrees = float(kind[-2:]) if "cw" in kind else 0.
        theta = np.deg2rad(degrees if kind.startswith("ccw") else -degrees)
        c, s = np.cos(theta), np.sin(theta)
        self.rotation = np.array([[c, -s], [s, c]], dtype=np.float64)

    def __call__(self, action: np.ndarray):
        command = np.asarray(action, dtype=np.float32)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("Expected a finite, two-axis primitive command")
        if self.kind == "lag1":
            applied, self.previous = self.previous, command.copy()
        elif self.kind == "gain075":
            applied = .75 * command
        else:
            applied = (self.rotation @ command).astype(np.float32)
        self.applied.append(applied.copy())
        return self.step(applied)


def validate_actuator(split: str, task: str, kind: str) -> None:
    if (kind not in ACTUATORS or (kind != "nominal"
                                  and (split != "dev" or task not in ("tworoom", "pusht")))):
        raise ValueError("Actuator perturbations are restricted to TwoRoom/PushT development episodes")


def bind_gpu() -> str:
    """Pin physical GPU 0 by UUID before importing the upstream evaluator."""
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if not uuid.startswith("GPU-") or torch.cuda.is_initialized():
        raise RuntimeError("Bind GPU before initializing CUDA")
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    # EGL device order is independent of CUDA. A headless host without
    # NVIDIA EGL can explicitly select the Mesa software device.
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA UUID mapping failed")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.18, 0)
    return uuid


def checkpoint(home: Path, task: str, train_seed: int) -> str:
    """Validate the released weight shard and reconstruct the missing Hydra config."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    release = json.loads((home / "meta/e1_MANIFEST.json").read_text())
    pack = next(row for row in release["training_seeds"] if row["seed"] == train_seed)
    shard = next(row for row in pack["shards"] if row["task"] == task)
    path = home / shard["path"]
    if sha256_file(path) != shard["sha256"]:
        raise ValueError(f"Checkpoint digest mismatch for {task} s{train_seed}")
    weights = torch.load(path, weights_only=True, map_location="cpu")
    if len(weights) != shard["tensors"]:
        raise ValueError("Unexpected state dictionary size")
    width = int(weights["action_encoder.patch_embed.weight"].shape[1])
    if width != (25 if task == "cube" else 10):
        raise ValueError("Action block width conflicts with the released task")
    data = {"reacher": "dmc", "cube": "ogb"}.get(task, task)
    with initialize_config_dir(version_base=None, config_dir=str(REFERENCE / "config/train")):
        cfg = compose(config_name="intact_goal", overrides=[f"data={data}", f"seed={train_seed}"])
    if cfg.data.task_name != task or cfg.data.dataset.frameskip != 5:
        raise ValueError("Training configuration does not match evaluation task")
    cfg.model.intent_actor.action_dim = cfg.model.action_encoder.input_dim = width
    config = OmegaConf.to_container(cfg.model, resolve=True, throw_on_missing=True)
    config_path = path.parent / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("A different runtime model config exists beside these weights")
    else:
        write_json(config_path, config)
    return path.relative_to(home / "checkpoints").as_posix()


def canonical_pairs(episode: np.ndarray, step: np.ndarray, seed: int) -> list[tuple[int, int]]:
    """Independent implementation of upstream's sorted row sample, including the -1 bound."""
    ids, inverse = np.unique(episode, return_inverse=True)
    last_step = np.zeros(len(ids), dtype=np.int64)
    np.maximum.at(last_step, inverse, step)
    valid = np.flatnonzero(step <= last_step[inverse] - 25)
    positions = np.random.default_rng(seed).choice(len(valid) - 1, size=100, replace=False)
    selected = np.sort(valid[positions])
    return [(int(episode[i]), int(step[i])) for i in selected]


def partitions(home: Path, task: str, dataset_name: str, n_dev: int) -> tuple[Path, dict]:
    """Reserve full episodes of all three public evaluation samples, using only row metadata."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(home / "datasets" / f"{dataset_name}.h5", "r") as handle:
        episodes = handle["episode_idx" if "episode_idx" in handle else "ep_idx"][:].reshape(-1)
        steps = handle["step_idx"][:].reshape(-1)
        lengths = handle["ep_len"][:].astype(np.int64)
    if not np.array_equal(np.unique(episodes), np.arange(len(lengths))):
        raise ValueError("The reference sampler assumes contiguous zero-based episode IDs")
    pairs = {s: canonical_pairs(episodes, steps, s) for s in CANONICAL_SEEDS}
    reserved = sorted({e for rows in pairs.values() for e, _ in rows})
    # No image, outcome, physical state or expert action is used for selecting development episodes.
    pool = np.setdiff1d(np.flatnonzero(lengths > 25), reserved)
    if n_dev > len(pool):
        raise ValueError(f"Only {len(pool)} disjoint development episodes for {task}")
    requested = min(len(pool), max(n_dev, min(400, len(pool) // 4)))
    dev = np.sort(np.random.default_rng(51211).choice(pool, requested, replace=False))
    train = np.setdiff1d(np.arange(len(lengths)), np.union1d(dev, reserved))
    if n_dev and not len(train):
        raise ValueError("No episodes left for disjoint action statistics")
    path = home / "cache" / f"dev-v2-{task}-{requested}.json"
    write_json(path, {
        "version": 1, "dataset_name": dataset_name, "seed": 51211,
        "num_episodes": len(lengths), "episode_lengths_sha256": hashlib.sha256(lengths.tobytes()).hexdigest(),
        "splits": {"train": train.tolist(), "val": reserved, "test": dev.tolist()},
    })
    return path, pairs


def instrumented_history(upstream: type, ring_config: RingConfig | TransportConfig | FrameConfig | None,
                         trace: dict) -> type:
    """Keep upstream's action history and per-slot buffers. Only wrap the model for MQR arms."""
    from jepa import JEPA
    from mqr.jepa.intact_frame import FrameConfig, FrameFeedback
    from mqr.jepa.intact_ring import DirectRingMixin, RingConfig
    from mqr.jepa.intact_transport import PlanTransport, TransportConfig

    class ObservedJEPA(DirectRingMixin, JEPA):
        transport = None

        @torch.inference_mode()
        def get_action(self, info, horizon=1, prefix_actions=None):
            plan = super().get_action(info, horizon, prefix_actions)
            if self.transport is None:
                return plan
            log = self.ring_log[-1]
            log["unmodified_plan_sha256"] = array_digest(plan)
            final = self.transport.finish(plan, self._prior_slots, log)
            if len(self.ring_log) == 2:
                log["unmodified_plan"] = packed_array(plan.cpu().numpy())
                log["final_plan"] = packed_array(final.cpu().numpy())
            return final

        def goal_intent(self, current, goal, steps_remaining):
            # The identity arm logs outputs already computed for control. Do
            # not introduce a second encoder call or use the expert goal as
            # the actual observation after executing the predicted actions.
            if self.transport is not None and self._block == 0:
                if isinstance(self.transport, FrameFeedback):
                    self.transport.begin(current, goal, self._horizon, self._prior_slots)
                else:
                    self.transport.begin(current, goal, self._horizon)
            elif self.ring_config.mode == "identity" and self._block == 0:
                trace.setdefault("_latents", []).append(
                    [current.detach().clone(), goal.detach().clone()]
                )
            return super().goal_intent(current, goal, steps_remaining)

        def rollout_one_step(self, embedding_history, action, action_history, history_size):
            embedding, actions = super().rollout_one_step(
                embedding_history, action, action_history, history_size
            )
            if self.transport is not None:
                self.transport.write(embedding[:, -1], action)
            elif self.ring_config.mode == "identity":
                trace["_latents"][-1].append(embedding[:, -1].detach().clone())
            return embedding, actions

    class ObservedHistory(upstream):
        def __init__(self, policy, initial_history):
            super().__init__(policy, initial_history)
            self.t = 0
            self.hash = hashlib.sha256()
            trace["initial_history_sha256"] = array_digest(self.history)
            scaler = policy.process["action"].scaler
            trace["action_statistics_sha256"] = array_digest(np.stack([scaler.mean_, scaler.scale_]))
            trace["solver_calls"] = []
            trace["live_steps"] = [0] * len(self.history)
            trace["_executed"] = []
            solve = policy.solver.solve
            frozen = policy.solver.model
            # Count real module executions, including the size of each context,
            # independently of DirectSolver's per-plan timing diagnostics.
            modules = {name: getattr(frozen, name) for name in
                       ("encoder", "predictor", "intent_actor", "action_encoder")}

            def audited_solve(observations, *args, **kwargs):
                # Hash only the tensors actually entering the action law, at
                # the two replanning times. No intermediate images are stored.
                inputs = {k: array_digest(observations[k]) for k in ("pixels", "goal", "action")}
                work = {key: [] for key in modules}
                def track(name):
                    def prehook(module, args):
                        work[name].append(list(args[0].shape))
                    return prehook
                handles = [module.register_forward_pre_hook(track(key)) for key, module in modules.items()]
                try:
                    result = solve(observations, *args, **kwargs)
                finally:
                    for handle in handles:
                        handle.remove()
                trace.setdefault("module_inputs", []).append(work)
                plans = result["actions"]
                if len(plans) != len(self.live) or not torch.isfinite(plans).all():
                    raise ValueError("Invalid actions or live slots")
                trace["solver_calls"].append({
                    "step": self.t, "slots": self.live, "inputs": inputs,
                    "plan_sha256": array_digest(plans),
                    "per_slot_sha256": [array_digest(row) for row in plans],
                })
                if self.t == 0 and ring_config is not None and ring_config.mode == "identity":
                    # The post-run predictor diagnostic can reproduce this
                    # call without re-encoding pixels or inverting the scaler.
                    trace["initial_blocks"] = packed_array(plans.detach().cpu().numpy())
                return result

            policy.solver.solve = audited_solve
            if ring_config is not None:
                base = policy.solver.model
                if type(base) is not JEPA:
                    raise TypeError("This adapter expects the released single-task JEPA class")
                model = ObservedJEPA(**{name: getattr(base, name) for name in (
                    "encoder", "predictor", "action_encoder", "projector", "pred_proj",
                    "intent_actor", "intent_mode", "predict_residual"
                )}).eval()
                if [id(p) for p in base.parameters()] != [id(p) for p in model.parameters()]:
                    raise ValueError("The original frozen parameters must be shared exactly")
                if isinstance(ring_config, (TransportConfig, FrameConfig)):
                    model.reset_ring(RingConfig("identity"))
                    adapter = FrameFeedback if isinstance(ring_config, FrameConfig) else PlanTransport
                    model.transport = adapter(ring_config, scaler.mean_, scaler.scale_)
                    trace["primitive_mean_scale"] = np.stack([scaler.mean_, scaler.scale_]).tolist()
                else:
                    model.reset_ring(ring_config)
                if [id(p) for p in base.parameters()] != [id(p) for p in model.parameters()]:
                    raise ValueError("Online calibration changed the frozen parameter list")
                policy.solver.model = model
                trace["plans"] = model.ring_log

        def get_action(self, info_dict, **kwargs):
            if info_dict.get("_needs_flush") is not None:
                raise RuntimeError("Expected a fresh history in a wait-mode dataset rollout")
            dead = np.asarray(info_dict.get("terminated", np.zeros(len(self.history))), dtype=bool)
            self.live = np.flatnonzero(~dead.reshape(-1)).tolist()
            if ring_config is not None:
                # SWM slices this vector by replan_idx. Slot IDs never enter JEPA.
                info_dict = {**info_dict, "_ring_slot": np.arange(len(self.history))}
            action = super().get_action(info_dict, **kwargs)
            if not np.isfinite(action[self.live]).all():
                raise ValueError("Non-finite action in a live slot")
            for i in self.live:
                trace["live_steps"][i] += 1
            trace["_executed"].append(np.ascontiguousarray(action).copy())
            self.hash.update(np.ascontiguousarray(action).tobytes())
            if self.t < 25:
                trace["first_plan_executed_sha256"] = self.hash.hexdigest()
            trace["all_actions_sha256"] = self.hash.hexdigest()
            self.t += 1
            trace["primitive_steps"] = self.t
            return action

    return ObservedHistory


def reference_successes(home: Path, task: str, train_seed: int, eval_seed: int) -> int:
    with (home / "meta/e1_RESULTS.csv").open() as stream:
        return next(int(r["successes"]) for r in csv.DictReader(stream)
                    if (r["task"], int(r["train_seed"]), int(r["eval_seed"])) == (task, train_seed, eval_seed))


def run_cell(
    evaluator, args: argparse.Namespace, task: str, train_seed: int, seed: int, mode: str,
    policy: str, manifest: Path, pairs: dict, uuid: str,
) -> dict:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from mqr.jepa.intact_ring import RingConfig
    from mqr.jepa.intact_transport import TRANSPORT_MODES, TransportConfig
    from mqr.jepa.intact_frame import FRAME_MODES, FrameConfig
    from experiments.mqr_jepa_intact_world import CubeScheduler, close_world

    home = args.home
    validate_actuator(args.split, task, args.actuator)
    if args.code_hashes != runtime_hashes():
        raise RuntimeError("Evaluation sources changed before cell")
    dev = args.split == "dev"
    n_eval = args.n_dev if dev else 100
    config = None
    if mode in FRAME_MODES:
        if args.intent_only or args.forecast_only:
            raise ValueError("Frame feedback operates on the completed Direct plan")
        config = FrameConfig(mode, gain=args.gain)
    elif mode in TRANSPORT_MODES:
        if args.intent_only or args.forecast_only:
            raise ValueError("Transport is applied only to the emitted Direct plan")
        config = TransportConfig(mode, gain=args.gain)
    elif mode != "direct":
        config = RingConfig(mode=mode, gain=args.gain, harmonic=args.harmonic,
                            steer_intent=not args.forecast_only, steer_prediction=not args.intent_only)
    run_name = f"{args.split}-{task}-s{train_seed}-e{seed}-{mode}"
    root = args.out.resolve()
    output = root / f"{run_name}.json"
    if output.exists():
        raise FileExistsError(f"Preserve existing cell {output}")
    root.mkdir(parents=True, exist_ok=True)
    text_out = home / "cache" / "upstream" / root.name / f"{run_name}.txt"
    with initialize_config_dir(version_base=None, config_dir=str(REFERENCE / "config/eval")):
        cfg = compose(config_name=task, overrides=[
            "solver=direct", f"seed={seed}", f"policy={policy}", f"cache_dir={home}",
            f"eval.num_eval={n_eval}", "eval.protocol=official", "eval.inference_mode=direct",
            "++eval.save_video=false", "sdpa_backend=math", f"output.filename={text_out}",
        ])
    if dev:
        OmegaConf.update(cfg, "eval.episode_manifest", str(manifest), force_add=True)
        OmegaConf.update(cfg, "eval.episode_split", "test", force_add=True)
    if (cfg.plan_config.horizon, cfg.plan_config.receding_horizon, cfg.plan_config.action_block,
            cfg.eval.goal_offset_steps, cfg.eval.eval_budget) != (5, 5, 5, 25, 50):
        raise RuntimeError("Official action, replanning or evaluation budget changed")

    trace = {}
    history = instrumented_history(evaluator.StatefulActionHistoryPolicy, config, trace)
    # The reference entrypoint allocates a new world each time. Release
    # renderers after the full upstream evaluation, including on exceptions.
    worlds = []
    schedules = []
    workers = args.cube_workers if task == "cube" else 1
    if workers < 1 or workers > 16:
        raise ValueError("Use between one and sixteen Cube workers")
    actuators = []
    world_cls = evaluator.swm.World

    def make_world(*pos, **kwargs):
        w = world_cls(*pos, **kwargs)
        worlds.append(w)
        if workers > 1:
            schedules.append(CubeScheduler(w.envs, workers))
        if args.actuator != "nominal":
            for wrapped in w.envs.envs:
                target = wrapped.unwrapped
                if task == "pusht" and not target.relative:
                    raise ValueError("Expected relative commands on PushT")
                port = HiddenActuator(target.step, args.actuator)
                target.step = port
                actuators.append(port)
        return w

    started = time.time_ns()
    try:
        with patch.object(evaluator, "StatefulActionHistoryPolicy", history), \
                patch.object(evaluator.swm, "World", make_world):
            evaluator.run.__wrapped__(cfg)
            finished = time.time_ns()
    finally:
        for port in actuators:
            port.step.__self__.step = port.step
        for scheduler in schedules:
            scheduler.close()
        schedules.clear()
        for w in worlds:
            close_world(w)
        worlds.clear()
    data = json.loads(text_out.with_suffix(".txt.json").read_text())
    metrics = data["metrics"]
    actual_pairs = list(zip(data["eval_episodes"], data["eval_start_steps"]))
    reserved = {e for rows in pairs.values() for e, _ in rows}
    if dev:
        if any(e in reserved for e, _ in actual_pairs):
            raise ValueError("Development episodes overlap public evaluation")
    elif actual_pairs != pairs[seed]:
        raise ValueError("Episode selection differs from upstream sampling")
    success = list(map(int, metrics["episode_successes"]))
    if (len(success) != n_eval or not np.isclose(100 * sum(success) / n_eval, metrics["success_rate"])
            or metrics["candidate_action_sequences"] or metrics["get_cost_calls"]):
        raise ValueError("Score denominator or Direct search budget mismatch")
    if len(trace["solver_calls"]) != metrics["solver_timing"]["num_solves"]:
        raise RuntimeError("Incomplete solver trace")
    actions = np.stack(trace.pop("_executed"))
    trace["executed"] = packed_array(actions)
    if args.actuator != "nominal":
        if [len(port.applied) for port in actuators] != trace["live_steps"]:
            raise RuntimeError("Actuator logs do not match calls on live slots")
        applied = np.full(actions.shape, np.nan, dtype=np.float32)
        for i, port in enumerate(actuators):
            applied[:len(port.applied), i] = port.applied
        trace["applied"] = packed_array(applied)
    if mode == "identity":
        trace["identity_latents"] = [
            packed_array(torch.stack(values, dim=1).float().cpu().numpy())
            for values in trace.pop("_latents")
        ]
    # solver.model is injected at instantiation by eval.py and remains "???" in Hydra.
    cfg_common = OmegaConf.to_container(cfg, resolve=True)
    cfg_common.pop("output")
    cfg_common.pop("cache_dir")
    cfg_common["eval"].pop("episode_manifest", None)
    if args.code_hashes != runtime_hashes():
        raise RuntimeError("Evaluation sources changed during cell")
    record = {
        "task": task, "split": args.split, "train_seed": train_seed, "eval_seed": seed, "mode": mode,
        "actuator": args.actuator,
        "rollout_started_ns": started, "rollout_finished_ns": finished,
        "method": "INTACT E1 Direct" if config is None else f"INTACT E1 Direct + {mode}",
        "adapter": asdict(config) if config else None, "n_eval": n_eval,
        "successes": sum(success), "episode_successes": success, "starts": actual_pairs,
        "packaged_direct_successes": None if dev else reference_successes(home, task, train_seed, seed),
        "checkpoint": data["checkpoint_audit"], "sdpa": data["sdpa"],
        "runtime_source_sha256": {k: v for k, v in args.code_hashes.items() if k.endswith(".py")},
        "script_sha256": args.code_hashes["script"],
        "adapter_sha256": args.code_hashes["adapter"],
        "motor_sha256": args.code_hashes["motor"],
        "transport_sha256": args.code_hashes["transport"],
        "frame_sha256": args.code_hashes["frame"],
        "world_sha256": args.code_hashes["world"],
        "simulation_workers": workers,
        "reference_commit": subprocess.check_output(["git", "-C", str(REFERENCE), "rev-parse", "HEAD"], text=True).strip(),
        "solver_timing": metrics["solver_timing"], "eval_seconds": data["eval_total_time"],
        "physical_gpu_uuid": uuid, "torch": str(torch.__version__), "action_history": data["action_history_protocol"],
        "render_environment": {k: os.environ.get(k) for k in (
            "MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "PYOPENGL_PLATFORM", "LP_NUM_THREADS", "SDL_VIDEODRIVER"
        )},
        "goal_offset": 25, "primitive_budget": 50, "action_block": 5, "H": 5, "RH": 5,
        "trace": trace, "statistics": "exclude_dev_and_reserved" if dev else "upstream_all",
        "manifest_sha256": sha256_file(manifest) if dev else None,
        "evaluation_config": cfg_common, "contract": data["evaluation_contract"],
        "environment_seeds": metrics.get("seeds"),
        "versions": {name: importlib.metadata.version(name) for name in (
            "mujoco", "torchvision", "stable-worldmodel", "stable-pretraining", "transformers", "numpy",
            "scikit-learn"
        )},
    }
    write_json(output, record)
    print("RESULT", run_name, sum(success), "/", n_eval, flush=True)
    return record


def main() -> None:
    from mqr.jepa.intact_frame import FRAME_MODES
    from mqr.jepa.intact_transport import TRANSPORT_MODES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=DEFAULT_HOME)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", required=True)
    parser.add_argument("--train-seeds", type=int, choices=TRAINING_SEEDS, nargs="+", default=[3072])
    parser.add_argument("--split", choices=["dev", "official"], default="dev")
    parser.add_argument("--eval-seeds", type=int, nargs="+")
    parser.add_argument("--n-dev", type=int, default=100)
    parser.add_argument("--actuator", choices=ACTUATORS, default="nominal",
                        help="Development only. Store each perturbation in its own directory.")
    parser.add_argument("--cube-workers", type=int, default=1,
                        help="Independent Cube step masks. 1 keeps the original serial scheduler.")
    parser.add_argument("--modes", choices=MODES+TRANSPORT_MODES+FRAME_MODES, nargs="+",
                        default=["direct", "identity", "ring"])
    parser.add_argument("--gain", type=float, default=0.5)
    parser.add_argument("--harmonic", type=float, default=0.75)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--forecast-only", action="store_true")
    group.add_argument("--intent-only", action="store_true")
    args = parser.parse_args()
    for task in args.tasks:
        validate_actuator(args.split, task, args.actuator)
    args.code_hashes = runtime_hashes()
    args.home = args.home.resolve()
    dev = args.split == "dev"
    seeds = args.eval_seeds or ([32171] if dev else CANONICAL_SEEDS)
    if any((seed in CANONICAL_SEEDS) == dev for seed in seeds):
        raise ValueError("Use distinct development and official evaluation seeds")
    if args.n_dev <= 0:
        raise ValueError("Development count must be positive")
    os.environ["STABLEWM_HOME"] = str(args.home)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    uuid = bind_gpu()
    evaluator = importlib.import_module("eval")
    if Path(evaluator.__file__).resolve() != REFERENCE / "eval.py":
        raise ImportError("Expected the upstream evaluator")
    for task in args.tasks:
        dataset = {"pusht": "pusht_expert_train", "cube": "ogbench/cube_single_expert"}.get(task, task)
        split, pairs = partitions(args.home, task, dataset, args.n_dev if dev else 0)
        for train_seed in args.train_seeds:
            policy = checkpoint(args.home, task, train_seed)
            for seed in seeds:
                for mode in args.modes:
                    run_cell(evaluator, args, task, train_seed, seed, mode, policy, split, pairs, uuid)
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
