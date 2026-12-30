"""Separate, batch-causal E1 transfer stream, never part of the official score.

The wrapper applies a heading learned from earlier completed batches *after*
each Direct solve. The local residual estimate uses the unmodified forecasts.
The public action history still contains the actual commands sent by the policy.
Only the environment receives the hidden disturbance. Replays after a recall
are independent evaluations and cannot write to the online learner.
"""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_intact_eval as e1
from mqr.jepa.intact_ring import RingConfig
from mqr.jepa.intact_stream import HeadingConfig, HeadingMemory, query_heading, turn_plan
from mqr.jepa.intact_transport import TransportConfig

# Schedule is private to the simulator and recorded only by the evaluator.
# The learner sees only the vector of estimated turns in its finish() call.
SCHEDULE = (("nominal", 4), ("cw20", 3), ("ccw20", 5), ("nominal", 4),
            ("ccw20", 4), ("cw20", 5), ("nominal", 3))
SMOKE = (("ccw20", 2), ("nominal", 1), ("cw20", 1))
BATCH = 24
ARMS = {
    "direct": (None, "off"),
    "identity": ("identity", "off"),
    "ring_once": ("transport_ring", "off"),
    "ring_ema": ("transport_ring", "ema"),
    "ring_replace": ("transport_ring", "replace"),
    "ring_bank": ("transport_ring", "bank"),
    "swap_bank": ("transport_swap", "bank"),
    "sum_bank": ("transport_sum", "bank"),
    "endpoint_bank": ("transport_endpoint", "bank"),
    "command_bank": ("transport_command", "bank"),
    "goal_bank": ("transport_goal", "bank"),
    "late_ring_bank": ("transport_ring", "bank"),
    "late_ring_active": ("transport_ring", "bank"),
    "late_ring_origin": ("transport_ring", "bank"),
    "late_command_bank": ("transport_command", "bank"),
}


def hashes() -> dict:
    return {**e1.runtime_hashes(), "runner": e1.sha256_file(Path(__file__)),
            "stream": e1.sha256_file(ROOT/"mqr/jepa/intact_stream.py")}


def sample_stream(lengths: np.ndarray, available: list[int], smoke: bool) -> tuple:
    """One start per episode, distinct smoke and study pools, same order for all policies."""
    n, m = [BATCH*sum(k for _, k in schedule) for schedule in (SCHEDULE, SMOKE)]
    eligible = [i for i in available if lengths[i] > 25]
    if len(eligible) < n+m:
        raise ValueError("Insufficient unused development trajectories")
    g = np.random.default_rng(631183)
    selected = g.choice(eligible, size=n+m, replace=False).tolist()
    starts = [(i, int(g.integers(lengths[i]-25))) for i in selected]
    test = starts[n:] if smoke else starts[:n]
    schedule = SMOKE if smoke else SCHEDULE
    train = sorted(set(available)-set(selected))
    labels = [(i, k) for i, (k, size) in enumerate(schedule) for _ in range(size)]
    stream = [(i, k, test[j*BATCH:(j+1)*BATCH]) for j, (i, k) in enumerate(labels)]
    return train, stream


def prepare(home: Path, task: str, seed: int, smoke: bool):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from sklearn.preprocessing import StandardScaler
    import eval as evaluator

    if Path(evaluator.__file__).resolve() != e1.REFERENCE/"eval.py":
        raise ImportError("Incorrect reference checkout")
    policy = e1.checkpoint(home, task, seed)
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name=task, overrides=["solver=direct", f"policy={policy}", f"cache_dir={home}",
                      f"eval.num_eval={BATCH}", "seed=631183", "eval.protocol=official",
                      "eval.inference_mode=direct", "sdpa_backend=math"])
    cfg.world.max_episode_steps = 2*cfg.eval.eval_budget
    contract = evaluator.validate_evaluation_contract(cfg)
    if (cfg.plan_config.horizon, cfg.plan_config.receding_horizon, cfg.plan_config.action_block,
            cfg.eval.goal_offset_steps, cfg.eval.eval_budget) != (5, 5, 5, 25, 50):
        raise ValueError("Unexpected E1 planning budget")
    data = evaluator.get_dataset(cfg, cfg.eval.dataset_name)
    manifest, _ = e1.partitions(home, task, cfg.eval.dataset_name, 100)
    pool = json.loads(manifest.read_text())["splits"]["train"]
    train, batches = sample_stream(np.asarray(data.lengths), pool, smoke)
    col = "episode_idx" if "episode_idx" in data.column_names else "ep_idx"
    training = np.isin(data.get_col_data(col).reshape(-1), train)
    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col != "pixels":
            values = data.get_col_data(col)[training]
            proc = StandardScaler().fit(values[~np.isnan(values).any(axis=1)])
            process[col] = proc
            if col != "action":
                process["goal_"+col] = proc
    process["action"] = evaluator.BlockStandardScaler(process["action"])
    model = evaluator.swm.wm.utils.load_pretrained(policy).eval().requires_grad_(False).to("cuda")
    model.interpolate_pos_encoding = True
    metadata = {
        "scope": "development_only_online_heading", "task": task, "train_seed": seed,
        "smoke": smoke, "script_hashes": hashes(), "manifest": e1.sha256_file(manifest),
        "checkpoint": evaluator.audit_checkpoint(policy, home/"checkpoints"),
        "statistics_episodes": e1.array_digest(np.asarray(train, dtype=np.int64)),
        "contract": contract, "plan": OmegaConf.to_container(cfg.plan_config, resolve=True),
        "offset_steps": cfg.eval.goal_offset_steps, "max_steps": cfg.eval.eval_budget,
        "batch_size": BATCH, "versions": {k: importlib.metadata.version(k) for k in (
            "torch", "stable-worldmodel", "torchvision", "mujoco", "transformers", "numpy")},
        "render": {k: os.environ.get(k) for k in ("LP_NUM_THREADS", "MUJOCO_EGL_DEVICE_ID", "MUJOCO_GL")},
    }
    return metadata, batches, (evaluator, cfg, data, model, process)


def capture_nominal_forecasts(model, trace: dict) -> None:
    """Record already computed representations for independent replay, including after warm starts."""
    intent, step = model.goal_intent, model.rollout_one_step
    trace["_motion"] = []

    def observe_start(current, goal, steps_remaining):
        if model._block == 0:
            trace["_motion"].append([current.detach().clone(), goal.detach().clone()])
        return intent(current, goal, steps_remaining)

    def observe_forecast(*args, **kwargs):
        embedding, actions = step(*args, **kwargs)
        trace["_motion"][-1].append(embedding[:, -1].detach().clone())
        return embedding, actions

    model.goal_intent = observe_start
    model.rollout_one_step = observe_forecast


def wrap_solver(solver, heading: float, scaler, trace: dict, late: tuple | None) -> None:
    """Postprocess the public plan and align the previous-action check with issued commands."""
    solve = solver.solve
    trace["before_prior"], trace["after_prior"] = [], []

    @torch.inference_mode()
    def apply_prior(*args, **kwargs):
        result = solve(*args, **kwargs)
        base = result["actions"]
        issued = turn_plan(base, heading, scaler.mean_, scaler.scale_)
        if late is not None and len(trace["solver_calls"]) == 2:
            snapshot, access, radius = late
            info = trace["plans"][1]
            rows = [query_heading(snapshot, e, valid, access, radius)
                    for e, valid in zip(info["signed_primitive_rotation"], info["accepted"])]
            trace["late_lookups"] = rows
            issued = torch.cat([turn_plan(b[None], turn, scaler.mean_, scaler.scale_)
                                for b, (_, turn) in zip(base, rows)])
        trace["before_prior"].append(e1.packed_array(base.numpy()))
        trace["after_prior"].append(e1.packed_array(issued.numpy()))
        if heading != 0.:
            # Stored imagined path is nominal. Check public history against the
            # actual commands rather than an untransmitted reference command.
            record = solver.model._trace
            record.last_action = issued[:, -1].to(record.last_action)
        return {**result, "actions": issued, "mean": [issued]}

    solver.solve = apply_prior


def rollout(context, starts: list, mode: str | None, heading: float, hidden: str,
            late: tuple | None = None) -> dict:
    """Run a complete public SWM wait-mode rollout. No access to the next batch."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from sdpa_policy import sdpa_kernel_context

    evaluator, cfg, data, model, process = context
    swm = evaluator.swm
    solver = instantiate(cfg.solver, model=model)
    policy = swm.policy.WorldModelPolicy(
        solver=solver, config=swm.PlanConfig(**cfg.plan_config), process=process,
        transform={k: evaluator.img_transform(cfg) for k in ("pixels", "goal")})
    episodes, steps = [list(x) for x in zip(*starts)]
    history = evaluator.build_initial_history(data, episodes, steps, 5)
    config = None if mode is None else RingConfig(mode) if mode == "identity" else TransportConfig(mode)
    trace = {}
    instrumented = e1.instrumented_history(evaluator.StatefulActionHistoryPolicy, config, trace)
    policy = instrumented(policy, history)
    scaler = process["action"].scaler
    if isinstance(config, TransportConfig):
        capture_nominal_forecasts(solver.model, trace)
    wrap_solver(solver, heading, scaler, trace, late)
    world = swm.World(**cfg.world, image_shape=(224, 224))
    ports = []
    started = time.time_ns()
    try:
        if hidden != "nominal":
            for wrapper in world.envs.envs:
                inner = wrapper.unwrapped
                if hasattr(inner, "relative") and not inner.relative:
                    raise ValueError("Requires relative two-axis actions")
                port = e1.HiddenActuator(inner.step, hidden)
                inner.step = port
                ports.append(port)
        world.set_policy(policy)
        with sdpa_kernel_context("math"):
            scores = world.evaluate(dataset=data, episodes_idx=episodes, start_steps=steps,
                                    goal_offset=cfg.eval.goal_offset_steps, eval_budget=cfg.eval.eval_budget,
                                    callables=OmegaConf.to_container(cfg.eval.callables, resolve=True), video=None)
        finished = time.time_ns()
    finally:
        for port in ports:
            port.step.__self__.step = port.step
        world.close()
    commands = np.stack(trace.pop("_executed"))
    trace["executed"] = e1.packed_array(commands)
    if ports:
        applied = np.full(commands.shape, np.nan, dtype=np.float32)
        if [len(port.applied) for port in ports] != trace["live_steps"]:
            raise ValueError("Actuator observation length changed")
        for i, port in enumerate(ports):
            applied[:len(port.applied), i] = port.applied
        trace["applied"] = e1.packed_array(applied)
    if mode == "identity":
        trace["identity_latents"] = [e1.packed_array(torch.stack(v, dim=1).cpu().numpy())
                                     for v in trace.pop("_latents")]
    if "_motion" in trace:
        trace["motion_latents"] = [e1.packed_array(torch.stack(v, dim=1).cpu().numpy())
                                   for v in trace.pop("_motion")]
    trace["primitive_mean_scale"] = np.stack([scaler.mean_, scaler.scale_]).tolist()
    return {"heading": heading, "trace": trace, "solver_timing": solver.timing_summary(),
            "episode_successes": list(map(int, scores["episode_successes"])),
            "rollout_started_ns": started, "rollout_finished_ns": finished}


def evidence(record: dict) -> list[float]:
    """Only this vector can be written to the learner. Missing observations are censored."""
    plans = record["trace"].get("plans", [])
    if len(plans) != 2 or "signed_primitive_rotation" not in plans[1]:
        return []
    turn = plans[1]
    return [v for v, ok in zip(turn["signed_primitive_rotation"], turn["accepted"]) if ok]


def run_one(out: Path, arm: str, metadata: dict, batches: list, context) -> None:
    mode, rule = ARMS[arm]
    learner = HeadingMemory(HeadingConfig(rule))
    rows = []
    fork = None
    if out.exists():
        raise FileExistsError(out)
    for b, (phase, hidden, starts) in enumerate(batches):
        before = learner.begin()
        late = None
        if arm.startswith("late_"):
            late = (before, arm.rsplit("_", 1)[-1], learner.cfg.match_radius)
        record = rollout(context, starts, mode, before["heading"] if late is None else 0., hidden, late)
        # With late readout the applied first turn was zero, so evidence is
        # absolute. Convert to a residual relative to the bank's latched value.
        relative = before["heading"] if late is not None else 0.
        event = learner.finish([float(x-relative) for x in evidence(record)])
        committed = time.time_ns()
        # The paired fork starts from the same original HDF5 states. Its
        # outcomes are never passed to the learner.
        shadow = None if fork is None else rollout(context, starts, mode, fork, hidden)
        fork = None
        if arm == "ring_bank" and event["operation"] == "recall":
            bound = learner.cfg.max_heading
            fork = float(np.clip(before["heading"]+event["median"], -bound, bound))
        rows.append({"batch": b, "segment": phase, "hidden": hidden, "starts": starts, "prior": before,
                     "event": event, "committed_ns": committed, "rollout": record, "fresh_fit_fork": shadow})
        print(arm, b, sum(record["episode_successes"]), "/", len(starts),
              "turn", round(float(np.rad2deg(before["heading"])), 2), event["operation"], flush=True)
        gc.collect()
    if hashes() != metadata["script_hashes"]:
        raise RuntimeError("Stream sources changed while running")
    e1.write_json(out, {**metadata, "arm": arm, "config": vars(learner.cfg), "rows": rows})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("tworoom", "pusht"), default="tworoom")
    p.add_argument("--train-seed", type=int, choices=e1.TRAINING_SEEDS, default=3072)
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    gpu = e1.bind_gpu()
    os.environ.update(STABLEWM_HOME=str(args.home.resolve()), SDL_VIDEODRIVER="dummy", HF_HUB_OFFLINE="1")
    metadata, batches, context = prepare(args.home.resolve(), args.task, args.train_seed, args.smoke)
    metadata["gpu"] = gpu
    for name in args.arms:
        path = args.out/f"{args.task}-s{args.train_seed}-{name}.json"
        run_one(path, name, metadata, batches, context)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
