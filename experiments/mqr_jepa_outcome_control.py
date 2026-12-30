"""PushCube v4 development study of reward-driven rule transfer, contact and ring utility.

The policy sees only neutral observations, actions, contact events and a binary
environmental outcome. The evaluator alone can use hidden goals or run paired
branches. The original Exp3 protocol and its protected seed pools are separate.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import gzip
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import mqr_jepa_exp3_continual_grow as ex
from experiments.mqr_jepa_v4_eval import RESERVED_EXTERNAL_SEED_RANGES, SPLIT_SEEDS
from mqr.jepa import continual_stream_v4 as stream
from mqr.jepa.grow_prediction import open_loop_errors
from mqr.jepa.grow_world_model import MQRJEPAGrowConfig, MQRJEPAGrowWorldModel
from mqr.jepa.push_dynamics import ContactServo, SourcePush
from mqr.jepa.push_value import Decision, PushValueAgent, ValueConfig

ROOT = Path(__file__).resolve().parents[1]
DEV = (9401, 9403, 9405, 9407, 9409, 9411)
REPLICATION = tuple(range(14201, 14232, 2))
SOURCE = ex.Exp3RunConfig(episodes_per_phase=8, train_phase_a_episodes=96, base_train_steps=160,
                          balanced_base=True, sadl_demand_type="vicreg")
ARMS = {
    "frozen": None,
    "fixed_no_reward": ValueConfig(growth="none", reward_updates=False, control="fixed"),
    "no_reward": ValueConfig(growth="none", reward_updates=False),
    "fixed": ValueConfig(growth="none", control="fixed"),
    "free": ValueConfig(growth="none", control="free"),
    "no_growth": ValueConfig(growth="none"),
    "readout": ValueConfig(growth="readout"),
    "sum": ValueConfig(growth="sum"),
    "actor": ValueConfig(feature="actor"),
    "memory": ValueConfig(feature="memory"),
    "memory_poly": ValueConfig(feature="memory_poly"),
    "actor_response": ValueConfig(feature="jepa"),
    "no_innovation": ValueConfig(use_innovation=False),
    "raw_history": ValueConfig(neutral_body=False),
    "jitter": ValueConfig(neutral_body=False, jitter_events=True),
    "no_context": ValueConfig(motor_context=False),
    "no_routing": ValueConfig(reward_routing=False),
    "current": ValueConfig(feature="current", growth="none"),
    "full": ValueConfig(),
}


def check_seeds(seeds: Sequence[int]) -> None:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected a nonempty list of different seeds")
    for s in seeds:
        if (s < 0 or s in SPLIT_SEEDS["holdout"] or s in SPLIT_SEEDS["fresh"]
                or any(lo <= s <= hi for lo, hi in RESERVED_EXTERNAL_SEED_RANGES.values())):
            raise ValueError(f"Seed {s} is outside this development study")


def source_stream(seed: int) -> list[stream.StreamEpisodeV4]:
    phases = [stream.StreamPhaseSpec(name="A_train", n_episodes=SOURCE.train_phase_a_episodes,
                                     physics_shift="nominal", decision_rule="nominal",
                                     expected_mechanism="nominal", delay=16, n_events=2)]
    return stream.build_continual_stream_v4(
        seed=seed * 1009 + 17, cfg=stream.ContinualStreamConfig(episodes_per_phase=8), phases=phases
    ).episodes


def source_view(episodes: Sequence[stream.StreamEpisodeV4]) -> list[SourcePush]:
    """Whitelist only source observations and demonstrated actions for the online learner."""
    return [SourcePush(ep.obs_seq, ep.hist_actions, ep.goal_obs, ep.nav_obs, ep.nav_actions) for ep in episodes]


def _file_hashes() -> dict[str, str]:
    files = ("grow_world_model", "grow_prediction", "continual_stream_v4", "contact_benchmark_v4",
             "zero_fusion", "push_dynamics", "push_history", "push_value")
    paths = [ROOT / "mqr" / "jepa" / (name + ".py") for name in files]
    paths.extend([Path(__file__).resolve(), Path(ex.__file__).resolve()])
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}


def _cache_key(seed: int, device: str, demos: Sequence[SourcePush]) -> str:
    """Reject stale source checkpoints, including changes to the nominal trajectory contents."""
    source_files = {name: sig for name, sig in _file_hashes().items()
                    if not name.endswith(("push_dynamics.py", "push_history.py", "push_value.py",
                                          "mqr_jepa_outcome_control.py", "grow_prediction.py"))}
    protocol = (seed, device, asdict(SOURCE), source_files, str(torch.__version__), str(mujoco.__version__))
    h = sha256(json.dumps(protocol, sort_keys=True).encode())
    for d in demos:
        for arr in (d.prefix, d.staging_actions, d.goal_obs, d.observations, d.actions):
            h.update(arr.tobytes())
    return h.hexdigest()


def _pin_gpu_zero() -> str:
    """Select physical GPU 0 by UUID before CUDA is initialized, even with a reordered mask."""
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if not uuid.startswith("GPU-") or torch.cuda.is_initialized():
        raise RuntimeError("Could not select physical GPU 0 before CUDA initialization")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    if torch.cuda.device_count() != 1 or not torch.cuda.is_available():
        raise RuntimeError("Physical GPU 0 is unavailable")
    return uuid


def prepare(seed: int, directory: Path, device: str, gpu_uuid: str | None = None) -> Path:
    """Train only the nominal model. Online evaluation uses a separate CPU instance per arm."""
    check_seeds([seed])
    torch.set_num_threads(1)
    training = source_stream(seed)
    key = _cache_key(seed, device, source_view(training))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"source_{seed}_{key[:16]}.pt"
    if path.exists():
        return path
    started = time.perf_counter()
    model = ex._train_phase_a_mqr_base(training, 27, 2, SOURCE, seed=seed, device=device).cpu()
    cache = dict(key=key, seed=seed, config=asdict(model.cfg), state=model.state_dict(), device=device,
                 gpu_uuid=gpu_uuid, training_s=time.perf_counter() - started)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(cache, tmp)
    tmp.replace(path)
    print(f"[nominal] {seed} {device} {cache['training_s']:.1f}s", flush=True)
    return path


def load_source(seed: int, directory: Path, device: str, demos: Sequence[SourcePush]) -> tuple:
    key = _cache_key(seed, device, demos)
    path = directory / f"source_{seed}_{key[:16]}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["key"] != key or saved["seed"] != seed or saved["device"] != device:
        raise ValueError("Source cache mismatch")
    model = MQRJEPAGrowWorldModel(MQRJEPAGrowConfig(**saved["config"]))
    model.load_state_dict(saved.pop("state"))
    saved["state_file_sha256"] = sha256(path.read_bytes()).hexdigest()
    return model.eval().requires_grad_(False), saved



def make_stream(seed: int, n: int, training: Sequence[stream.StreamEpisodeV4],
                protocol: str) -> stream.ContinualStreamV4:
    """Canonical stream, or unannounced irregular switches under identical nominal motor physics."""
    cfg = stream.ContinualStreamConfig(episodes_per_phase=n)
    phases = None
    offset = 53
    if protocol == "matched":
        rng = np.random.default_rng(seed * 1009 + 271)
        offset = 273
        # All phases share the same physics distribution. No context keys or reset signals.
        rules = [("A", "nominal"), ("B", "rule_b_existing_mem"), ("A2", "nominal"),
                 ("B2", "rule_b_existing_mem"), ("D", "collision_d"), ("A3", "nominal"),
                 ("D_revisit", "collision_d")]
        phases = [stream.StreamPhaseSpec(name, max(5, n + int(rng.integers(-3, 4))),
                                         decision_rule=rule, delay=16, n_events=3,
                                         is_revisit_of="D" if name == "D_revisit" else None)
                  for name, rule in rules]
    elif protocol != "standard":
        raise ValueError("Invalid stream protocol")
    return stream.build_continual_stream_v4(
        seed=seed * 1009 + offset, cfg=cfg, phases=phases, train_episodes_for_overlap_check=training)


def preflight(seed: int) -> dict:
    cfg = stream.ContinualStreamConfig(episodes_per_phase=16)
    audit = stream.build_continual_stream_v4(seed=seed * 1009 + 211, cfg=cfg)
    return dict(seed=audit.seed, integrity=audit.integrity,
                **stream.verify_stream_antishortcut_gate(audit.episodes, max_shortcut_acc=.55))


def reset(env: stream.ContinualRobotEnvWrapper, ep: stream.StreamEpisodeV4, *,
          mirror: bool = False) -> tuple[np.ndarray, tuple]:
    """Evaluator-only reset, including an optional hidden-rule intervention."""
    mem = (0., 0., 0., .85 * ep.query_bit)
    goal = ep.goal_xy.copy()
    if mirror:
        goal[1] *= -1.
    obs = env.reset_episode_state(
        goal_xy=goal, obs_goal_xy=ep.obs_goal_xy, qpos=ep.init_qpos, qvel=ep.init_qvel,
        shift_name=ep.physics_shift, env_params=ep.env_params, mem_4d=mem,
        obs_noise_std=ep.obs_noise_std, act_noise_std=ep.act_noise_std, noise_seed=ep.noise_seed)
    return obs, mem


@dataclass
class Rollout:
    obs: np.ndarray
    actions: np.ndarray
    success: bool
    wall: bool
    first_contact: int
    impacts: int
    forecast: dict
    action_ms: float

    def record(self, ep: stream.StreamEpisodeV4) -> dict:
        return dict(index=ep.episode_idx, phase=ep.phase_name, success=self.success,
                    wall=self.wall, steps=len(self.actions), first_contact=self.first_contact,
                    impacts=self.impacts, action_ms=self.action_ms, forecast=self.forecast,
                    actions_sha256=sha256(self.actions.tobytes()).hexdigest())


def motion_errors(forecasts: list, obs: np.ndarray, contacts: list[bool]) -> dict:
    """Score prequential velocity predictions against observations, with matched naive baselines."""
    if not forecasts:
        return {}
    hit = np.asarray(contacts, dtype=bool)
    expect = np.asarray([f.contact for f in forecasts])
    values = {
        "pusher": np.stack([f.pusher for f in forecasts]) - 2 * obs[1:, 2:4],
        "free": np.stack([f.free for f in forecasts]) - 2 * obs[1:, 2:4],
        "cube": np.stack([f.cube for f in forecasts]) - 2 * obs[1:, 7:9],
        "persist": 2 * (obs[:-1, 7:9] - obs[1:, 7:9]),
    }
    result = dict(tp=int((hit & expect).sum()), fp=int((~hit & expect).sum()),
                  fn=int((hit & ~expect).sum()))
    for name, error in values.items():
        sq = np.mean(np.square(error), axis=1)
        result[name] = float(sq.mean())
        result[name + "_hit"] = float(sq[hit].mean()) if hit.any() else None
    return result


def execute(env: stream.ContinualRobotEnvWrapper, ep: stream.StreamEpisodeV4,
            servo: ContactServo | None, *, frozen=None, score_motion: bool = False) -> Rollout:
    """Deliver only current observation and physical telemetry. Stop on collision-free success."""
    if (servo is None) == (frozen is None):
        raise ValueError("Provide exactly one policy")
    obs, mem = reset(env, ep)
    states = [obs]
    previous = ep.prev_action.copy()
    actions, contacts, forecasts = [], [], []
    wall = success = False
    elapsed = 0.
    for t in range(env.max_steps):
        start = time.perf_counter()
        a = servo.action(obs) if servo is not None else frozen(obs, t, previous)
        elapsed += time.perf_counter() - start
        if servo is not None and score_motion:
            forecasts.append(servo.predict(obs, a))
        nxt, info = env.step_physics(a, mem_4d=mem)
        hit = bool(info["pusher_cube_contact"])
        collision = bool(info["contact_violation"])
        if servo is not None:
            servo.observe(obs, a, nxt, contact=hit, wall=collision)
        states.append(nxt)
        contacts.append(hit)
        actions.append(a)
        obs, previous = nxt, a
        wall |= collision
        success = bool(info["reached"] and not wall)
        if success:
            break
    obs_array = np.stack(states)
    return Rollout(obs_array, np.stack(actions), success, wall,
                   contacts.index(True) if any(contacts) else -1, sum(contacts),
                   motion_errors(forecasts, obs_array, contacts), elapsed * 1e3 / len(actions))


def compare_servos(env: stream.ContinualRobotEnvWrapper, ep: stream.StreamEpisodeV4,
                   learner: PushValueAgent, decision: Decision, actual: Rollout) -> dict:
    """Hold the selected side fixed, independently of the outcome and all hidden labels."""
    geometry = learner.geometry
    aim = geometry.aim(decision.history.neutral, decision.side)
    flow = decision.history.flow
    controls = {
        "fixed": ContactServo(geometry, geometry.nominal, aim, compensate=False),
        "free": ContactServo(geometry, flow, aim, compensate=False),
        "fixed_response": ContactServo(geometry, flow, aim, fit_response=False),
    }
    result = {}
    for name, controller in controls.items():
        run = execute(env, ep, controller)
        common = min(len(actual.actions), len(run.actions))
        delta = float(np.max(np.abs(actual.actions[:common] - run.actions[:common])))
        result[name] = dict(success=run.success, wall=run.wall, steps=len(run.actions),
                            impacts=run.impacts, first_contact=run.first_contact, max_delta=delta)
    return result


def mirrored_reward(env: stream.ContinualRobotEnvWrapper, ep: stream.StreamEpisodeV4,
                    actual: Rollout) -> dict:
    """Replay the same actions under the opposite hidden goal, independent of the learner."""
    obs, mem = reset(env, ep, mirror=True)
    max_delta = float(np.max(np.abs(obs - actual.obs[0])))
    success = wall = False
    for t, action in enumerate(actual.actions):
        obs, info = env.step_physics(action, mem_4d=mem)
        wall |= bool(info["contact_violation"])
        success |= bool(info["reached"] and not wall)
        max_delta = max(max_delta, float(np.max(np.abs(obs - actual.obs[t+1]))))
    if max_delta > 1e-6:
        raise RuntimeError("The goal intervention changed observed motion")
    return dict(max_delta=max_delta, success=success, reward_changed=actual.success != success)


@torch.no_grad()
def paired_control(env: stream.ContinualRobotEnvWrapper, ep: stream.StreamEpisodeV4,
                   learner: PushValueAgent, decision: Decision, actual: Rollout) -> dict:
    """Repeat both closed loops before update, holding context and all previous evidence fixed."""
    on_score = learner.replay_score(decision, enabled=True)
    off_score = learner.replay_score(decision, enabled=False)
    if on_score != decision.score or off_score != decision.parent_score:
        raise RuntimeError("Scoring intervention changed the selected option")
    on = execute(env, ep, learner.servo(decision))
    if (not np.array_equal(on.actions, actual.actions) or not np.array_equal(on.obs, actual.obs)
            or on.success != actual.success or on.wall != actual.wall):
        raise RuntimeError("Replayed on-policy action, observation or outcome mismatch")
    off = execute(env, ep, learner.servo(decision, disable_readout=True))
    common = min(len(on.actions), len(off.actions))
    delta = np.abs(on.actions[:common] - off.actions[:common])
    # To score the latent *successful* endpoint without disclosing it to the policy,
    # also try the opposite option if both policy branches chose the same one.
    flip = off
    if decision.side == decision.parent_side:
        flip = execute(env, ep, learner.servo(replace(decision, score=-on_score)))
    endpoint = None
    if on.success != flip.success:
        terminal = on.obs[-1] if on.success else flip.obs[-1]
        z = learner.model.encode(torch.from_numpy(terminal[None]), update_bn=False)[1].numpy()[0]

        def error(score: float) -> float:
            prob = decision.probability(score, 1)
            prediction = (1 - prob) * learner.endpoint_codes[0] + prob * learner.endpoint_codes[1]
            return float(np.mean(np.square(prediction - z)))
        endpoint = dict(on=error(on_score), off=error(off_score))
    return dict(exact=True, first_delta=float(delta[0].max()), max_delta=float(delta.max()),
                changed=bool(delta.max() > 1e-6), common_steps=common, off_steps=len(off.actions),
                off_success=off.success, off_wall=off.wall, success_delta=int(on.success) - int(off.success),
                opposite_success=flip.success, endpoint=endpoint)


@torch.no_grad()
def transition_errors(model: MQRJEPAGrowWorldModel, episodes: list[tuple]) -> list[dict]:
    """Pair on/off recursive JEPA MSE on the same factual trajectories and valid origins."""
    if not episodes:
        return []
    if model.n_rings != 2:
        raise ValueError("Supply a committed auxiliary ring")
    obs, actions, valid = [], [], []
    steps = max(len(ep.hist_actions) + len(run.actions) for ep, run in episodes)
    for ep, run in episodes:
        start = len(ep.hist_actions)
        stop = start + len(run.actions)
        x = np.concatenate([ep.obs_seq[:-1], run.obs])
        a = np.concatenate([ep.hist_actions, run.actions])
        obs.append(np.pad(x, ((0, steps - stop), (0, 0))))
        actions.append(np.pad(a, ((0, steps - stop), (0, 0))))
        valid.append((np.arange(steps) >= start) & (np.arange(steps) < stop))
    x, a, mask = (torch.as_tensor(np.stack(v)) for v in (obs, actions, valid))
    results = [{} for _ in episodes]
    for branch in ("off", "on"):
        out = model.forward_sequence(x, a, active_ring_mask=[True, branch == "on"])
        errors = open_loop_errors(model, out["z_seq"], out["m_seq"], out["h_dyn_seq"], a, mask, 0)
        for h, (values, counts) in errors.items():
            for i, (value, count) in enumerate(zip(values.tolist(), counts.tolist())):
                if count:
                    record = results[i].setdefault(str(h), {"starts": count})
                    if count != record["starts"] or not np.isfinite(value):
                        raise RuntimeError("Invalid paired forecast")
                    record[branch] = value
    return results


def revisit(rows: list[dict]) -> dict:
    """Require execution before and after a full intervening episode with an unchanged ring."""
    before = [r for r in rows if r["phase"] == "D" and r.get("ring_id")]
    gap = [r for r in rows if r["phase"] in ("N", "A_revisit", "A3")]
    after = [r for r in rows if r["phase"] == "D_revisit" and r.get("ring_id")]
    prior = {(r["ring_id"], r["version"]) for r in before}
    same = [r for r in after if (r["ring_id"], r["version"]) in prior]
    silent = bool(gap) and all(not r.get("ring_id") and not r.get("checked") and not r.get("reads") for r in gap)
    clean = same if silent else []
    return dict(previous=len(before), gap=len(gap), interruptions=sum(bool(r.get("ring_id")) for r in gap),
                created_in_d=any(r.get("rings_after", 1) > r.get("rings_before", 1)
                                 for r in rows if r["phase"] == "D"),
                checks=sum(bool(r.get("checked")) for r in gap),
                gap_reads=sum(r.get("reads", 0) for r in gap),
                active=len(after), same_weights=len(same), clean=len(clean),
                first_clean=clean[0]["index"] if clean else None,
                changed=sum(r["replay"]["changed"] for r in clean),
                net=sum(r["replay"]["success_delta"] for r in clean),
                successful=sum(r["success"] for r in clean))


def _resources(agent: PushValueAgent) -> dict:
    """Persistent tensor/array payload. Python objects, logs and simulator memory are excluded."""
    detector = agent.detector
    candidate = agent.pending.ring if agent.pending is not None else None
    distinct = {id(m): m for m in (detector, candidate) if m is not None and m not in agent.model.rings}
    modules = [stream.measure_module_bytes(m) for m in distinct.values()]
    scalars = sum(n for n, _ in modules)
    other_bytes = sum(b for _, b in modules)
    arrays = stream.measure_runtime_bytes([agent.direction, agent.geometry, agent.contexts, agent.body_reference,
                                           agent.events, getattr(agent, "coverage", None),
                                           getattr(agent, "readout", None)])
    return dict(model_params=agent.model.parameter_count(), model_bytes=agent.model.resident_bytes(),
                extra_detector_params=scalars, extra_detector_bytes=other_bytes, array_bytes=arrays,
                keys_bytes=sum(len(digest) for digest in agent._seen),
                persistent_bytes=agent.model.resident_bytes() + other_bytes + arrays + 32 * len(agent._seen))


@torch.no_grad()
def run_arm(name: str, seed: int, base: MQRJEPAGrowWorldModel, demos: Sequence[SourcePush],
            data: stream.ContinualStreamV4) -> dict:
    """Run one fresh learner. Record all decisions before applying any outcome updates."""
    cfg = ARMS[name]
    env = stream.ContinualRobotEnvWrapper(max_steps=data.cfg.max_steps, substeps=data.cfg.substeps,
                                           goal_radius=data.cfg.goal_radius)
    rows = []
    if cfg is None:
        for ep in data.episodes:
            policy = stream.make_standalone_base_policy(
                base, ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions,
                seed=seed + ep.episode_idx)
            rows.append(execute(env, ep, None, frozen=policy).record(ep))
        return dict(rows=rows, trials=[], model=base.capacity_summary())
    detailed = name == "full"
    started = time.perf_counter()
    learner = PushValueAgent(base, demos, replace(cfg, seed=seed))
    setup_ms = (time.perf_counter() - started) * 1e3
    initial = _resources(learner)
    peak = initial["persistent_bytes"]
    audited = []
    for ep in data.episodes:
        reads = learner.committed_reads
        start = time.perf_counter()
        history = learner.encode(ep.obs_seq, ep.hist_actions, ep.goal_obs)
        decision = learner.decide(history)
        controller = learner.servo(decision)
        infer_ms = (time.perf_counter() - start) * 1e3
        before = learner.model.n_rings
        run = execute(env, ep, controller, score_motion=detailed)
        row = run.record(ep)
        p = decision.probability(decision.score, decision.side)
        p_parent = decision.probability(decision.parent_score, decision.side)
        row.update(side=decision.side, correct_side=decision.side == ep.regime,
                   delivered=controller.delivered, parent_side=decision.parent_side, context=decision.context,
                   source_direction=history.direction, flow_ok=history.flow.reliable,
                   used=decision.used, checked=decision.checked, ring_id=decision.ring_id, version=decision.ring_version,
                   p=p, p_parent=p_parent, shadow=decision.shadow, rings_before=before, infer_ms=infer_ms)
        if detailed:
            row.update(flow=asdict(history.flow), history_key=history.key.hex(),
                       feature=decision.rule_feature, evidence=history.source_score)
            if decision.context >= 0:
                context = learner.contexts[decision.context]
                row["polarity"] = context.parent.log_odds
                if context.posterior is not None:
                    row["posterior"] = context.posterior.weights.copy()
            if ep.decision_rule in ("nominal", "rule_b_existing_mem") and ep.physics_shift == "nominal":
                row["mirror"] = mirrored_reward(env, ep, run)
            if ep.phase_name in ("C", "E"):
                row["servo_pair"] = compare_servos(env, ep, learner, decision, run)
        if decision.ring_id:
            if not learner.model.active_ring_mask()[decision.ring_id]:
                raise RuntimeError("Inactive ring received control credit")
            row["replay"] = paired_control(env, ep, learner, decision, run)
            if detailed:
                audited.append((ep, run, row))
        # Only the factual, collision-free binary outcome enters the agent.
        start = time.perf_counter()
        learner.finish(decision, controller, success=run.success)
        row["update_ms"] = (time.perf_counter() - start) * 1e3
        row["reads"] = learner.committed_reads - reads
        row["rings_after"] = learner.model.n_rings
        rows.append(row)
        peak = max(peak, _resources(learner)["persistent_bytes"])
    # Shared readout has zero new projection, so test whether physical latent predictions changed.
    for start in range(0, len(audited), 32):
        group = audited[start:start + 32]
        if any(row["version"] != learner._version(learner.model.rings[row["ring_id"]])
               for _, _, row in group):
            raise RuntimeError("Weights changed before retrospective forecast scoring")
        scores = transition_errors(learner.model, [(e, r) for e, r, _ in group])
        for (_, _, row), errors in zip(group, scores):
            row["jepa"] = errors
    final = learner.model.state_dict()
    if any(not torch.equal(t, final[k]) for k, t in base.state_dict().items()):
        raise RuntimeError("Source backbone or buffer changed")
    if detailed and len({r["history_key"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate decision history")
    return dict(rows=rows, trials=learner.trials, model=learner.model.capacity_summary(),
                setup_ms=setup_ms, initial=initial, final=_resources(learner), peak_bytes=peak,
                contexts=len(learner.contexts), revisit=revisit(rows), backbone_unchanged=True)


def run_seed(seed: int, n: int, directory: Path, device: str, arms: Sequence[str], protocol: str) -> dict:
    check_seeds([seed])
    torch.set_num_threads(1)
    started = time.perf_counter()
    training = source_stream(seed)
    demos = source_view(training)
    base, meta = load_source(seed, directory, device, demos)
    data = make_stream(seed, n, training, protocol)
    audit = preflight(seed)
    results = {}
    for name in arms:
        arm = run_arm(name, seed, base, demos, data)
        results[name] = arm
        successes = [sum(r["success"] for r in arm["rows"] if r["phase"] == phase.name) for phase in data.phases]
        print(f"[{seed} {protocol}/{n}] {name} {successes} {time.perf_counter()-started:.1f}s", flush=True)
    return dict(seed=seed, source=meta, eval_seed=data.seed, integrity=data.integrity, preflight=audit,
                phases=[asdict(phase) for phase in data.phases], arms=results)


def serialize(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save_result(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, default=serialize, separators=(",", ":"), allow_nan=False).encode()
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0) if path.suffix == ".gz" else raw)
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=DEV)
    p.add_argument("--episodes-per-phase", type=int, default=8)
    p.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    p.add_argument("--protocol", choices=("standard", "matched"), default="standard")
    p.add_argument("--cache-dir", type=Path, required=True, help="Local cache for nominal source checkpoints")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--eval-cache-only", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    p.add_argument("--out", type=Path, help="Output JSON or JSON.gz")
    args = p.parse_args()
    check_seeds(args.seeds)
    if args.episodes_per_phase < 1 or args.workers < 1 or len(set(args.arms)) != len(args.arms):
        p.error("Use positive lengths, worker counts and distinct method names")
    if not args.prepare_only and args.out is None:
        p.error("--out is required for evaluation")
    hashes = _file_hashes()
    if not args.eval_cache_only:
        uuid = _pin_gpu_zero() if args.device == "cuda:0" else None
        for seed in args.seeds:
            prepare(seed, args.cache_dir, args.device, uuid)
    if args.prepare_only:
        return
    params = [(s, args.episodes_per_phase, args.cache_dir, args.device, args.arms, args.protocol)
              for s in args.seeds]
    if args.workers == 1:
        records = [run_seed(*param) for param in params]
    else:
        with ProcessPoolExecutor(min(args.workers, len(params)), mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(run_seed, *param) for param in params]
            records = [job.result() for job in futures]
    if hashes != _file_hashes():
        raise RuntimeError("Code changed during evaluation")
    save_result(args.out, dict(protocol=args.protocol, seeds=args.seeds, episodes_per_phase=args.episodes_per_phase,
                                torch=str(torch.__version__), mujoco=mujoco.__version__, source=asdict(SOURCE),
                                arms={k: asdict(ARMS[k]) if ARMS[k] else None for k in args.arms},
                                workers=args.workers, files=hashes, records=records))


if __name__ == "__main__":
    main()
