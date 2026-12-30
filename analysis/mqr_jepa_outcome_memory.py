"""Explore what the *source* ring contributes to v4 PushCube control.

Use the same source exemplars and paired closed loops. Evaluate a length shift,
backbone retraining and readout refitting separately. All tests are exploratory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.mqr_jepa_outcome_validation import DEFAULT, holm, load_run, paired
from experiments import mqr_jepa_outcome_control as study, mqr_jepa_outcome_source as training
from mqr.jepa import continual_stream_v4 as stream
from mqr.jepa.grow_world_model import MQRJEPAGrowWorldModel
from mqr.jepa.push_dynamics import SourcePush
from mqr.jepa.push_history import DirectionReadout, _address_targets, prefix_trace
from mqr.jepa.push_value import History, PushValueAgent, ValueConfig


ARMS = ("joint", "free", "identity", "rotation_off", "write_off", "memory_off",
        "surprise_off", "random_source", "address", "sum", "no_growth")
GROUPS = {"source": ("A", "B", "C", "A_revisit"), "event": ("D", "D_revisit", "E")}
DELAYS = (16, 64)
PADDED = (16, 32, 64, 128)


class AddressControl(PushValueAgent):
    """Replace both neural feature paths by signed counts at learned addresses.

    Retain the original interface and trajectory logging. Its latent trace is
    computed for compatibility, but neither option selection nor rule learning
    consumes a neural feature. The source target is the demonstrated endpoint.
    """

    def __init__(self, backbone: MQRJEPAGrowWorldModel, demos: list[SourcePush], seed: int) -> None:
        super().__init__(backbone, demos, ValueConfig(growth="readout", seed=seed))
        obs = np.stack([d.prefix for d in demos])
        _, self.centers = _address_targets(obs)
        self.radius = .08 * np.linalg.norm(np.ptp(obs[:, :-1, -3:-1].reshape(-1, 2), axis=0))
        x = np.stack([self._features(d.prefix) for d in demos])
        y = np.sign([d.observations[-1, 5] - d.goal_obs[1] for d in demos])
        self.coefficients = np.linalg.solve(x.T @ x + .1 * np.eye(x.shape[1]), x.T @ y)
        # The same source prior as the original agent, recomputed without using z or P.
        counts = x[:, :len(self.centers)] * y[:, None]
        self.coverage = np.maximum(abs(counts.mean(0)), abs((counts * np.sign(obs[:, -1, -1:])).mean(0)))

    def _counts(self, prefix: np.ndarray) -> np.ndarray:
        hits = np.linalg.norm(prefix[:-1, None, -3:-1] - self.centers, axis=-1) <= self.radius
        return (hits.T @ np.sign(prefix[:-1, -4])).astype(float).clip(-1., 1.)

    def _features(self, prefix: np.ndarray) -> np.ndarray:
        counts = self._counts(prefix)
        return np.r_[counts, counts * np.sign(prefix[-1, -1]), 1.]

    def encode(self, obs: np.ndarray, actions: np.ndarray, neutral: np.ndarray) -> History:
        h = super().encode(obs, actions, neutral)
        return replace(h, source_score=float(self._features(h.prefix) @ self.coefficients))

    def _events(self, history: History, ring) -> np.ndarray:
        return self._counts(history.prefix)


@torch.no_grad()
def controller(mode: str, seed: int, base: MQRJEPAGrowWorldModel, alternatives: dict,
               demos: list[SourcePush]) -> PushValueAgent:
    """Apply a source intervention *before* fitting the identical source endpoint readout."""
    if mode not in ARMS:
        raise ValueError("Unknown memory control")
    if mode == "address":
        return AddressControl(base, demos, seed)
    if mode == "random_source":
        model = training.initialize(base.cfg, "joint", seed).eval().requires_grad_(False)
    else:
        model = alternatives.get(mode, base).clone_model()
    if mode == "free":
        # The base RNN is already constructed. Only new allocations use this config flag.
        if not model.rings[0].non_orthogonal:
            raise ValueError("Expected a free base transition")
        model.cfg = replace(model.cfg, non_orthogonal=False)
    elif mode == "rotation_off":
        training.lock_rotation(model)
    elif mode == "write_off":
        model.rings[0].wr_gate_head.weight.zero_()
        model.rings[0].wr_gate_head.bias.fill_(-100.)
    elif mode == "memory_off":
        model.ring_projections[0].weight.zero_()
    elif mode == "surprise_off":
        model.cfg = replace(model.cfg, use_surprise_ring=False)
    cfg = study.ARMS[mode] if mode in ("sum", "no_growth") else ValueConfig()
    return PushValueAgent(model, demos, replace(cfg, seed=seed))


def episodes(seed: int, delay: int, demos: list) -> stream.ContinualStreamV4:
    if delay == 16:
        return study.make_stream(seed, 8, demos, "standard")
    phases = [replace(spec, delay=delay) for spec in stream.build_default_stream_phases(episodes_per_phase=8)]
    return stream.build_continual_stream_v4(
        seed=seed * 1009 + 551, cfg=stream.ContinualStreamConfig(episodes_per_phase=8), phases=phases,
        train_episodes_for_overlap_check=demos)


def pad_query(obs: np.ndarray, commands: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Insert quiet observations and zero commands immediately before the query in a batch."""
    n = length - commands.shape[1]
    if n < 0 or commands.shape[1] + 1 != obs.shape[1]:
        raise ValueError("Padding cannot shorten or misalign a history")
    quiet = np.repeat(obs[:, -1:], n, axis=1)
    quiet[:, :, -4:] = [0., -.24, -.24, 0.]
    zero = np.zeros((len(obs), n, 2), dtype=commands.dtype)
    return (np.concatenate((obs[:, :-1], quiet, obs[:, -1:]), axis=1),
            np.concatenate((commands[:, :-1], zero, commands[:, -1:]), axis=1))


@torch.no_grad()
def matched_delay(base: MQRJEPAGrowWorldModel, source: list[SourcePush], target: list) -> dict:
    """Offline feature probe. Hold every cue and goal fixed as the final waiting time varies.

    Negate the visible value channel, including decoys, to create a twin with the
    opposite source-rule answer. There is no online adaptation or servo in this test.
    """
    rows = [ep for ep in target if ep.phase_name in GROUPS["source"]]
    obs = np.stack([d.prefix for d in source])
    x = np.stack([ep.obs_seq for ep in rows])
    mirror = x.copy()
    mirror[:, :-1, -4] *= -1
    all_obs = np.concatenate([obs, x, mirror])
    all_obs[:, :, :23] = obs[:, :, :23].mean(axis=(0, 1))
    actions = np.stack([d.staging_actions for d in source] + [ep.hist_actions for ep in rows] * 2)
    goals = torch.from_numpy(np.stack([d.goal_obs for d in source] + [ep.goal_obs for ep in rows] * 2))
    answers = np.array([ep.regime * (-1 if ep.phase_name == "B" else 1) for ep in rows])
    output = {}
    for length in PADDED:
        xx, aa = pad_query(all_obs, actions, length)
        trace = prefix_trace(base, torch.from_numpy(xx), torch.from_numpy(aa), goals)
        source_trace = replace(trace, **{name: tensor[:len(source)] for name, tensor in vars(trace).items()})
        readout = DirectionReadout.fit(source_trace, source, "probe")
        if length == PADDED[0]:
            fixed = readout
        pair = {}
        for name, model in (("fixed", fixed), ("refit", readout)):
            scores = model.score(trace)[len(source):].reshape(2, len(rows))
            pred = np.where(scores >= 0., 1, -1)
            pair[name] = dict(scores=scores.tolist(), answers=answers.tolist(),
                              correct=((pred[0] == answers) & (pred[1] == -answers)).tolist())
        memory = trace.mem[len(source):].reshape(2, len(rows), -1)
        pair["distance"] = (memory[0] - memory[1]).norm(dim=1).tolist()
        output[str(length)] = pair
    return output


@torch.no_grad()
def rollout(policy: PushValueAgent, data: stream.ContinualStreamV4) -> list[dict]:
    """Only the scorer has access to the hidden rule, phase and correct direction."""
    env = stream.ContinualRobotEnvWrapper(max_steps=data.cfg.max_steps, substeps=data.cfg.substeps,
                                          goal_radius=data.cfg.goal_radius)
    rows = []
    for ep in data.episodes:
        h = policy.encode(ep.obs_seq, ep.hist_actions, ep.goal_obs)
        decision = policy.decide(h)
        servo = policy.servo(decision)
        res = study.execute(env, ep, servo)
        policy.finish(decision, servo, success=res.success)
        rows.append(dict(index=ep.episode_idx, phase=ep.phase_name, key=h.key.hex(), side=decision.side,
                         correct=decision.side == ep.regime, source=h.direction, score=h.source_score,
                         used=decision.used, ring=decision.ring_id, flow=h.flow.reliable,
                         success=res.success, wall=res.wall, steps=len(res.actions),
                         actions_sha256=sha256(res.actions.tobytes()).hexdigest()))
    return rows


def evaluate(seed: int, cache: Path, ref: dict) -> dict:
    torch.set_num_threads(1)
    demos = study.source_stream(seed)
    source = study.source_view(demos)
    base, meta = study.load_source(seed, cache, "cuda:0", source)
    if meta["state_file_sha256"] != ref["source"]["state_file_sha256"]:
        raise ValueError("Changed source checkpoint")
    alternatives, challengers = {}, {}
    for mode in training.TRAINED:
        alternatives[mode], challengers[mode] = training.load(cache, mode, meta)
    results = {}
    for delay in DELAYS:
        data = episodes(seed, delay, demos)
        arms = {name: rollout(controller(name, seed, base, alternatives, source), data) for name in ARMS}
        if delay == 16:
            padding = matched_delay(base, source, data.episodes)
            for mode, original in (("joint", "full"), ("sum", "sum"), ("no_growth", "no_growth")):
                for r, v in zip(arms[mode], ref["arms"][original]["rows"], strict=True):
                    if any(r[k] != v[k] for k in ("side", "success", "actions_sha256")):
                        raise ValueError("Failed to reproduce original control")
        results[str(delay)] = dict(seed=data.seed, integrity=data.integrity, arms=arms)
    print("[source memory]", seed, flush=True)
    return dict(seed=seed, source=meta["state_file_sha256"], challengers=challengers,
                delays=results, padding=padding)


def summarize(records: list[dict]) -> dict:
    """Use one paired comparison per delay, rule family and source control, retaining all seeds."""
    tests, result = {}, {}
    if [r["seed"] for r in records] != list(study.REPLICATION):
        raise ValueError("Incomplete seed set")
    for delay in DELAYS:
        data = [r["delays"][str(delay)] for r in records]
        counts, changes, counts_side = {}, {}, {}
        for rec, d in zip(records, data, strict=True):
            check = d["integrity"]
            if (not check["integrity_passed"] or check["exact_overlap"] or check["unique_paths"] != 64
                    or d["seed"] != rec["seed"] * 1009 + (53 if delay == 16 else 551)
                    or list(d["arms"]) != list(ARMS)):
                raise ValueError("Invalid evaluation stream")
            names = [ph.name for ph in stream.build_default_stream_phases(episodes_per_phase=8)
                     for _ in range(ph.n_episodes)]
            expected = list(enumerate(names))
            for rows in d["arms"].values():
                if ([(r["index"], r["phase"]) for r in rows] != expected
                        or [r["key"] for r in rows] != [r["key"] for r in d["arms"]["joint"]]
                        or any(not np.isfinite(r["score"]) for r in rows)):
                    raise ValueError("Mismatched histories or invalid readout")
        phases = list(dict.fromkeys(r["phase"] for r in data[0]["arms"]["joint"]))
        for mode in ARMS:
            rows = [r for rec in data for r in rec["arms"][mode]]
            counts[mode] = {ph: sum(int(r["success"]) for r in rows if r["phase"] == ph) for ph in phases}
            counts_side[mode] = {ph: sum(int(r["correct"]) for r in rows if r["phase"] == ph) for ph in phases}
            changes[mode] = sum(r["actions_sha256"] != v["actions_sha256"] for rec in data
                                for r, v in zip(rec["arms"][mode], rec["arms"]["joint"], strict=True))
        result[str(delay)] = dict(success=counts, correct=counts_side, changed=changes,
                                  reliable=sum(int(r["flow"]) for rec in data for r in rec["arms"]["joint"]))
        for group, subset in GROUPS.items():
            rates = {k: [float(np.mean([r["success"] for r in rec["arms"][k] if r["phase"] in subset]))
                         for rec in data] for k in ARMS}
            for control in ARMS[1:]:
                tests[f"L{delay}_{group}_{control}"] = paired(rates["joint"], rates[control])
    for row, adj in zip(tests.values(), holm([v["p_two"] for v in tests.values()])):
        row["p_holm"] = adj
    padded = {}
    for length in PADDED:
        rows = [r["padding"][str(length)] for r in records]
        for row in rows:
            for name in ("fixed", "refit"):
                item = row[name]
                signs = np.where(np.asarray(item["scores"]) >= 0, 1, -1)
                target = np.asarray(row["fixed"]["answers"])
                both = (signs[0] == target) & (signs[1] == -target)
                if (target.shape != (32,) or signs.shape != (2, 32) or not np.isfinite(item["scores"]).all()
                        or target.tolist() != item["answers"] or both.tolist() != item["correct"]):
                    raise ValueError("Invalid matched memory diagnostic")
        padded[str(length)] = dict(n=sum(len(r["distance"]) for r in rows),
                                   fixed=sum(sum(r["fixed"]["correct"]) for r in rows),
                                   refit=sum(sum(r["refit"]["correct"]) for r in rows),
                                   median_distance=float(np.median([r["distance"] for r in rows])))
    return dict(delays=result, comparisons=tests, padded=padded)


def signatures() -> dict:
    return dict(study=study._file_hashes(), training=training.file_hash(),
                scoring=sha256(Path(__file__).read_bytes()).hexdigest())


def verify(directory: Path) -> None:
    raw = json.loads(gzip.decompress((directory / "source_ablation.json.gz").read_bytes()))
    if raw["files"] != signatures():
        raise ValueError("Source study changed")
    plan = json.loads((directory / "protocol.json").read_text())
    old = load_run(directory / "replication_short.json.gz", plan, "short")
    for rec, orig in zip(raw["records"], old["records"], strict=True):
        if rec["seed"] != orig["seed"] or rec["source"] != orig["source"]["state_file_sha256"]:
            raise ValueError("Source model drift")
        for mode in training.TRAINED:
            meta = rec["challengers"][mode]
            if (meta["gpu"] != orig["source"]["gpu_uuid"]
                    or meta["config"] != dict(orig["source"]["config"], non_orthogonal=(mode == "free"))):
                raise ValueError("Changed retraining protocol")
        for name, ref in (("joint", "full"), ("sum", "sum"), ("no_growth", "no_growth")):
            for r, v in zip(rec["delays"]["16"]["arms"][name], orig["arms"][ref]["rows"], strict=True):
                if any(r[k] != v[k] for k in ("actions_sha256", "side", "success")):
                    raise ValueError("Changed reference")
    if summarize(raw["records"]) != json.loads((directory / "source_summary.json").read_text()):
        raise ValueError("Invalid source memory summary")
    print("verified source_summary")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=DEFAULT)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        verify(args.directory)
        return
    if not args.cache_dir or args.workers < 1:
        p.error("Evaluation needs --cache-dir and a positive number of workers")
    plan = json.loads((args.directory / "protocol.json").read_text())
    if study._file_hashes() != plan["files"]:
        raise RuntimeError("Primary source drift")
    old = load_run(args.directory / "replication_short.json.gz", plan, "short")
    files = signatures()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(evaluate, rec["seed"], args.cache_dir, rec) for rec in old["records"]]
        records = [job.result() for job in jobs]
    if signatures() != files:
        raise RuntimeError("Diagnostic code changed during evaluation")
    result = summarize(records)
    study.save_result(args.directory / "source_ablation.json.gz", dict(files=files, records=records))
    (args.directory / "source_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    verify(args.directory)


if __name__ == "__main__":
    main()
