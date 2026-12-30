"""Separate capacity allocation from event availability in PushCube v4.

Allocate exactly the same event ring BEFORE the target stream and fit its gates
only from nominal source observations. Retain the original evidence, rule
proposal, future verification and revocation logic. No target capacity changes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import gzip
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import mqr_jepa_outcome_memory as memory
from analysis.mqr_jepa_outcome_validation import DEFAULT, holm, paired
from experiments import mqr_jepa_outcome_control as study
from mqr.jepa.grow_world_model import MQRJEPAGrowWorldModel
from mqr.jepa.push_dynamics import SourcePush
from mqr.jepa.push_history import event_readout, prefix_trace, summed_readout
from mqr.jepa.push_value import History, PushValueAgent, ValueConfig


ARMS = ("preallocated", "shared", "shared_sum", "shared_random")


class FixedEventAgent(PushValueAgent):
    """Start with the same final neural capacity. Only rule associations may change."""

    @torch.no_grad()
    def __init__(self, backbone: MQRJEPAGrowWorldModel, demos: list[SourcePush], seed: int, mode: str) -> None:
        if mode not in ARMS:
            raise ValueError("Unexpected capacity control")
        if mode == "shared_random":
            backbone = memory.training.initialize(backbone.cfg, "joint", seed).eval().requires_grad_(False)
        super().__init__(backbone, demos, ValueConfig(seed=seed))
        self.mode = mode
        self._history_model = backbone
        candidate = self.events.fit_ring(self.model, seed)
        idx = self.model.grow_ring(ring_dim=candidate.state_dim, init_b_scale=0., seed=seed)
        self.model.rings[idx].load_state_dict(candidate.state_dict())
        self.model.eval().requires_grad_(False)
        self.model.sleep_ring(idx)
        self.ring_id = idx
        self.events = None
        if mode != "preallocated":
            obs = np.stack([d.prefix for d in demos])
            obs[:, :, :23] = self.body_reference
            act = np.stack([d.staging_actions for d in demos])
            goals = np.stack([d.goal_obs for d in demos])
            trace = prefix_trace(backbone, torch.from_numpy(obs), torch.from_numpy(act), torch.from_numpy(goals))
            x = self._basis(self._read(trace), np.sign(obs[:, -1, -1]))
            y = np.sign([d.observations[-1, 5] - d.goal_obs[1] for d in demos])
            self.coef = np.linalg.solve(x.T @ x + .1 * np.eye(x.shape[1]), x.T @ y)

    def _read(self, trace) -> np.ndarray:
        op = summed_readout if self.mode == "shared_sum" else event_readout
        return op(self.model.rings[self.ring_id], trace)

    @staticmethod
    def _basis(bits: np.ndarray, query: np.ndarray) -> np.ndarray:
        return np.column_stack([bits, bits * query[:, None], np.ones(len(bits))])

    def _events(self, history: History, ring) -> np.ndarray:
        if ring is not self.model.rings[self.ring_id]:
            raise RuntimeError("Expected the single source-fitted detector")
        self.committed_reads += 1
        return self._read(history.trace)[0]

    def encode(self, obs: np.ndarray, actions: np.ndarray, neutral: np.ndarray) -> History:
        h = super().encode(obs, actions, neutral)
        if self.mode == "preallocated":
            return h
        x = self._basis(self._read(h.trace), np.array([h.query]))
        return replace(h, source_score=float(x[0] @ self.coef))


def evaluate(cache: Path, ref: dict) -> dict:
    torch.set_num_threads(1)
    seed = ref["seed"]
    training = study.source_stream(seed)
    demos = study.source_view(training)
    base, meta = study.load_source(seed, cache, "cuda:0", demos)
    if ref["source"] != meta["state_file_sha256"]:
        raise ValueError("Unexpected source model")
    results = {}
    for delay in memory.DELAYS:
        data = memory.episodes(seed, delay, training)
        results[str(delay)] = {}
        for arm in ARMS:
            policy = FixedEventAgent(base, demos, seed, arm)
            before = policy._version(policy.model)
            count = policy.model.parameter_count()
            rows = memory.rollout(policy, data)
            after = policy._version(policy.model)
            if (policy.model.n_rings != 2 or before != after or policy.model.parameter_count() != count
                    or any("new_ring" in trial for trial in policy.trials)):
                raise RuntimeError("Static capacity or frozen weights changed")
            results[str(delay)][arm] = dict(rows=rows, count=count, before=before, after=after,
                                            accepted=sum(t["status"] == "accepted" for t in policy.trials))
    print("[fixed capacity]", seed, flush=True)
    return dict(seed=seed, source=ref["source"], delays=results)


def summarize(records: list[dict], reference: list[dict]) -> dict:
    if [r["seed"] for r in records] != list(study.REPLICATION):
        raise ValueError("Missing seeds")
    comparisons, counts = {}, {}
    for delay in map(str, memory.DELAYS):
        all_arms = []
        for r, ref in zip(records, reference, strict=True):
            controls = r["delays"][delay]
            old = ref["delays"][delay]["arms"]
            if r["source"] != ref["source"] or list(controls) != list(ARMS):
                raise ValueError("Missing source or fixed control")
            for mode, c in controls.items():
                if (c["count"] != 37568 or c["before"] != c["after"] or
                        (mode != "shared_random" and c["before"] != controls["preallocated"]["before"])):
                    raise ValueError("Mismatch in frozen model or parameter count")
                for v, original in zip(c["rows"], old["joint"], strict=True):
                    if any(v[key] != original[key] for key in ("index", "key", "phase")):
                        raise ValueError("Mismatched episode")
            all_arms.append({**{k: c["rows"] for k, c in controls.items()},
                             **{k: old[k] for k in ("joint", "address", "no_growth")}})
        summary = {}
        for arm in all_arms[0]:
            summary[arm] = dict(
                success={p.name: sum(int(r["success"]) for a in all_arms for r in a[arm] if r["phase"] == p.name)
                         for p in memory.stream.build_default_stream_phases()},
                same={k: sum(x["actions_sha256"] == y["actions_sha256"] for a in all_arms
                             for x, y in zip(a[arm], a[k], strict=True)) for k in ("joint", "shared", "address")})
        counts[delay] = summary
        for key, phases in memory.GROUPS.items():
            rates = {arm: [float(np.mean([v["success"] for v in a[arm] if v["phase"] in phases]))
                           for a in all_arms] for arm in summary}
            for left, right in (("joint", "preallocated"), ("shared", "preallocated"),
                                ("shared", "shared_sum"), ("shared", "shared_random"),
                                ("shared", "address")):
                comparisons[f"{delay}_{key}_{left}_vs_{right}"] = paired(rates[left], rates[right])
    for test, adj in zip(comparisons.values(), holm([v["p_two"] for v in comparisons.values()])):
        test["p_holm"] = adj
    return dict(counts=counts, comparisons=comparisons)


def files() -> dict:
    return dict(source=memory.signatures(), script=sha256(Path(__file__).read_bytes()).hexdigest())


def verify(directory: Path) -> None:
    raw = json.loads(gzip.decompress((directory / "capacity_ablation.json.gz").read_bytes()))
    source = json.loads(gzip.decompress((directory / "source_ablation.json.gz").read_bytes()))
    if (raw["files"] != files() or summarize(raw["records"], source["records"]) !=
            json.loads((directory / "capacity_summary.json").read_text())):
        raise ValueError("Invalid fixed capacity study")
    print("verified capacity_summary")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=DEFAULT)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    memory.verify(args.directory)
    source = json.loads(gzip.decompress((args.directory / "source_ablation.json.gz").read_bytes()))
    hashes = files()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(evaluate, args.cache_dir, rec) for rec in source["records"]]
        records = [job.result() for job in jobs]
    if hashes != files():
        raise RuntimeError("Changed during execution")
    result = summarize(records, source["records"])
    study.save_result(args.directory / "capacity_ablation.json.gz", dict(records=records, files=hashes))
    (args.directory / "capacity_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    verify(args.directory)


if __name__ == "__main__":
    main()
