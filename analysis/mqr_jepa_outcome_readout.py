"""Post-hoc source-only probe for readout drift on the v4 length shift.

For every seed, reuse the 96 source outcomes. Fit one pooled readout without
using the scored L=64 delay. Train neither the feature extractor nor the servo.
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

from analysis import mqr_jepa_outcome_memory as memory
from analysis.mqr_jepa_outcome_validation import DEFAULT, holm, paired
from experiments import mqr_jepa_outcome_control as study
from mqr.jepa.grow_world_model import MQRJEPAGrowWorldModel
from mqr.jepa.push_dynamics import SourcePush
from mqr.jepa.push_history import DirectionReadout, prefix_trace
from mqr.jepa.push_value import PushValueAgent, ValueConfig


POOL = (16, 32, 128)
ARMS = ("memory_poly", "pooled_probe", "pooled_memory_poly", "target_length_probe")


@torch.no_grad()
def fit_source(model: MQRJEPAGrowWorldModel, demos: list[SourcePush], lengths: tuple[int, ...],
               feature: str) -> DirectionReadout:
    """Fit one direction map from stacked feature rows, without passing lengths to the map."""
    if not lengths or feature not in ("probe", "memory_poly"):
        raise ValueError("Expected lengths and a supported feature path")
    x = np.stack([d.prefix for d in demos])
    x[:, :, :23] = x[:, :, :23].mean(axis=(0, 1))
    a = np.stack([d.staging_actions for d in demos])
    goals = torch.from_numpy(np.stack([d.goal_obs for d in demos]))
    traces = []
    for delay in lengths:
        obs, actions = memory.pad_query(x, a, delay)
        traces.append(prefix_trace(model, torch.from_numpy(obs), torch.from_numpy(actions), goals))
    # Only the final step or final memory/probe vector is consumed by DirectionReadout.
    sample = replace(traces[0], **{
        key: torch.cat([getattr(t, key)[:, -1:] if value.ndim == 3 else getattr(t, key) for t in traces])
        for key, value in vars(traces[0]).items()})
    return DirectionReadout.fit(sample, demos * len(lengths), feature)


def evaluate(cache: Path, reference: dict) -> dict:
    torch.set_num_threads(1)
    seed = reference["seed"]
    training = study.source_stream(seed)
    demos = study.source_view(training)
    base, meta = study.load_source(seed, cache, "cuda:0", demos)
    if reference["source"] != meta["state_file_sha256"]:
        raise RuntimeError("Reference has a different checkpoint")
    maps = {"memory_poly": fit_source(base, demos, (16,), "memory_poly"),
            "pooled_probe": fit_source(base, demos, POOL, "probe"),
            "pooled_memory_poly": fit_source(base, demos, POOL, "memory_poly")}
    result = {}
    for delay in memory.DELAYS:
        data = memory.episodes(seed, delay, training)
        ref = reference["delays"][str(delay)]["arms"]["joint"]
        maps["target_length_probe"] = fit_source(base, demos, (delay,), "probe")
        arms = {}
        for mode in ARMS:
            policy = PushValueAgent(base, demos, ValueConfig(seed=seed))
            policy.direction = maps[mode]
            rows = memory.rollout(policy, data)
            for row, old in zip(rows, ref, strict=True):
                if any(row[k] != old[k] for k in ("index", "key", "phase")):
                    raise RuntimeError("Mismatched history")
                if (delay == 16 and mode == "target_length_probe"
                        and row["actions_sha256"] != old["actions_sha256"]):
                    raise RuntimeError("Baseline did not replicate")
            arms[mode] = rows
        result[str(delay)] = arms
    print("[readout]", seed, flush=True)
    return dict(seed=seed, source=reference["source"], delays=result)


def summarize(records: list[dict], reference: list[dict]) -> dict:
    if [r["seed"] for r in records] != list(study.REPLICATION):
        raise ValueError("Expected all development seeds")
    results, tests = {}, {}
    for length in map(str, memory.DELAYS):
        results[length] = {}
        values = []
        for rec, prev in zip(records, reference, strict=True):
            rows = rec["delays"][length]
            anchors = prev["delays"][length]["arms"]
            if rec["source"] != prev["source"] or list(rows) != list(ARMS):
                raise ValueError("Missing source or ablation")
            for arm, run in rows.items():
                for row, old in zip(run, anchors["joint"], strict=True):
                    if any(row[k] != old[k] for k in ("index", "key", "phase")):
                        raise ValueError("Changed history")
                    if length == "16" and arm == "target_length_probe" and row != old:
                        raise ValueError("Changed 16-step reference")
            values.append({**rows, "joint": anchors["joint"], "address": anchors["address"]})
        for name, phases in memory.GROUPS.items():
            scores = {arm: [float(np.mean([r["success"] for r in v[arm] if r["phase"] in phases]))
                            for v in values] for arm in values[0]}
            results[length][name] = {
                arm: sum(int(r["success"]) for v in values for r in v[arm] if r["phase"] in phases)
                for arm in scores}
            for arm, baseline in (("pooled_probe", "joint"), ("pooled_memory_poly", "memory_poly"),
                                  ("pooled_probe", "address"), ("pooled_probe", "pooled_memory_poly"),
                                  ("target_length_probe", "joint")):
                tests[f"{length}_{name}_{arm}_vs_{baseline}"] = paired(scores[arm], scores[baseline])
        results[length]["all_phases"] = {
            arm: {p.name: sum(int(r["success"]) for v in values for r in v[arm] if r["phase"] == p.name)
                  for p in memory.stream.build_default_stream_phases()} for arm in values[0]}
    for test, adj in zip(tests.values(), holm([t["p_two"] for t in tests.values()])):
        test["p_holm"] = adj
    return dict(counts=results, tests=tests)


def signatures() -> dict:
    return dict(code=sha256(Path(__file__).read_bytes()).hexdigest(), memory=memory.signatures())


def verify(directory: Path) -> None:
    raw = json.loads(gzip.decompress((directory / "readout_ablation.json.gz").read_bytes()))
    reference = json.loads(gzip.decompress((directory / "source_ablation.json.gz").read_bytes()))
    if (raw["files"] != signatures() or raw["pool"] != list(POOL)
            or summarize(raw["records"], reference["records"]) != json.loads(
                (directory / "readout_summary.json").read_text())):
        raise ValueError("Readout diagnostic mismatch")
    print("verified readout_summary")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=DEFAULT)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    memory.verify(args.directory)
    source = json.loads(gzip.decompress((args.directory / "source_ablation.json.gz").read_bytes()))
    files = signatures()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(evaluate, args.cache_dir, rec) for rec in source["records"]]
        records = [job.result() for job in futures]
    if signatures() != files:
        raise RuntimeError("Code changed while evaluating the readout")
    result = summarize(records, source["records"])
    study.save_result(args.directory / "readout_ablation.json.gz", dict(files=files, pool=POOL, records=records))
    (args.directory / "readout_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    verify(args.directory)


if __name__ == "__main__":
    main()
