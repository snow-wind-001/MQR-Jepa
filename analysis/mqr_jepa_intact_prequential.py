"""Offline prequential evaluation on completed, independent E1 development batches.

The test is conditional on still needing a second solve. Within an entire
batch all predictions use exactly the same earlier information, including
for slots that complete early. Only after scoring do we write the eligible
residuals. This output is not a control success rate or an official E1 score.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, read
from analysis.mqr_jepa_intact_conditioning import initial_blocks
from analysis.mqr_jepa_intact_features import inspect_identity, unpack
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, bind_gpu, sha256_file, write_json
from mqr.jepa.intact_online import CompletedBatchMemory


def score_stream(records: list[dict], device: str) -> dict:
    """Evaluate one task, one checkpoint, and one stationary actuator condition."""
    check(len(records) >= 2, "Need at least two completed batches")
    ordered = sorted(records, key=lambda r: r["rollout_started_ns"])
    baseline = ordered[0]
    bank = CompletedBatchMemory()
    errors = defaultdict(list)
    results, used = [], set()
    batch_means = defaultdict(list)
    for r in ordered:
        for key in ("task", "actuator", "train_seed", "checkpoint", "versions", "torch",
                    "render_environment", "manifest_sha256", "adapter_sha256", "motor_sha256",
                    "runtime_source_sha256", "script_sha256", "physical_gpu_uuid", "n_eval"):
            check(baseline[key] == r[key], "Cross-stream contamination: " + key)
        check(r["mode"] == "identity" and r["split"] == "dev", "Development identity only")
        check(r["eval_seed"] not in used, "Replayed the same batch")
        used.add(r["eval_seed"])
        trace = r["trace"]
        check(trace["action_statistics_sha256"] == baseline["trace"]["action_statistics_sha256"],
              "Different action scale across batches")
        first = unpack(trace["identity_latents"][0], r["n_eval"])
        inputs = torch.as_tensor(first, device=device)
        commands = torch.as_tensor(initial_blocks(r), device=device, dtype=inputs.dtype)
        eps = [pair[0] for pair in r["starts"]]
        predictions, keep = bank.predict(eps, r["rollout_started_ns"], inputs[:, 0], inputs[:, 1],
                                         inputs[:, 2:], commands)
        prior = bank.count
        live = trace["solver_calls"][1]["slots"] if len(trace["solver_calls"]) == 2 else []
        actual = (unpack(trace["identity_latents"][1], len(live))[:, 0]
                  if live else np.empty((0, inputs.shape[-1]), dtype=np.float64))
        indices = [j for j, i in enumerate(live) if i in keep]
        score_slots = [live[i] for i in indices]
        row = {"eval_seed": r["eval_seed"], "n_started": len(eps),
               "n_seen_episode_excluded": len(eps)-len(keep), "n_replanned": len(live),
               "n_replanned_excluded": len(live)-len(indices),
               "n_warm_scored": len(indices) if prior else 0,
               "n_written_before": prior, "eligible_slots": score_slots,
               "cold_start": prior == 0, "per_slot_mse": {}}
        for k, values in predictions.items():
            residual = actual[indices] - values[score_slots].cpu().numpy()
            score = np.square(residual).mean(1).tolist()
            row["per_slot_mse"][k] = score
            if prior and score:
                errors[k].extend(score)
                batch_means[k].append(float(np.mean(score)))
        check(np.allclose(row["per_slot_mse"]["frozen"],
                          np.asarray(trace["plans"][1]["endpoint_mse"])[indices] if live else [],
                          rtol=2e-5, atol=1e-7), "Wrong factual endpoints")
        row["n_written"] = bank.finish(r["rollout_finished_ns"], live,
                                       torch.as_tensor(actual, device=device, dtype=inputs.dtype))
        check(row["n_written"] == len(score_slots), "Incorrect number of support transitions")
        results.append(row)
    count = len(errors["frozen"])
    avg = {k: float(np.mean(v)) for k, v in errors.items()} if count else {}
    return {"batches": results, "warm_scored": count, "total_written": bank.count,
            "n_started": sum(b["n_started"] for b in results),
            "unique_episodes": sum(b["n_started"] - b["n_seen_episode_excluded"] for b in results),
            "warm_batches": len(batch_means.get("frozen", ())),
            "warm_mse": avg,
            "warm_batch_macro_mse": {k: float(np.mean(v)) for k, v in batch_means.items()},
            "readout_tensor_bytes": bank.readout_bytes()}


def collect(folders: list[Path], uuid: str, home: Path = DEFAULT_HOME) -> dict:
    streams = defaultdict(list)
    files = {}
    for folder in folders:
        design = audit(folder, home)
        check(design == read(folder / "summary.json") and design["split"] == "dev",
              "Expected complete, paired development results")
        paths = sorted(folder.glob("dev-*-identity.json"))
        check(len(paths) == design["n_cells"], "Missing identity cells")
        for path in paths:
            r = read(path)
            inspect_identity(read(path.with_name(path.name.removesuffix("-identity.json") + "-direct.json")), r)
            check(r["physical_gpu_uuid"] == uuid and r["torch"] == str(torch.__version__),
                  "Run in the original environment on the same GPU")
            tag = f"{r['task']}-s{r['train_seed']}-{r['actuator']}"
            key = f"{tag}-e{r['eval_seed']}"
            check(key not in files, "Duplicate input batch")
            streams[tag].append(r)
            files[key] = sha256_file(path)
    sources = [Path(__file__), ROOT / "mqr/jepa/intact_online.py", ROOT / "mqr/jepa/intact_ring.py",
               ROOT / "experiments/mqr_jepa_intact_eval.py"]
    sources.extend(ROOT / f"analysis/mqr_jepa_intact_{k}.py" for k in ("audit", "features", "conditioning"))
    return {"scope": "prequential_prediction_only_dev", "files": files,
            "source": {p.name: sha256_file(p) for p in sources},
            "streams": {tag: score_stream(rows, "cuda") for tag, rows in streams.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--home", type=Path, default=DEFAULT_HOME)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = collect(args.folders, bind_gpu(), args.home)
    if args.verify or args.out.exists():
        check(read(args.out) == data, "Prequential audit changed")
    else:
        write_json(args.out, data)
    for tag, r in data["streams"].items():
        print(tag, "warm slots:", r["warm_scored"], r["warm_mse"])


if __name__ == "__main__":
    main()
