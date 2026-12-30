"""Build all original-budget PushT plans from unmodified first-plan evidence.

This experimental runner never consumes the outcome of the revised commands.
The physical evaluation runs separately, after the forecasts are fixed.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_actor_metric as metric
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import arrival_control as control
from mqr.jepa.arrival_memory import Path as Imagined

PROTOCOL = ROOT/"analysis/mqr_jepa_actor_control_protocol.md"
CACHE = enc.HOME/"cache/pusht-actor-control"
OUTPUT = frames.OUT/"actor_plans.json"
ARMS = metric.ARMS


def versions() -> dict:
    return dict(module=e1.sha256_file(Path(control.__file__)), script=e1.sha256_file(Path(__file__)),
                protocol=e1.sha256_file(PROTOCOL), metric=e1.sha256_file(metric.OUTPUT),
                scaling=e1.sha256_file(ROOT/"analysis/mqr_jepa_intact_guarded.py"))


def budget(model) -> tuple[dict, list]:
    """Count actor, predictor and physical history module calls including batch shapes."""
    counts, handles = {}, []
    for m in ("encoder", "predictor", "intent_actor", "action_encoder"):
        counts[m] = []

        def record(_, args, name=m):
            counts[name].append([list(v.shape) for v in args if torch.is_tensor(v)])

        handles.append(getattr(model, m).register_forward_pre_hook(record))
    return counts, handles


@torch.inference_mode()
def decide(model, first: Imagined, slots: torch.Tensor, z: torch.Tensor, target: torch.Tensor,
           previous: torch.Tensor, fits: dict, arms: tuple[str, ...] = ARMS) -> tuple[dict, dict]:
    """Use only first-solve evidence and the actual second-solve inputs."""
    check(torch.equal(slots, slots.unique(sorted=True)) and len(slots) == len(z) and len(slots) > 0,
          "Inconsistent slot identity")
    results, ledger = {}, None
    for arm in arms:
        readout = control.Readout.fitted(arm, fits, z.device)
        retained = readout.retain(first)
        if retained is not None:
            retained = retained.select(slots)
        calls, hooks = budget(model)
        try:
            cmd, path, inputs = control.plan(model, z, target, previous, readout, retained)
        finally:
            for handle in hooks:
                handle.remove()
        check(tuple(map(len, calls.values())) == (0, 5, 5, 10) and (ledger is None or ledger == calls),
              "Changed model budget")
        ledger = calls
        results[arm] = (cmd, path, inputs)
    return {k: torch.stack([row[i] for row in results.values()]).cpu().numpy()
            for i, k in enumerate(("commands", "raw", "inputs"))}, ledger


def cell(model, fits: dict, data: dict, meta: dict, device: str = "cuda:0") -> tuple[dict, dict]:
    first = Imagined(*(torch.as_tensor(data[k][:100], device=device) for k in ("start", "path", "commands")))
    slots = torch.as_tensor(data["slots"][100:], device=device)
    inputs = [torch.as_tensor(data[k][100:], device=device) for k in ("start", "goal", "previous")]
    results, ledger = decide(model, first, slots, *inputs, fits)
    # Only after all new plans exist do we access original future commands.
    cmd, path = results["commands"], results["raw"]
    check(np.array_equal(cmd[0], data["commands"][100:]) and np.array_equal(path[0], data["path"][100:]),
          "Direct recurrence did not reproduce")
    check(np.array_equal(results["inputs"][0, :, 1:], path[0, :, :-1])
          and (results["inputs"][:, :, 0] == data["start"][100:]).all(), "Different solve input")
    check((cmd[:, :, 0] == cmd[0, :, 0]).all() and (path[:, :, 0] == path[0, :, 0]).all(),
          "Changed first block")
    results["physical"] = inverse_transform(cmd, np.array(meta["scaler"]))
    results["slots"] = slots.cpu().numpy()
    check(all(np.isfinite(a).all() for a in results.values()), "Malformed plan")
    return results, ledger


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    check(hashes == {k: digest(v) for k, v in data.items()}, "Changed plan file")
    return data


def main(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    records, sources = metric.prior.inputs()
    report = read(metric.OUTPUT)
    check(report["setup"] == metric.version() and read(metric.prior.OUTPUT)["inputs"] == sources
          and report["gpu"] == gpu and list(ARMS) == report["arms"], "Unverified metric")
    check(all(report["diagnostics"][s]["improve_both"] for s in ("validation", "replication")),
          "Did not clear development screen")
    CACHE.mkdir(parents=True, exist_ok=True)
    setup, table = versions(), {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", w)
            expected = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to("cuda:0")
            fits = report["weights"][str(w)]["frozen"]["fits"]
            for key, meta in sorted(records.items()):
                if w != meta["weight"] or meta["panel"] == "source":
                    continue
                check(meta["checkpoint"] == expected, "Different weights")
                arrays, budget_log = cell(model, fits, enc.load(key, meta), meta)
                hashes = {k: digest(v) for k, v in arrays.items()}
                path = CACHE/(key+".npz")
                if verify or path.exists():
                    load(key, hashes)
                else:
                    with path.open("xb") as f:
                        np.savez_compressed(f, **arrays)
                table[key] = dict(arrays=hashes, calls=budget_log, weight=w, draw=meta["draw"],
                                  panel=meta["panel"], replanned=len(arrays["slots"]))
                print("Plans", key, len(arrays["slots"]), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(len(table) == 36 and setup == versions(), "Incomplete paired plans")
    frames.save(OUTPUT, dict(code=setup, gpu=gpu, scope="retrospective_frozen_source",
                             panels=table, arms=list(ARMS)), verify)
    print("Verified", len(table), "batches", sum(a["replanned"] for a in table.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
