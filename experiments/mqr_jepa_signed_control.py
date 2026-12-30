"""Commit signed late corrections on genuine old replan inputs before physical evaluation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from experiments import mqr_jepa_signed_motion as regression
from mqr.jepa import signed_control as ctl
from mqr.jepa.arrival_memory import Path as Imagined

CACHE = enc.HOME/"cache/pusht-signed-control"
OUTPUT = frames.OUT/"signed_plans.json"
ARMS = tuple(ctl.ARM)
PROTOCOL = ROOT/"analysis/mqr_jepa_signed_control_protocol.md"


def versions() -> dict:
    files = (Path(__file__), Path(ctl.__file__), PROTOCOL, regression.OUTPUT, Path(regression.__file__),
             ROOT/"analysis/mqr_jepa_intact_guarded.py", ROOT/"analysis/mqr_jepa_actor_control.py",
             ROOT/"analysis/mqr_jepa_intact_recovery.py")
    return {str(f.resolve().relative_to(ROOT)): e1.sha256_file(f) for f in files}


def before(key: str, data: dict, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct complete original plans from the independently audited old evidence."""
    row = read(frames.DEV/frames.PANELS[meta["panel"]][0]/f"{key}-identity.json")
    sent, trace = executed(row), row["trace"]
    physical = inverse_transform(data["commands"], np.array(meta["scaler"]))
    slots = data["slots"][100:]
    check(len(trace["solver_calls"]) == 2 and len(slots) and slots.tolist() == trace["solver_calls"][1]["slots"]
          and digest(data["commands"][100:]) == trace["solver_calls"][1]["plan_sha256"] and
          digest(data["commands"][:100]) == trace["solver_calls"][0]["plan_sha256"]
          and np.array_equal(physical[slots], sent[:25, slots].transpose(1, 0, 2)), "Original plan drift")
    for j, i in enumerate(slots):
        stop = trace["live_steps"][i]
        check(np.array_equal(physical[100+j, :stop-25], sent[25:stop, i]), "Non-executed command mismatch")
    return slots, physical


@torch.no_grad()
def issue(key: str, data: dict, meta: dict, estimates: dict) -> dict:
    slots, physical = before(key, data, meta)
    z, p, u, g, a = (torch.as_tensor(x, device="cuda:0") for x in
                     (data["start"], data["path"], data["commands"], data["goal"], physical))
    first = Imagined(z[slots], p[slots], u[slots])
    second = Imagined(z[100:], p[100:], u[100:])
    w = {name: torch.tensor(info["coefficients"], device="cuda:0", dtype=torch.float64)
         for name, info in estimates.items()}
    limit = float(np.sqrt(np.mean(np.square(meta["scaler"][1]))))
    outputs = ctl.proposals(first, second, g[100:], a[slots], a[100:], w, limit)
    results = {k: v.cpu().numpy() for k, v in outputs.items()}
    check(np.array_equal(results["physical"][0], physical[100:]) and all(np.isfinite(v).all()
          for v in results.values()), "Invalid original or adjusted plans")
    for cfg, altered in zip(ctl.ARM.values(), results["physical"], strict=True):
        check(np.array_equal(altered[:, :-cfg.tail], physical[100:, :-cfg.tail])
              and np.linalg.norm((altered.astype(np.float64)-physical[100:]), axis=2).max() < limit+1.e-6,
              "Incorrect tail or unbounded revision")
    return dict(**results, slots=slots)


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        values = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in values.items()} == hashes, "Changed signed commands")
    return values


def main(verify: bool) -> None:
    gpu = e1.bind_gpu()
    setup = versions()
    inputs, source = regression.prior.inputs()
    fitted = read(regression.OUTPUT)
    check(fitted["code"] == regression.versions() and fitted["gpu"] == gpu and fitted["fork"]
          and source == read(regression.prior.OUTPUT)["inputs"], "Unqualified readout")
    CACHE.mkdir(parents=True, exist_ok=True)
    panels = {}
    for key, meta in sorted(inputs.items()):
        if meta["panel"] == "source":
            continue
        values = issue(key, enc.load(key, meta), meta, fitted["heads"][str(meta["weight"])])
        hashes = {k: digest(v) for k, v in values.items()}
        path = CACHE/(key+".npz")
        if verify or path.exists():
            load(key, hashes)
        else:
            with path.open("xb") as handle:
                np.savez_compressed(handle, **values)
        panels[key] = dict(arrays=hashes, weight=meta["weight"], draw=meta["draw"],
                           panel=meta["panel"], replanned=len(values["slots"]))
        print("Signed plans", key, flush=True)
    check(len(panels) == 36 and setup == versions(), "Missing or changed commands")
    result = dict(scope="posthoc_development_plans", code=setup, gpu=gpu, arms=list(ARMS),
                  configuration={k: asdict(v) for k, v in ctl.ARM.items()}, panels=panels)
    frames.save(OUTPUT, result, verify)
    print("Checked signed plans", len(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main(args.verify)
