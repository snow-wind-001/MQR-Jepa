"""Commit a policy for each live PushT slot before any camera-memory update."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_camera_data as data
from mqr.jepa import camera_memory as cm

CACHE = data.HOME/"cache/pusht-camera-memory"
OUTPUT = data.OUT/"decisions.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_camera_memory_protocol.md"
SCHEDULES = {"primary": "AABBBCCCABCA", "cross": "AACCCCBBBACB", "stable": "A"*12}
VIEWS = {"A": "front", "B": "left", "C": "right"}


def versions() -> dict:
    files = (PROTOCOL, Path(__file__), Path(cm.__file__), ROOT/"test_mqr_jepa_camera_memory.py", data.OUTPUT,
             ROOT/"analysis/mqr_jepa_intact_guarded.py", ROOT/"experiments/mqr_jepa_temporal_planes.py")
    return {**data.versions(), **{str(p.relative_to(ROOT)): data.e1.sha256_file(p) for p in files}}


def observations(cells: dict, weight: int, order: str) -> list[str]:
    """The scheduler alone sees view names. The controller receives only the selected observations."""
    check(len(order) == 12 and order[0] == "A", "Bad schedule")
    front = [k for k, r in cells.items() if k.endswith("-front") and r["weight"] == weight]
    check(len(front) == len({cells[k]["draw"] for k in front}) == 12, "Invalid camera sources")
    front.sort(key=lambda k: (cells[k]["panel"] == "replication", cells[k]["draw"]))
    keys = [cells[k]["original"]+"-"+VIEWS[v] for k, v in zip(front, order, strict=True)]
    check(len({s for k in keys for s, _ in cells[k]["origins"]}) == 1200, "Repeated source")
    for f, k in zip(front, keys, strict=True):
        check(all(cells[k][p] == cells[f][p] for p in ("weight", "origins", "draw", "checkpoint", "scale")),
              "Mismatched conditions")
    return keys


def physical_input(fields: dict, scale: np.ndarray, device: str) -> tuple:
    """Keep private reset/stop metadata outside this function."""
    sigma = float(np.sqrt(np.square(scale[1]).mean()))
    u = inverse_transform(fields["commands"], scale)
    appearance = np.column_stack((fields["rgb_mean"][:100], fields["borders"][:100]))
    z, goal, p, plan, slots, app = (torch.as_tensor(t, device=device) for t in
                                   (fields["start"], fields["goal"], fields["path"], u, fields["slots"], appearance))
    check(len(plan) == 100+len(slots) and len(slots) > 0 and plan.dtype == torch.float32, "Incorrect plans")
    feedback = cm.Feedback(z[slots], p[slots, -1], z[100:], goal[100:], plan[slots], plan[100:], app[slots], sigma)
    return feedback, app, (z[:100], p[:100], plan[:100], sigma)


def describe(banks: dict) -> dict:
    return json.loads(json.dumps({k: asdict(v) for k, v in banks.items()}, allow_nan=False))


def load(name: str, hashes: dict) -> dict:
    with np.load(CACHE/(name+".npz"), allow_pickle=False) as f:
        table = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in table.items()} == hashes, "Plan verification failed")
    return table


@torch.no_grad()
def trial(keys: list[str], stream: str, cells: dict, verify: bool) -> dict:
    """No cross-stream weights, replay labels, or switch signal."""
    banks, heads, log = {}, {}, []
    for i, key in enumerate(keys):
        name = f"{stream}-{i:02d}"
        sample = data.load(key, cells[key])
        feedback, initial, cold = physical_input(sample, np.asarray(cells[key]["scale"]), "cuda:0")
        prior = describe(banks)
        result = cm.decide(feedback, heads, banks) if heads else {
            "physical": feedback.second.unsqueeze(0).expand(len(cm.ARMS), -1, -1, -1)}
        check(torch.equal(result["physical"][0], feedback.second) and all(torch.isfinite(x).all()
              for x in result.values()), "Invalid proposed commands")
        arrays = {k: v.cpu().numpy() for k, v in result.items()}
        hashes = data.old.store(CACHE/(name+".npz"), arrays, verify)
        # Every branch is irrevocably fixed before the first fit or an update.
        log.append(dict(name=name, input=key, before=prior, arrays=hashes))
        if heads:
            banks = {k: banks[k].advance(cm.observe(signal, initial))
                     for k, signal in zip(cm.BANKS, result["evidence"], strict=True)}
        else:
            heads, diagnostics = cm.fit_readouts(*cold)
            weights = data.old.store(CACHE/(stream+"-heads.npz"),
                                     {k: h.cpu().numpy() for k, h in heads.items()}, verify)
            banks = {k: cm.CameraBank.cold(initial) for k in cm.BANKS}
        log[-1]["after"] = describe(banks)
    return dict(decisions=log, diagnostics=diagnostics, heads=weights)


def main(verify: bool) -> None:
    gpu = data.e1.bind_gpu()
    setup = versions()
    receipt = read(data.OUTPUT)
    check(receipt["code"] == data.versions() and receipt["views"] == data.VIEWS and receipt["gpu"] == gpu
          and len(receipt["cells"]) == 108, "Invalid paired observations")
    cells = receipt["cells"]
    CACHE.mkdir(exist_ok=True, parents=True)
    records = {}
    for w in TRAIN:
        for stream, order in SCHEDULES.items():
            name = f"{stream}-{w}"
            keys = observations(cells, w, order)
            records[name] = trial(keys, name, cells, verify)
            print("Committed camera decisions", name, flush=True)
    check(versions() == setup, "Camera decision code changed")
    data.frames.save(OUTPUT, dict(code=setup, gpu=gpu, streams=records, arms=list(cm.ARMS),
                                  banks=list(cm.BANKS), schedules=SCHEDULES), verify)
    print("Checked camera decisions", len(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    main(p.parse_args().verify)
