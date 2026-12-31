"""Cross initial height, vertical pulse and horizontal timing in the real TwoRoom."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest
from analysis.mqr_jepa_temporal_counts import sha
from experiments import mqr_jepa_door_pairs as door

data, fit = door.data, door.fit
SEED = 613208
OUT, CACHE = data.OUT / "interaction", data.CACHE / "interaction"


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        p = CACHE / f"trial{pilot}"
        return p, p / "arrays"
    return OUT, CACHE


def histories(mirror: int, pulse: int, early: int) -> np.ndarray:
    """Physical [55,2] controls without any inserted observation or hidden-time cue."""
    u = np.zeros((55, 2), np.float32)
    u[:5] = (.2*mirror, -.2)
    u[5:7, 1] = .96*pulse
    u[20:24, 1] = -.96*pulse
    u[35:37, 1] = .96*pulse
    x = 10 if early == 1 else 25
    u[x:x+10, 0] = mirror
    u[40:49, 1] = -1.
    u[49:, 1] = 28./30.
    return u


def scenarios(n: int) -> tuple[list[door.Scenario], np.ndarray]:
    """Record signs only for external checks. A pair varies horizontal timing."""
    check(1 <= n <= 16, "Unregistered jitter sample")
    rng = np.random.default_rng(SEED)
    shuffle = np.random.default_rng(SEED+1)
    cases, keys = [], []
    probes = np.repeat(np.array([[[-1., .6]], [[1., .6]]], np.float32), 5, axis=1)
    for j, (dx, dy) in enumerate(rng.uniform(-.25, .25, (n, 2))):
        for m, a, b in product((-1, 1), repeat=3):
            anchor = np.array([112. + m*(-13.5 + dx), 49. + 14*a + dy])
            start = anchor - np.array([5.*m, -5.])
            goal = np.array([112. + 12.5*m, 77.], np.float32)
            commands = []
            for c in shuffle.permutation([-1, 1]):
                keys.append([j, m, a, b, c])
                commands.append(histories(m, b, c))
            cases.append(door.Scenario(start.astype(np.float32), goal, np.stack(commands), probes.copy()))
    return cases, np.array(keys, np.int64)


def design(gpu: str, pilot: int, cases: list) -> dict:
    cfg = door.design(gpu, pilot, cases)
    files = [Path(__file__), ROOT / "analysis/mqr_jepa_door_interaction.py",
             ROOT / "analysis/mqr_jepa_door_interaction_protocol.md",
             ROOT / "test_mqr_jepa_door_interaction.py"]
    cfg["code"].update({str(p.relative_to(ROOT)): sha(p) for p in files})
    return {**cfg, "seed": SEED}


@torch.inference_mode()
def main() -> None:
    args = door.options()
    gpu = data.setup()
    trial = int(bool(args.pilot))
    folder, cache = paths(args.pilot)
    cases, _ = scenarios(1 if trial else 16)
    cfg = design(gpu, args.pilot, cases)
    fit.seal(folder / "design.json", cfg, False)
    with data.room.native.simulator("tworoom") as env:
        obs, logs = door.simulate(env, cases)
    src, bank = fit.source("pilot", gpu)
    empty = torch.from_numpy(bank["hidden"]).to("cuda:0")
    units = np.asarray(src["scale"])
    refs = {}
    for seed in cfg["models"]:
        models = door.er.observers(int(seed), trial, empty.new_tensor(units), empty)
        check(np.array_equal(data.encode(models.frozen, obs["empty"][None]), bank["hidden"]),
              "Unexpected empty scene")
        anchors = {k: door.images(models.frozen, obs[k]) for k in ("before", "anchor", "goal")}
        view = door.camera_view(anchors, obs["actions"], obs["choices"], units, empty)
        item = door.submit(models, view)
        check(np.array_equal(item["sum"][::2], item["sum"][1::2]), "Sum changed after order swap")
        x = door.images(models.frozen, obs["current"])
        item["clean"] = x
        item["clean_cost"] = door.costs(models.frozen, torch.from_numpy(x).to(empty.device),
                                         view.goal, view.candidates).cpu().numpy()
        check(all(np.isfinite(v).all() for v in item.values()), "Invalid output")
        refs[seed] = fit.archive.retain(cache / (seed + ".npz"), item, args.verify)
        del models
    fit.seal(folder / "submitted.json", dict(design=sha(folder / "design.json"),
             frames=logs, arrays=refs, raw={k: digest(v) for k, v in obs.items()}), args.verify)
    print("Submitted interaction choices", len(cases), len(refs), flush=True)


if __name__ == "__main__":
    main()
