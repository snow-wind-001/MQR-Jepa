"""Fit crossed prediction/content controls. Execute identical source-latch probes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import read, check
from experiments import mqr_jepa_neural_rollout as low
from mqr.jepa import neural_factorial as controls

SEEDS = low.starts.p0.DEV_SEEDS
OUT = low.OUT / "factorial"
CACHE = low.CACHE / "factorial"
CELLS = {c.key: c for c in controls.TREATMENTS}
ORIGINAL = {"p1_d1_c1": "jepa", "p0_d0_c1": "bc"}


def sources(seed: int) -> dict:
    result = low.sources()
    for p in (Path(__file__), Path(controls.__file__), ROOT/"analysis/mqr_jepa_neural_factorial_protocol.md",
              low.OUT/f"probe-{seed}.json", low.starts.paths(seed)[1]):
        result[str(p.relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    return result


def model_path(seed: int, cell: controls.Treatment) -> Path:
    check(seed in SEEDS and cell.key in CELLS, "Development draws only")
    return CACHE / f"model-{seed}-{cell.key}.npz"


def restore(seed: int, cell: controls.Treatment, info: dict) -> controls.ControlledPush:
    with np.load(model_path(seed, cell), allow_pickle=False) as f:
        state = {k: torch.from_numpy(f[k]) for k in f}
    model = controls.ControlledPush(state["mean"], state["scale"], cell)
    model.load_state_dict(state)
    model.requires_grad_(False).eval()
    check(model.fingerprint() == info["trained"] and info["settings"] == asdict(cell), "Model mismatch")
    return model


def train(seed: int, verify: bool) -> None:
    before = sources(seed)
    reference = read(low.OUT/f"probe-{seed}.json")
    arrays, meta = low.starts.load(seed)
    data = low.source_data(arrays)
    check(len(CELLS) == 18 and int((~data["history"]).sum()) == 32
          and reference["starts"] == meta["sha256"], "Unmatched source")
    results = {}
    for key, cell in CELLS.items():
        model, info = controls.fit(data, seed+3185, cell, device="cuda:0")
        info["settings"] = asdict(cell)
        path = model_path(seed, cell)
        if key in ORIGINAL:
            old = reference["model"][ORIGINAL[key]]
            for k in ("initial", "trained", "transitions", "steps", "parameters"):
                check(old[k] == info[k], "No exact replication in "+k)
        if not verify and not path.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.savez(stream, **{k: v.numpy() for k, v in model.state_dict().items()})
        restore(seed, cell, info)
        results[key] = info
        print("FIT", seed, key, info["trained"][:12], flush=True)
    check(before == sources(seed) and len({r["initial"] for r in results.values()}) == 1
          and len({r["schedule"] for r in results.values()}) == 1, "Training or code mismatch")
    low.write(OUT/f"fit-{seed}.json", dict(seed=seed, sources=before, settings=results,
              gpu=os.environ["CUDA_VISIBLE_DEVICES"], torch=str(torch.__version__)), verify)


def weights(seed: int) -> dict:
    meta = read(OUT/f"fit-{seed}.json")
    check(meta["sources"] == sources(seed) and meta["seed"] == seed and set(meta["settings"]) == set(CELLS)
          and meta["gpu"] == read(low.OUT/f"probe-{seed}.json")["gpu"], "Wrong fitted models")
    return meta["settings"]


def summarize(result: dict) -> dict:
    bits = {k: "".join(map(str, v[:, 0].astype(int))) for k, v in result.items()
            if k in ("success", "wall", "contact", "delivered")}
    check(all(len(v) == 240 for v in bits.values()) and not np.any(result["wall"] & result["success"]),
          "Wrong evaluation size or termination")
    return dict(n=240, bits=bits, hits=bits["success"].count("1"), walls=bits["wall"].count("1"),
                duration=result["duration"][:, 0].tolist(), steps=int(result["duration"].sum()),
                digests={k: low.starts.tape.array_digest(v) for k, v in result.items()})


def execute(seed: int, verify: bool) -> None:
    info = weights(seed)
    before = sources(seed)
    prior = read(low.OUT/f"probe-{seed}.json")["arms"]
    arrays, meta = low.starts.load(seed)
    inputs = low.subset(arrays, low.PROBE)
    envs = [low.starts.environment() for _ in range(low.BATCH)]
    results, primary = {}, None
    for key, cell in CELLS.items():
        model = restore(seed, cell, info[key])
        for mode in cell.deployments:
            obs = low.rollout(envs, model, mode, inputs, meta["fields"], paired=False, oracle=True, record=True)
            r = summarize(obs)
            if key == "p1_d1_c1":
                old = {"both": "jepa", "current": "no_error", "masked": "no_prediction"}.get(mode)
                if old:
                    check(r["digests"] == prior[old]["digests"], "Changed JEPA replay")
                if mode == "both":
                    primary = obs
            if key == "p0_d0_c1" and mode == "both":
                check(r["digests"] == prior["bc"]["digests"], "Changed imitation replay")
            check(primary is not None, "Need fixed reference first")
            live = np.arange(low.STEPS) < np.minimum(primary["duration"], obs["duration"])[..., None]
            changed = (live & (obs["actions"] != primary["actions"]).any(-1)).any(-1)
            check(not np.any(~changed & (obs["success"] != primary["success"])), "Score without action change")
            r["changed_vs_primary"] = int(changed.sum())
            results[key+"."+mode] = r
            print("PROBE", seed, key, mode, r["hits"], r["walls"], flush=True)
        check(info[key]["trained"] == model.fingerprint(), "Updated source weights")
    path = CACHE/f"factual-{seed}.npz"
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as handle:
            check(set(handle) == set(primary) and all(low.starts.tape.array_digest(handle[k])
                  == prior["jepa"]["digests"][k] for k in primary), "Different factual probe")
    else:
        with path.open("xb") as f:
            np.savez(f, **primary)
    check(len(results) == 42 and before == sources(seed), "Missing probe or changed code")
    low.write(OUT/f"source-{seed}.json", dict(seed=seed, scope="development_oracle_direction",
              sources=before, fit=sha256((OUT/f"fit-{seed}.json").read_bytes()).hexdigest(), arms=results), verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "execute"))
    p.add_argument("--seeds", type=int, nargs="+", required=True, choices=SEEDS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.command == "train":
        low.bind()
    for s in a.seeds:
        (train if a.command == "train" else execute)(s, a.verify)
