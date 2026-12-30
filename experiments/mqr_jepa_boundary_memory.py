"""Freeze episode actions before any new temporal inverse update, on old PushT sources."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_growth_stream as parent
from mqr.jepa import boundary_memory as memory

ARMS = memory.ARMS
frames, enc, e1, history = parent.frames, parent.enc, parent.e1, parent.history
CACHE = enc.HOME/"cache/pusht-boundary"
OUTPUT = frames.OUT/"boundary_plans.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_boundary_protocol.md"


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(memory.__file__), parent.OUTPUT,
             ROOT/"test_mqr_jepa_boundary_memory.py")
    return {**parent.versions(), **{str(f.resolve().relative_to(ROOT)): e1.sha256_file(f) for f in files}}


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in arrays.items()} == hashes, "Changed boundary record")
    return arrays


def previous(key: str, meta: dict, archive) -> np.ndarray:
    """Read the exact issued history before the start, including upstream left zero padding."""
    path = frames.DEV/frames.PANELS[meta["panel"]][0]/f"{key}-identity.json"
    row = read(path)
    return enc.starting_actions(row, archive)


def state(learner: memory.OnlineHistory) -> dict:
    return {k: dict(n=f.n, energy=f.history_energy,
                    hashes=[digest(t.cpu().numpy()) for t in (f.gram, f.rhs) if t is not None],
                    statistic_bytes=sum(t.element_size()*t.numel() for t in (f.gram, f.rhs) if t is not None))
            for k, f in learner.fits.items()}


def issue(heads: dict, key: str, meta: dict, old: dict) -> tuple[dict, memory.FirstSolve]:
    data = history.source(key, meta)
    slots, u = history.old.before(key, data, meta)
    z, p, goal, a, ids = [torch.as_tensor(t, device="cuda:0") for t in
                          (data["start"], data["path"][:100], data["goal"][100:], u, slots)]
    limit = float(np.sqrt(np.mean(np.square(meta["scaler"][1]))))
    batch = memory.FirstSolve(z[:100], p, a[:100], ids, z[100:], limit)
    arrays = {"slots": slots}
    raw = a[100:]
    zero = raw.new_zeros((len(ids), 2), dtype=torch.float64)
    plans = []
    for arm in ARMS:
        h = heads[arm]
        if h is None:
            plans.append((raw, zero, zero, zero[0]))
            continue
        plans.append(h.plan(batch.measured, goal, batch.physical[ids, -5:], raw, limit))
        arrays["coef_"+arm] = torch.cat([h.w, h.g]).cpu().numpy()
    for field, tensor in zip(("physical", "request", "gap", "singular"), zip(*plans, strict=True), strict=True):
        arrays[field] = torch.stack(tensor).cpu().numpy()
    result = arrays["physical"]
    check(all(np.isfinite(t).all() for t in arrays.values()) and np.array_equal(result[0], u[100:])
          and (result[:, :, :10] == result[:1, :, :10]).all()
          and np.linalg.norm(result.astype(float)-result[0], axis=-1).max() < limit+1.e-6, "Invalid plans")
    same = parent.load(key, old["arrays"])
    check(np.array_equal(result[ARMS.index("visual")], same["physical"][parent.ARMS.index("signed")]),
          "Changed visual-only inverse")
    check(np.array_equal(result[ARMS.index("both")], result[ARMS.index("fifo")]), "Full memory mismatch")
    check(np.max(np.abs(arrays["request"][ARMS.index("both")]-
                        arrays["request"][ARMS.index("fifo")])) < 1.e-9, "Full subspace inconsistency")
    return arrays, batch


@torch.no_grad()
def run(verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    gpu = e1.bind_gpu()
    setup = versions()
    inputs, _ = history.old.regression.prior.inputs()
    previous_run = read(parent.OUTPUT)
    check(previous_run["gpu"] == gpu and previous_run["code"] == parent.versions(), "Missing verified parent")
    CACHE.mkdir(parents=True, exist_ok=True)
    panels = {}
    with h5py.File(enc.HOME/"datasets/pusht_expert_train.h5", "r") as archive:
        for group, weight, keys in history.batches(inputs):
            learner = memory.OnlineHistory()
            for j, key in enumerate(keys):
                meta = inputs[key]
                old = previous_run["panels"][key]
                before = state(learner)
                heads = learner.begin(j)
                arrays, first = issue(heads, key, meta, old)
                check(before == state(learner), "Premature training")
                hashes = parent.precedent.store(CACHE/(key+".npz"), arrays, verify)
                prefix = previous(key, meta, archive)
                decision = learner.commit(j, first, torch.as_tensor(prefix, device="cuda:0"))
                panels[key] = dict(panel=group, weight=weight, draw=meta["draw"], batch=j, prefix=digest(prefix),
                                   before=before, after=state(learner), gate=decision, arrays=hashes,
                                   replanned=len(first.slots))
                print("Committed boundary batch", key, flush=True)
    check(set(panels) == set(previous_run["panels"]) and setup == versions(), "Incomplete run")
    frames.save(OUTPUT, dict(arms=list(ARMS), panels=panels, code=setup, gpu=gpu,
                             scope="known_pusht_development_temporal_inverse"), verify)
    print("Verified temporal history plans", len(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
