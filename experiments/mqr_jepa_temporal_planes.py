"""Retain temporal directions from the first rollout, committing each full batch before learning."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from experiments import mqr_jepa_signed_stream as history
from mqr.jepa import temporal_planes as planes
from mqr.jepa.arrival_memory import CommandFit
from mqr.jepa.signed_stream import FirstSolve, calibrate

CACHE = enc.HOME/"cache/pusht-temporal-planes"
OUTPUT = frames.OUT/"planes_plans.json"
ARMS = ("frozen", *planes.MODES)
PROTOCOL = ROOT/"analysis/mqr_jepa_temporal_planes_protocol.md"


def versions() -> dict:
    files = (Path(__file__), Path(planes.__file__), PROTOCOL, Path(history.__file__), history.OUTPUT)
    return {**history.versions(), **{str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in files}}


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        values = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in values.items()} == hashes, "Changed temporal projection plans")
    return values


def decision(heads: dict, key: str, meta: dict) -> tuple[dict, FirstSolve]:
    data = history.source(key, meta)
    slots, control = history.old.before(key, data, meta)
    z, path, g, u, ids = [torch.as_tensor(t, device="cuda:0") for t in
                          (data["start"], data["path"][:100], data["goal"][100:], control, slots)]
    limit = float(np.sqrt(np.mean(np.square(meta["scaler"][1]))))
    first = FirstSolve(z[:100], path, u[:100], ids, z[100:], limit)
    w = torch.stack([z.new_zeros(z.shape[1], 2, dtype=torch.float64) if heads[k] is None else heads[k]
                     for k in ARMS])
    x = z[100:].double()-z[ids].double()
    predictions = torch.stack([x@a for a in w])
    revised = torch.stack([calibrate(heads[k], z[100:], g, u[100:], limit) for k in ARMS])
    check(torch.equal(revised[0], u[100:]) and (revised[:, :, :10] == u[100:, :10]).all() and
          (revised.double()-u[100:]).norm(dim=3).max() < limit+1.e-6, "Unbounded or early intervention")
    return dict(slots=slots, physical=revised.cpu().numpy(), heads=w.cpu().numpy(),
                estimates=predictions.cpu().numpy()), first


def train(models: dict, batch: FirstSolve) -> tuple[dict, dict]:
    x = torch.cat((batch.start[:, None], batch.imagined), dim=1).double().diff(dim=1)
    u = batch.physical.double().reshape(len(x), 5, 5, 2).sum(2)
    real = batch.real()
    saved, info = {}, {}
    for name, p in planes.directions(x, u, batch.scale).items():
        a, b = p.rows(x, u)
        model = models[name]
        model.observe(a, b)
        if len(real[0]):
            model.observe(*real)
        summary = dict(rows=len(a), total_rows=model.count, measured=len(real[0]),
                       visual=float(a.square().sum()/x.square().sum()),
                       command=float(b.square().sum()/u.square().sum()),
                       ranks=torch.bincount(p.rank, minlength=6).tolist(),
                       gram=digest(model.gram.cpu().numpy()), rhs=digest(model.rhs.cpu().numpy()))
        check(max(summary["visual"], summary["command"]) <= 1.+1.e-12, "Invalid compression")
        info[name] = summary
        # The projector, independent of row signs, is the observable from the learner's perspective.
        q = p.q*p.active()[:, :, None]
        saved[name] = (q.transpose(1, 2)@q).cpu().numpy()
    return saved, info


def store(path: Path, arrays: dict, verify: bool) -> dict:
    hashes = {k: digest(v) for k, v in arrays.items()}
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as f:
            check({k: digest(f[k]) for k in f.files} == hashes, "Changed temporal record")
    else:
        with path.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
    return hashes


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    setup = versions()
    inputs, _ = history.old.regression.prior.inputs()
    parent = read(history.OUTPUT)
    check(parent["code"] == history.versions() and parent["gpu"] == gpu, "Different parent panel")
    CACHE.mkdir(parents=True, exist_ok=True)
    panels = {}
    for label, weight, keys in history.batches(inputs):
        models = {m: CommandFit(.01) for m in planes.MODES}
        for i, key in enumerate(keys):
            heads = {k: (m.coefficients() if m.count else None) for k, m in models.items()}
            before = {k: m.count for k, m in models.items()}
            arrays, batch = decision(dict(frozen=None, **heads), key, inputs[key])
            if not i:
                check((arrays["physical"] == arrays["physical"][0]).all(), "Warm start")
            hashes = store(CACHE/(key+".npz"), arrays, verify)
            projectors, rows = train(models, batch)
            saved = store(CACHE/(key+"-projectors.npz"), projectors, verify)
            panels[key] = dict(weight=weight, draw=inputs[key]["draw"], panel=label, batch=i,
                               arrays=hashes, projectors=saved, replanned=len(arrays["slots"]),
                               before=before, evidence=rows)
            print("Committed", key, flush=True)
    check(set(parent["panels"]) == set(panels) and setup == versions(), "Incomplete temporal panel")
    frames.save(OUTPUT, dict(code=setup, arms=list(ARMS), panels=panels, gpu=gpu), verify)
    print("Checked temporal projections", len(panels))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args().verify)
