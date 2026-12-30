"""Commit both JEPA predictions and all actions before learning from a completed first plan."""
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
from experiments import mqr_jepa_temporal_planes as precedent
from mqr.jepa import growth_stream as growth
from mqr.jepa.signed_stream import FirstSolve

CACHE = enc.HOME/"cache/pusht-growth-stream"
PROTOCOL = ROOT/"analysis/mqr_jepa_growth_stream_protocol.md"
OUTPUT = frames.OUT/"growth_stream_plans.json"
ARMS = growth.ARMS
FORECASTS = (*ARMS, "trial")


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(growth.__file__), Path(history.__file__),
             ROOT/"test_mqr_jepa_growth_stream.py", Path(precedent.__file__), precedent.OUTPUT)
    return {**precedent.versions(), **{str(f.resolve().relative_to(ROOT)): e1.sha256_file(f) for f in files}}


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    check({k: digest(x) for k, x in arrays.items()} == hashes, "Changed growth records")
    return arrays


def state(learner: growth.GrowthStream) -> dict:
    eq = learner.inverse
    arrays = [x.cpu().numpy() for x in (eq.gram, eq.rhs) if x is not None]
    return dict(rows=eq.count, terms={k: [vars(v).copy() for v in a] for k, a in learner.terms.items()},
                statistic_bytes=sum(a.nbytes for a in arrays), stats=[digest(a) for a in arrays],
                gate=vars(learner.gate).copy(), active=learner.active)


@torch.no_grad()
def decide(snapshot: growth.Snapshot, key: str, meta: dict, reference: dict) -> tuple[dict, FirstSolve, dict]:
    data = history.source(key, meta)
    slots, u = history.old.before(key, data, meta)
    z, p, g, ctrl, ids = [torch.as_tensor(t, device="cuda:0") for t in
                          (data["start"], data["path"], data["goal"], u, slots)]
    scale = float(np.sqrt(np.mean(np.square(meta["scaler"][1]))))
    first = growth.Plan(z[:100], p[:100], ctrl[:100], scale)
    pred = snapshot.predict(first)
    second = growth.Plan(z[100:], p[100:], ctrl[100:], scale)
    proposed, requests = snapshot.control(second, g[100:])
    future = snapshot.predict(second)
    physical = torch.stack([proposed[name] for name in ARMS])
    first_prediction = torch.stack([pred[name] for name in FORECASTS])
    second_prediction = torch.stack([future[name] for name in FORECASTS])
    request = torch.stack([requests[name] for name in ARMS])
    zero = z.new_zeros(z.shape[1], 2, dtype=torch.float64)
    check(torch.equal(physical[0], ctrl[100:]) and (physical[:, :, :10] == ctrl[100:, :10]).all()
          and (physical.double()-ctrl[100:]).norm(dim=3).max() < scale+1.e-6, "Invalid revision")
    if not snapshot.number:
        check((physical == physical[:1]).all(), "Changed cold-start actions")
    if snapshot.active == growth.BASE:
        check(torch.equal(proposed["masked"], proposed["dynamic"]), "Premature use of a new ring")
    w = zero if snapshot.w is None else snapshot.w
    effect = -(future["dynamic"]-future["masked"])@w
    check((requests["dynamic"]-requests["masked"]-effect).abs().max() < 1.e-10, "Different inverse")
    arrays = dict(first=first_prediction.cpu().numpy(), second=second_prediction.cpu().numpy(), slots=slots,
                  physical=physical.cpu().numpy(), request=request.cpu().numpy(), w=w.cpu().numpy(),
                  first_w=(zero if snapshot.previous is None else snapshot.previous).cpu().numpy())
    old = precedent.load(key, reference["arrays"])
    ix = precedent.ARMS.index("full")
    check(np.allclose(old["heads"][ix], arrays["w"], rtol=1.e-11, atol=1.e-12)
          and np.array_equal(old["physical"][ix], arrays["physical"][ARMS.index("signed")]),
          "Different inverse-only control")
    check(all(np.isfinite(v).all() for v in arrays.values()), "Nonfinite plans")
    batch = FirstSolve(first.start, first.path, first.physical, ids, second.start, scale)
    return arrays, batch, pred


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    inputs, _ = history.old.regression.prior.inputs()
    ref = read(precedent.OUTPUT)
    sources = versions()
    check(ref["code"] == precedent.versions() and gpu == ref["gpu"], "Missing parent")
    CACHE.mkdir(exist_ok=True, parents=True)
    panels = {}
    for label, w, keys in history.batches(inputs):
        learner = growth.GrowthStream()
        for j, key in enumerate(keys):
            old = state(learner)
            snapshot = learner.begin(j)
            arrays, batch, pred = decide(snapshot, key, inputs[key], ref["panels"][key])
            check(state(learner) == old, "History changed before observations")
            hashes = precedent.store(CACHE/(key+".npz"), arrays, verify)
            # Even in retrospective development, persist the prediction and complete plans first.
            gate = learner.commit(j, batch, pred)
            panels[key] = dict(weight=w, draw=inputs[key]["draw"], panel=label, batch=j,
                               before=old, gate=gate, after=state(learner), arrays=hashes,
                               replanned=len(batch.slots), coefficients={k: list(v) for k, v in snapshot.coef.items()})
            print("Growth batch", key, flush=True)
    check(set(ref["panels"]) == set(panels) and sources == versions(), "Missing batch")
    frames.save(OUTPUT, dict(gpu=gpu, code=sources, arms=list(ARMS), forecasts=list(FORECASTS),
                             panels=panels, scope="development_prequential_growth"), verify)
    print("Checked growth stream", len(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
