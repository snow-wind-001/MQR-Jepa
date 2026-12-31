"""Recompute causal online gains and replay both stages in the original PushT world."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_erasure_data as camera
from analysis import mqr_jepa_lewm_pusht as reference
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_push_adapt as run

base, online = run.base, run.online


def features(u: np.ndarray, method: str) -> tuple:
    """CPU double-precision reference using explicit 2-by-2 maps."""
    q = np.tanh(u.astype(float))
    order = np.arange(5)
    origin = np.tile([np.sqrt(2.), 0.], 5)
    history = []
    for j in range(5):
        if method == "swap" and j == 2:
            order[1:3] = [2, 1]
        state = np.repeat(origin[None], len(u), 0)
        for k in order[:j+1]:
            if method == "sum":
                state += .5*q[:, k]
            elif method not in ("scalar", "current"):
                for layer in (0, 1):
                    start = layer if method != "parallel" else 0
                    x = np.arange(start, 10, 2)
                    y = (x+1) % 10
                    phi = q[:, k, layer::2] / 2.
                    a, b = state[:, x], state[:, y]
                    state[:, x] = a*np.cos(phi) - b*np.sin(phi)
                    state[:, y] = a*np.sin(phi) + b*np.cos(phi)
        history.append(state)
    memory = np.stack(history, 1)-origin
    direct = np.zeros_like(q) if method == "scalar" else q
    f = np.concatenate((np.ones_like(q[:, :, :1]), direct / np.sqrt(10.), memory / np.sqrt(10.)), 2)
    return history[-1], f


def least_squares(x: np.ndarray, d: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Use augmented least squares instead of the batched normal equation."""
    ridge = max(1.e-8, np.sum(d*d) / len(d))
    system = np.vstack([(x[:, None]*d[:, :, None]).reshape(-1, 21), np.sqrt(ridge)*np.eye(21)])
    target = np.r_[(b-d).flatten(), np.zeros(21)]
    return np.linalg.lstsq(system, target, rcond=None)[0]


def verify_fit(x: dict, first: dict, method: str, scale, actual: np.ndarray) -> float:
    slots = x["slots"]
    u = first["sent"][:25, slots].reshape(-1, 2)
    normalized = scale.transform(u).reshape(25, len(slots), 2).transpose(1, 0, 2).reshape(-1, 5, 10)
    check(np.array_equal(normalized, x["commands"]) and np.array_equal(x["visible"], actual),
          "Unexpected first-stage history")
    prior = first["0_path"][slots, 1:]
    d = np.diff(prior, axis=1).astype(float)
    b = np.diff(np.concatenate((prior[:, :1], actual), axis=1), axis=1).astype(float)
    h, f = features(normalized, method)
    weights, gains = [], []
    for feature, p, y in zip(f, d, b, strict=True):
        weights.append(least_squares(feature, p, y))
        fitted = least_squares(feature[:4], p[:4], y[:4])
        held = feature[-1].copy()
        if method == "removed":
            held[11:] = 0.
        gains.append(1. if method == "unchanged" else 1.+np.clip(held@fitted, -.5, .5))
    err = np.stack([np.square(b[:, -1] - d[:, -1]*v).mean(-1)
                    for v in (1., np.array(gains)[:, None])], 1)
    expected = dict(weights=np.stack(weights), state=h, errors=err, held_gain=gains)
    peak = max(np.abs(x[k].astype(float)-v).max() for k, v in expected.items())
    check(peak < 5.e-6, "Online response differs from the independent least-squares solution")
    return float(peak)


def score(all_data: dict, ids: np.ndarray) -> dict:
    """Report paired outcome, survival and forecast diagnostics at a fixed first plan."""
    labels, inverse = np.unique(ids, return_inverse=True)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(620717)
    rows = rng.integers(0, len(labels), size=(10000, len(labels)))
    results = {}
    tests = []
    for basis, data in all_data.items():
        reference_row, main = data["unchanged"], data["ring"]
        live = reference_row["alive"][25] if len(reference_row["alive"]) > 25 else np.zeros(len(ids), bool)
        methods = {}
        for name, v in data.items():
            first = np.where(v["success"], v["hit"].argmax(0)+1, 0)
            check(np.array_equal(v["alive"].sum(0), np.where(first, first, 50)), "Inconsistent stopping")
            methods[name] = dict(success=int(v["success"].sum()), first=first.tolist(),
                                 late=int(v["success"][live].sum()),
                                 errors=v["errors"].mean(0).tolist() if live.any() else None)
        comparisons = {}
        for name in data:
            if name == "ring":
                continue
            x = data[name]
            n = min(len(x["alive"]), len(main["alive"]))
            common = main["alive"][:n] & x["alive"][:n]
            changed = np.any(main["sent"][:n] != x["sent"][:n], axis=2) & common
            diff = main["success"].astype(int)-x["success"].astype(int)
            check(not changed[:25].any() and ((diff == 0) | changed.any(0)).all(),
                  "Invalid early or unobserved effect")
            a = np.bincount(inverse, weights=diff).astype(int)
            result = dict(changed=int(changed.any(0).sum()), saved=int((diff>0).sum()),
                       lost=int((diff<0).sum()), net=int(diff.sum()), p=reference.exact(a.tolist()),
                       interval=np.quantile(a[rows].sum(1)/sizes[rows].sum(1), [.025, .975]).tolist())
            tests.append(result)
            comparisons[name] = result
        results[basis] = dict(total=len(ids), second=int(live.sum()), methods=methods, contrasts=comparisons)
    bound = 0.
    for j, row in enumerate(sorted(tests, key=lambda r: r["p"])):
        bound = min(1., max(bound, (len(tests)-j)*row["p"]))
        row["holm"] = bound
    return results


@torch.inference_mode()
def main() -> None:
    args = base.options()
    upstream, cfg, dataset, scale, power, details, spec, raw = run.inputs(args)
    folder, cache = run.paths(args)
    sub = signed(folder / "submitted.json")
    check(sub["design"] == sha(folder / "design.json") and spec == read(folder / "design.json")
          and set(sub["methods"]) == set(spec["bases"]), "Changed comparison")
    model = base.released.model()
    all_data, audits = {}, {}
    for basis, group in sub["methods"].items():
        original = raw[basis]
        check(set(group) == set(online.METHODS), "Missing active methods")
        active = len(original["sent"]) > 25
        if active:
            live = np.flatnonzero(original["alive"][25])
            frames = original["cameras"][:5, live].transpose(1, 0, 2, 3, 4).reshape(-1, 224, 224, 3)
            actual = np.concatenate([camera.independent(model, frames[j:j+128])
                                     for j in range(0, len(frames), 128)]).reshape(len(live), 5, 192)
        reduced, errors = {}, {}
        for name, sig in group.items():
            x = run.archive.retrieve(cache / basis / (name+".npz"), sig)
            run.verify_prefix(x, original, name)
            if active:
                errors[name] = verify_fit(x, original, name, scale, actual)
                complete = {**{k: v for k, v in original.items() if k.startswith("0_")}, **x}
                reference.stages(complete, scale, basis, power, cfg.seed)
            replay = reference.PhysicalReplay({**x, "pixels": original["pixels"], "goal": original["goal"]})
            observed = base.replay_world(upstream, cfg, dataset, details, replay)
            check(all(np.array_equal(v, x[k]) for k, v in observed.items()), "Different realized outcomes")
            reduced[name] = {k: v for k, v in x.items() if k in ("sent", "alive", "hit", "success", "errors")}
            print("Replayed online control", basis, name, flush=True)
        if active:
            check(np.array_equal(reduced["removed"]["errors"][:, 0], reduced["ring"]["errors"][:, 0]),
                  "Held block differs")
            for key in ("weights", "state"):
                check(group["ring"][key] == group["removed"][key], "Different fitted readout")
        all_data[basis], audits[basis] = reduced, errors
    result = score(all_data, np.array(details["selection"])[:, 1])
    run.seal(folder / "audit.json", dict(submitted=sha(folder / "submitted.json"), errors=audits,
                                         results=result), args.verify)


if __name__ == "__main__":
    main()
