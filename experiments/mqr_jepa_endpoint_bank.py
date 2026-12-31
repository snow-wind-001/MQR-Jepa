"""Online TwoRoom actuator identification with only the two original planning frames."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_actuator_growth as previous
from mqr.jepa import endpoint_bank as bank

source, archive, seal = previous.source, previous.archive, previous.seal
METHODS = bank.METHODS


def paths(pilot: int) -> tuple[Path, Path]:
    return source.paths(pilot, "endpoints")


def parent(pilot: int, gpu: str) -> tuple:
    trial = int(bool(pilot))
    original, env, records = previous.parent(trial, gpu)
    root, _ = previous.paths(trial)
    check(signed(root / "audit.json")["submitted"] == sha(root / "submitted.json")
          and signed(root / "submitted.json")["design"] == sha(root / "design.json")
          and read(root / "design.json") == original and len(METHODS) == len(previous.METHODS),
          "Changed shared conditions")
    files = (Path(__file__), Path(bank.__file__), ROOT / "analysis/mqr_jepa_endpoint_bank.py",
             ROOT / "test_mqr_jepa_endpoint_bank.py", ROOT / "analysis/mqr_jepa_endpoint_bank_protocol.md")
    spec = dict(pilot=pilot, gpu=gpu, source=sha(records[0] / "audit.json"),
                previous=sha(root / "audit.json"), methods=list(METHODS),
                batches=original["batches"], span=original["reset"],
                files={str(p.relative_to(ROOT)): sha(p) for p in files})
    return spec, env, records


@torch.no_grad()
def expose(chart, x: dict) -> tuple:
    """Use only paired planning-frame codes. Additional archived camera rows are not features."""
    rows = x["active"]
    n = len(rows)
    a = x["first_current"][rows].copy()
    b = x["second_current"].copy()
    u = x["first_request"][rows].astype(float).clip(-1., 1.)
    v = x["second_request"].copy()
    check(a.shape == b.shape == (n, 192) and u.shape == v.shape == (n, 25, 2)
          and (x["stop"][rows] == 25).all(), "Bad replan")
    q = np.zeros((n, 2), dtype=float)
    for i in range(n):
        pair = torch.from_numpy(np.stack((a[i], b[i]))).cuda()
        z = (20.*chart(pair)).cpu().numpy().astype(float)
        q[i] = z[1] - z[0]
    last = 3 + np.cumsum(x["stop"])[rows]
    pixels = (x["pixels"][last].astype(float) - x["pixels"][rows].astype(float)) / 5.
    return u, dict(q=q, pixels=pixels), v


def build(banks: dict, history: dict, u: np.ndarray, measures: dict) -> dict:
    """Choose independently, without training on a concurrent row."""
    choices = {"original": [bank.IDENTITY] * len(u)}
    for k, filters in banks.items():
        y = measures["pixels" if k == "pixels" else "q"]
        choices[k], limited = filters.query(u, y)
        if k != "grow":
            continue
        chosen = choices[k]
        choices["no_recall"] = limited
        choices["active"] = [filters.active] * len(u)
        choices["isolated"] = [bank.local_adjust(bank.IDENTITY, a, t) for a, t in zip(u, y, strict=True)]
        choices["refit"] = [bank.local_adjust(s, a, t) for s, a, t in zip(chosen, u, y, strict=True)]
        choices["cold"] = chosen[:]
        choices["lower"] = [min((c for c in history[s.version] if c.model.depth < s.depth),
                              key=lambda c: (c.cost, c.model.depth)).model if s.depth else s for s in chosen]
    check(set(choices) == set(METHODS), "Missing controller")
    return choices


def issue(choices: dict, u: np.ndarray, v: np.ndarray) -> dict:
    """Each forecast refers to the unchanged second proposal, not its own revised actions."""
    n = len(u)
    plans = np.empty((len(METHODS), n, 25, 2), np.float32)
    predicted = np.empty_like(plans, dtype=float)
    for j in range(n):
        cache = {}
        for i, name in enumerate(METHODS):
            item = choices[name][j]
            key = (item, name == "cold")
            if key not in cache:
                past = np.zeros_like(u[j]) if name == "cold" else u[j]
                model = item.slot()
                plan = bank.ports.correct(model, past, v[j])
                complete = np.vstack((past, v[j].astype(float).clip(-1., 1.)))
                future = bank.ports.predict(model, complete[None])[0, 25:]
                cache[key] = plan, future
            plans[i, j], predicted[i, j] = cache[key]
    check(np.isfinite(plans).all() and np.isfinite(predicted).all()
          and np.array_equal(plans[0], v), "Invalid second command or prediction")
    return dict(plans=plans, predicted=predicted)


def update(banks: dict, history: dict, u: np.ndarray, measures: dict, device: str) -> dict:
    """Update only after all controls and predictions in this batch have been sealed."""
    result, memo = {}, {}
    for name, filters in banks.items():
        source_key = "pixels" if name == "pixels" else "q"
        y = measures[source_key]
        limit = filters.promote(u, y)
        version = filters.round
        key = (source_key, name == "delay", limit, version)
        if key not in memo:
            memo[key] = bank.fit(u, y, limit, version, delays=key[1], device=device)
        support = memo[key]
        filters.stage(support)
        if name == "grow":
            history[version] = support
        result[name] = dict(active=filters.active.packet(), highest=filters.highest,
                            stored=sorted(filters.accepted), pending=[p.packet() for p in support])
    return result


def main() -> None:
    args, gpu = source.options(), source.data.setup()
    cfg, env_cfg, src = parent(args.pilot, gpu)
    folder, cache = paths(args.pilot)
    seal(folder / "design.json", cfg, False)
    stamp, receipts = sha(folder / "design.json"), {}
    chart = source.fit.restore("chart", 0)
    with h5py.File(source.data.DB, "r", swmr=True) as f, source.native.simulator("tworoom") as env:
        for b in range(cfg["batches"]):
            if b % cfg["span"] == 0:
                banks, history = {k: bank.Bank(k) for k in bank.BANKS}, {}
            tag = f"{b:03d}"
            _, x = previous.acquire.get(*src, b)
            u, measures, v = expose(chart, x)
            selected = build(banks, history, u, measures)
            proposals = issue(selected, u, v)
            path = folder / "forecasts" / (tag + ".json")
            arrays = archive.retain(cache / (tag + "-plans.npz"), dict(**proposals, **measures), args.verify)
            seal(path, dict(batch=b, design=stamp, command=digest(u), nominal=digest(v), arrays=arrays,
                            selection={k: [m.packet() for m in t] for k, t in selected.items()}), args.verify)
            learned = update(banks, history, u, measures, "cuda:0")
            origins = env_cfg["origins"][4*b:4*b+4]
            output = previous.execute(env, f, origins, b, env_cfg["channels"][b], x, proposals["plans"])
            replay = archive.retain(cache / (tag + ".npz"), output, args.verify)
            record = folder / "batches" / (tag + ".json")
            seal(record, dict(batch=b, design=stamp, request=sha(path), parent=src[2]["batches"][tag],
                              update=learned, trace=replay), args.verify)
            receipts[tag] = sha(record)
            if (b+1) % 8 == 0 or args.pilot:
                print("Committed endpoint controllers", tag, flush=True)
    check(cfg == parent(args.pilot, gpu)[0], "Endpoint reference changed")
    seal(folder / "submitted.json", dict(design=stamp, batches=receipts), args.verify)


if __name__ == "__main__":
    main()
