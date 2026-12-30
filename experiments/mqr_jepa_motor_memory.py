"""Commit all online E1 PushT requests before replaying a single outcome."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_motor_observation as source
from mqr.jepa import motor_memory as memory
from mqr.jepa import motor_online as online


OUT, CACHE = source.OUT / "memory", source.CACHE / "memory"
sha, save = source.sha, source.clips.save
MIXED = {"validation": "ABCBAC", "replication": "ACBCAB"}
ARMS = ("direct", "late", "instant", *online.METHODS, *online.CONTROLS)
PUBLIC = {"first", "prior", "delta", "valid", "slots", "direct", "late"}


def verified(path: Path) -> dict:
    check(read(path.with_suffix(".verified.json")) == {"record": sha(path)}, "Unverified " + str(path))
    return read(path)


def grid(pilot: int) -> dict:
    """Only the external evaluator sees the pairing and assignment to response channels."""
    table = source.base.observer.frames.groups()
    result = {}
    for weight in TRAIN:
        for panel, mixed in MIXED.items():
            keys = sorted([k for k, v in table.items() if v["panel"] == panel and v["weight"] == weight],
                          key=lambda k: table[k]["draw"])
            check(len(keys) == 6 and len({table[k]["draw"] for k in keys}) == 6, "Wrong grid")
            streams = {"mixed": mixed, **{k: k*6 for k in "ABCD"}}
            for label, order in streams.items():
                result[f"{panel}-s{weight}-{label}"] = [[k, c] for k, c in zip(keys, order, strict=True)]
                if pilot:
                    return result
    return result


def inputs() -> dict:
    """Whitelist the scalar unit and observed arrays, no labels or applied commands."""
    proof = source.OUT / "checks.json"
    checks = verified(proof)
    record = source.OUT / "receipts.json"
    receipts = verified(record)
    check(checks["receipt"] == sha(record) and checks["design"] == receipts["design"]
          == sha(source.OUT / "design.json") and checks["cells"].keys() == receipts["cells"].keys()
          and len(receipts["cells"]) == 36, "Unverified response observations")
    manifest = {}
    for key, signature in receipts["cells"].items():
        path = source.OUT / "cells" / (key + ".json")
        check(signature == sha(path), "Observation drift")
        cell = read(path)
        public = {c: entry["public"] for c, entry in cell["channels"].items()}
        check(set(public) == set("ABCD") and all(set(m) == PUBLIC for m in public.values()),
              "Changed visibility")
        manifest[key] = dict(unit=cell["limit"], visible=public)
    return manifest


def design(pilot: int) -> dict:
    paths = [Path(p) for p in (source.__file__, __file__, online.__file__, memory.__file__)]
    paths += [ROOT / k for k in ("analysis/mqr_jepa_motor_memory_protocol.md",
                               "analysis/mqr_jepa_motor_reference.py", "analysis/mqr_jepa_motor_memory.py",
                               "test_mqr_jepa_motor_memory.py", "test_mqr_jepa_motor_stream.py")]
    manifest = inputs()
    streams = grid(pilot)
    check({k for items in streams.values() for k, _ in items} <= manifest.keys(), "Unknown samples")
    return dict(code={str(p.relative_to(ROOT)): sha(p) for p in paths}, streams=streams,
                proof=sha(source.OUT / "checks.json"), observations=manifest,
                arms=list(ARMS), predictors=list(online.METHODS), device="physical CUDA 0", batch=25)


def load(spec: dict, key: str, channel: str) -> tuple:
    row = spec["observations"][key]
    path = source.CACHE / "native" / key / channel / "observed.npz"
    data = source.fit.retrieve(path, row["visible"][channel])
    n = len(data["slots"])
    check(set(data) == PUBLIC and data["valid"].shape == (n,) and data["valid"].dtype == np.bool_
          and np.array_equal(data["slots"], np.unique(data["slots"]))
          and np.all((0 <= data["slots"]) & (data["slots"] < 100))
          and data["prior"].shape == (100, 2) and data["first"].shape == (100, 25, 2)
          and data["delta"].shape == (n, 2) and data["direct"].shape == data["late"].shape == (n, 25, 2)
          and row["unit"] > 0, "Malformed observations")
    return data, row["unit"]


def coefficients(bank: online.MotorBank, event: dict) -> None:
    """Store new versions only, after every action in the microbatch has been committed."""
    if "fit" in event:
        heads = [bank.pending.base, bank.pending.full]
    elif "admit" in event and bank.name == "recent":
        heads = [bank.slots[bank.active].head]
    else:
        return
    event["coefficients"] = [[h.kind, h.index, h.weight.cpu().tolist()] for h in heads if h is not None]


@torch.no_grad()
def submit(banks: dict, data: dict, unit: float, device: str) -> tuple:
    """Only public sensors and nominal commands enter this function. No stream metadata."""
    def standard(x):
        return torch.as_tensor(x, device=device, dtype=memory.FLOAT) / unit

    arrays = {k: data[k].copy() for k in ("slots", "direct", "late")}
    records = {name: [] for name in banks}
    for start in range(0, len(data["first"]), 25):
        current = slice(start, start + 25)
        x = standard(data["first"][current])
        prior = standard(data["prior"][current])
        forecasts = {name: bank.begin(x) for name, bank in banks.items()}
        # Reveal only after the whole batch of pre-update predictions is fixed.
        take = (data["slots"] >= start) & (data["slots"] < start+25)
        rows = torch.as_tensor(data["slots"][take]-start, dtype=torch.long, device=device)
        valid = torch.as_tensor(data["valid"][take], dtype=torch.bool, device=device)
        target = standard(data["delta"][take]) / online.K - online.BOUNDARY * prior[rows]
        late, direct = (standard(data[k][take]) for k in ("late", "direct"))
        for name, bank in banks.items():
            predicted = (forecasts[name] + online.BOUNDARY * prior) * (online.K * unit)
            arrays.setdefault("pred_"+name, np.empty((len(data["first"]), 2)))[current] = predicted.cpu().numpy()
            plans, routes = bank.issue(rows, target, valid, late, direct)
            for k, v in plans.items():
                arr = arrays.setdefault(k, np.empty_like(data["late"]))
                arr[take] = (v*unit).to(torch.float32).cpu().numpy()
            for k, v in routes.items():
                arrays.setdefault("route_"+k, np.empty(len(data["slots"]), np.int64))[take] = v.cpu().numpy()
        for name, bank in banks.items():
            event = bank.finish()
            coefficients(bank, event)
            records[name].append(event)
    check(all(k in arrays and np.isfinite(arrays[k]).all() for k in ARMS), "Lost commands")
    return arrays, records


def root(pilot: int) -> tuple:
    folder = CACHE / (f"pilot{pilot}" if pilot else "native")
    return (folder if pilot else OUT), folder


def run(args, audit=None) -> None:
    report, cache = root(args.pilot)
    spec = design(args.pilot)
    path = report / "design.json"
    proof = report / "receipts.json"
    save(path, spec, args.verify or audit is not None)
    result = dict(design=sha(path), streams={})
    if audit is None:
        gpu = source.old.e1.bind_gpu()
        result.update(gpu=gpu)
    else:
        signed = read(proof) if args.pilot else verified(proof)
        check(signed["design"] == sha(path) and signed["streams"].keys() == spec["streams"].keys(),
              "Mismatched policy inputs")
        result["receipt"] = sha(proof)
    for label, items in spec["streams"].items():
        if audit is None:
            banks = {n: online.MotorBank(n, "cuda:0", controls=n == "dynamic") for n in online.METHODS}
        else:
            banks = audit.banks()
        records = []
        for i, (key, channel) in enumerate(items):
            values, unit = load(spec, key, channel)
            file = cache / label / f"stage{i}.npz"
            ledger = report / "events" / label / f"stage{i}.json"
            if audit is None:
                arrays, events = submit(banks, values, unit, "cuda:0")
                save(ledger, events, args.verify)
                records.append(dict(actions=source.fit.retain(file, arrays, args.verify), events=sha(ledger)))
            else:
                signed_row = signed["streams"][label][i]
                check(sha(ledger) == signed_row["events"], "Changed event order")
                arrays = source.fit.retrieve(file, signed_row["actions"])
                records.append(audit.rebuild(banks, values, unit, arrays, read(ledger)))
        result["streams"][label] = records
        print("Checked motor commitments", label, flush=True)
    check(spec == design(args.pilot), "Policy changed during replay")
    target = proof if audit is None else report / "checks.json"
    save(target, result, args.verify)
    if args.verify:
        save(target.with_suffix(".verified.json"), dict(record=sha(target)), False)
    print("Verified motor commitments", len(spec["streams"]), len(ARMS), flush=True)


if __name__ == "__main__":
    run(source.options())
