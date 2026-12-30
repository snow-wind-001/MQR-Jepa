"""Commit causal actuator forecasts and commands using only the archived visual observations."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_motor_memory as prior
from mqr.jepa import motor_lattice as ml

source, sha, save = prior.source, prior.sha, prior.save
OUT, CACHE = source.OUT / "lattice", source.CACHE / "lattice"
ARMS = ("direct", "late", *ml.METHODS, *ml.CONTROLS)


def design(pilot: int) -> dict:
    files = [Path(m.__file__) for m in (prior, source, prior.memory, prior.online, ml)]
    files += [Path(__file__), ROOT / "analysis/mqr_jepa_motor_lattice_protocol.md",
              ROOT / "analysis/mqr_jepa_lattice_reference.py", ROOT / "analysis/mqr_jepa_motor_lattice.py",
              ROOT / "test_mqr_jepa_motor_lattice.py"]
    check(len(set(ARMS)) == len(ARMS), "Ambiguous policy labels")
    return dict(code={str(p.relative_to(ROOT)): sha(p) for p in files}, streams=prior.grid(pilot),
                observations=prior.inputs(), proof=sha(source.OUT / "checks.json"),
                batch=25, device="physical GPU 0", arms=list(ARMS), learned=list(ml.METHODS))


def policies(device: str) -> dict:
    return {n: ml.ResponseBank(n, device, interventions=n == "lattice") for n in ml.METHODS}


@torch.no_grad()
def submit(banks: dict, data: dict, unit: float, device: str) -> tuple:
    """Forecast before t25. Update only after dispatching all second plans of the current batch."""
    check(set(data) == prior.PUBLIC and set(banks) == set(ml.METHODS) and unit > 0., "Foreign inputs")

    def scaled(raw):
        return torch.as_tensor(raw, device=device, dtype=ml.FLOAT) / unit

    output = {k: data[k].copy() for k in ("slots", "direct", "late")}
    events = {k: [] for k in banks}
    for t in range(0, len(data["first"]), 25):
        batch = slice(t, t+25)
        x = scaled(data["first"][batch])
        previous = prior.online.BOUNDARY * scaled(data["prior"][batch])
        for name, bank in banks.items():
            prediction = bank.begin(x)
            pixels = (prediction+previous) * (prior.online.K*unit)
            output.setdefault("pred_"+name, np.empty((len(data["first"]), 2)))[batch] = pixels.cpu().numpy()
        start, end = data["slots"].searchsorted([t, t+25])
        sl = slice(start, end)
        live = torch.as_tensor(data["slots"][sl]-t, dtype=torch.long, device=device)
        valid = torch.as_tensor(data["valid"][sl], device=device, dtype=torch.bool)
        target = scaled(data["delta"][sl]) / prior.online.K - previous[live]
        nominal = scaled(data["late"][sl])
        for name, bank in banks.items():
            plans, routes = bank.issue(live, target, valid, nominal)
            for label, u in plans.items():
                output.setdefault(label, np.empty_like(data["late"]))[sl] = (u*unit).float().cpu().numpy()
            for label, chosen in routes.items():
                output.setdefault("route_"+label, np.empty(len(data["slots"]), np.int64))[sl] = chosen.cpu().numpy()
        for name, bank in banks.items():
            events[name].append(bank.finish())
    check(all(np.isfinite(a).all() for a in output.values()) and set(ARMS) <= output.keys(),
          "Incomplete or nonfinite command record")
    return output, events


def run(args, audit=None) -> None:
    folder = CACHE / (f"pilot{args.pilot}" if args.pilot else "native")
    report = folder if args.pilot else OUT
    spec = design(args.pilot)
    path, proof = report / "design.json", report / "receipts.json"
    save(path, spec, args.verify or audit is not None)
    result = dict(design=sha(path), streams={})
    if audit is None:
        result["gpu"] = source.fit.bind()
    else:
        signed = read(proof) if args.pilot else prior.verified(proof)
        check(signed["design"] == sha(path) and signed["streams"].keys() == spec["streams"].keys(),
              "Unverified policy streams")
        result["receipt"] = sha(proof)
    for label, items in spec["streams"].items():
        banks = policies("cuda:0") if audit is None else audit.banks()
        records = []
        for i, (key, channel) in enumerate(items):
            values, unit = prior.load(spec, key, channel)
            file = folder / label / f"stage{i}.npz"
            ledger = report / "events" / label / f"stage{i}.json"
            if audit is None:
                arrays, events = submit(banks, values, unit, "cuda:0")
                save(ledger, events, args.verify)
                records.append(dict(actions=source.fit.retain(file, arrays, args.verify), events=sha(ledger)))
            else:
                entry = signed["streams"][label][i]
                check(sha(ledger) == entry["events"], "Different adaptation")
                arrays = source.fit.retrieve(file, entry["actions"])
                records.append(audit.rebuild(banks, values, unit, arrays, read(ledger)))
        result["streams"][label] = records
        print("Checked response stream", label, flush=True)
    check(design(args.pilot) == spec, "Policy or observations changed")
    target = proof if audit is None else report / "checks.json"
    save(target, result, args.verify)
    if args.verify:
        save(target.with_suffix(".verified.json"), dict(record=sha(target)), False)
    print("Verified lattice requests", len(result["streams"]), len(ARMS), flush=True)


if __name__ == "__main__":
    run(source.options())
