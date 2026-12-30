"""Use successive observed windows as one causal episode for real UR5 readouts."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_compact_recording as previous
from mqr.jepa import episode_history as memory

old, save, sha = previous.old, previous.save, previous.sha
OUT, CACHE = previous.OUT.parent/"episode", previous.CACHE.parent/"episode"
TASKS = ("f25", "policy")
BUDGET = {"f25":4196296, "policy":4216872}
METHODS = {**{k:(k, 256) for k in (*memory.LONG, "none", "fast", "ema")},
           "wide":("none", 356), "wide_ema":("ema", 276)}


def design(gpu: str) -> dict:
    prior = previous.design(gpu)
    check(prior==read(previous.OUT/"design.json"), "Changed compact recording specification")
    dependencies = [previous.OUT/(k+".json") for k in ("design", "submitted", "scores")]
    for path in dependencies[1:]:
        check(read(path.with_suffix(".verified.json"))==dict(record=sha(path)), "Unverified compact control")
    files = [Path(__file__), Path(memory.__file__), ROOT/"analysis/mqr_jepa_episode_history.py",
             ROOT/"analysis/mqr_jepa_episode_history_protocol.md", ROOT/"test_mqr_jepa_episode_history.py"]
    return dict(gpu=gpu, weights=list(TRAIN), cameras=list(old.prior.VIEWS), tasks=list(TASKS),
                models={k:list(x) for k,x in METHODS.items()}, primary="carry", budget=BUDGET,
                anchors=previous.SEED, penalty=memory.compact.PENALTY, jitter=memory.compact.JITTER,
                rows=memory.compact.MAX_PENDING, scope="prequential imitation and visual forecasts on UR5 logs",
                code={**prior["code"], **{str(x.relative_to(ROOT)):sha(x) for x in files+dependencies}})


def reset_flags(starts: np.ndarray) -> list[bool]:
    if (starts.ndim!=2 or starts.shape[1]!=2 or not len(starts)
            or not np.issubdtype(starts.dtype, np.integer) or starts[0, 1]!=0):
        raise ValueError("Invalid contiguous episode addresses")
    seq = np.diff(starts[:, 0])
    reset = np.r_[True, seq!=0]
    if (not np.all((seq==0) | (seq==1)) or np.any(starts[reset, 1]!=0)
            or np.any(np.diff(starts[:, 1])[seq==0]!=25)):
        raise ValueError("Gapped, duplicated or interleaved history")
    return reset.tolist()


def continuity(data: dict) -> None:
    reset = reset_flags(data["starts"])
    active = np.flatnonzero(~np.asarray(reset))
    check(np.array_equal(data["z"][active-1, 5:11], data["z"][active, :6])
          and np.array_equal(data["raw"][active-1, 25:], data["raw"][active, :25]),
          "Inconsistent windows")


def fit(data: dict, rows: np.ndarray, mode: str, width: int, task: str, y: torch.Tensor) -> tuple:
    initial, terms = old.inputs(data, rows, task)
    flags = reset_flags(data["starts"][rows])
    chart = memory.Chart.fit(initial, terms, flags, mode)
    support = chart.inputs(initial, terms, flags)
    index = np.random.default_rng(previous.SEED).permutation(len(rows))[:width]
    kernel = memory.dictionary(support, torch.as_tensor(index, device=y.device))
    bases = kernel.features(support)
    learner = memory.Readout(bases, y)
    return chart, kernel, learner, index, bases


def simulate(data: dict, task: str, start: int, end: int) -> tuple:
    ids = data["starts"][:, 0]
    initial, stream = old.schedule(ids, start, end)
    limit = old.threshold(old.tensor(data["raw"][initial, 25:])) if task=="policy" else None
    y = old.labels(data, initial, task, limit)
    logs, output, maps = {}, {}, {}
    for name,(mode, size) in METHODS.items():
        chart, kernel, model, index, phi = fit(data, initial, mode, size, task, y)
        main = name=="carry"
        frozen = model.coefficients()
        if main:
            sham = memory.Readout(phi, y)
            offset = torch.zeros_like(model.center)
        fixed = chart.base.nbytes + chart.state_bytes + kernel.nbytes + 8*int(task=="policy")
        resident = fixed + model.nbytes
        cost = resident + 8*size*memory.compact.MAX_PENDING
        check(cost<=BUDGET[task] and (not main or cost==BUDGET[task]), "Readout budget exceeded")
        batches, projections = [], [phi.cpu().numpy()]
        for step, rows in enumerate(stream):
            visible, terms = old.inputs(data, rows, task)
            flags = reset_flags(data["starts"][rows])
            x = kernel.features(chart.inputs(visible, terms, flags))
            projections.append(x.cpu().numpy())
            check(model.rows==int(rows[0]) and model.round==step, "Out-of-order prediction")
            value = model.submit(step, x)["online"]
            first = x@frozen + model.center
            candidates = {name:value, name+"_fixed":first}
            if main:
                coef = model.coefficients()
                for key in memory.VARIANTS:
                    b = kernel.features(chart.inputs(visible, terms, flags, key))
                    candidates[key] = b@coef + model.center
                candidates.update(wrong=sham.submit(step, x)["online"], mean=first+offset/model.rows)
            issued = {}
            for k,v in candidates.items():
                a = v.detach().cpu().numpy().copy()
                check(np.isfinite(a).all(), "Nonfinite episode output")
                output.setdefault(k, []).append(a)
                issued[k] = digest(a)
            batches.append(dict(prefix=model.rows, rows=len(rows), features=digest(projections[-1]),
                                issued=issued, pending=model.pending_bytes))
            # All visible and diagnostic predictions are sealed before accessing this batch's labels.
            target = old.labels(data, rows, task, limit)
            model.reveal(step, target)
            if main:
                order = memory.history.permute_targets(torch.as_tensor(ids[rows], device=target.device))
                sham.reveal(step, target[order])
                offset += (target-model.center).sum(0)
            check(not model.pending_bytes and model.nbytes+fixed==resident, "Readout grew")
        check(model.round==len(stream) and model.rows==len(ids), "Some rounds were skipped")
        logs[name] = dict(anchors=index.tolist(), width=kernel.anchors.size(1), batches=batches,
                          resident=resident, limit=cost, state=chart.state_bytes)
        maps[name] = np.concatenate(projections)
    return {k:np.concatenate(v) for k,v in output.items()}, maps, dict(
        logs=logs, limit=None if limit is None else float(limit))


def paths(pilot: int) -> tuple:
    if pilot:
        stage = CACHE/f"pilot{pilot}"
        return stage, stage
    return OUT, CACHE/"native"


@torch.inference_mode()
def main(args) -> None:
    gpu = old.e1.bind_gpu()
    config = design(gpu)
    archive,_ = previous.inventory(bool(args.pilot))
    root, cache = paths(args.pilot)
    save(root/"design.json", config, args.verify)
    records = {}
    for view in old.prior.VIEWS:
        for w in TRAIN:
            label = f"{view}-s{w}"
            data = old.combine(old.prior.load(gpu, view, w, archive))
            check(len(data["starts"])==(558 if args.pilot else 909), "Unexpected record count")
            records[label] = {}
            for task in TASKS:
                output, coords, meta = simulate(data, task, 72 if args.pilot else 80, 80 if args.pilot else 136)
                values = old.prior.fit.retain(cache/f"{label}-{task}.npz", output, args.verify)
                phi = old.prior.fit.retain(cache/f"{label}-{task}-phi.npz", coords, args.verify)
                records[label][task] = dict(arrays=values, coordinates=phi, **meta)
                print("Submitted episode forecasts", label, task, len(output), flush=True)
            # Cross-window equality is a check on the archive, never an actor input.
            continuity(data)
            if args.pilot:
                break
        if args.pilot:
            break
    check(config==design(gpu) and len(records)==(1 if args.pilot else 6), "Changed experiment")
    file = root/"submitted.json"
    save(file, dict(design=sha(root/"design.json"), cells=records, pilot=args.pilot), args.verify)
    if args.verify:
        save(root/"submitted.verified.json", dict(record=sha(file)), False)
    print("Verified episode forecasts", len(records), flush=True)


def options() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--pilot", type=int, default=0)
    group.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.pilot < 0:
        cli.error("Pilot number must be positive")
    return args


if __name__ == "__main__":
    main(options())
