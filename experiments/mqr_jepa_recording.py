"""Prequential UR5 recording forecasts and separate goal imitation, using archived inputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_real as parent
from analysis import mqr_jepa_real_robust as older
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from mqr.jepa import recording_memory as memory

prior, e1 = parent.run, parent.e1
save, sha = prior.signed.frames.save, e1.sha256_file
OUT = prior.BASE / "recording"
CACHE = prior.CACHE / "recording"
HEADS = ("policy", "f5", "f15", "f25")
PRIMARY = "ring"
PRIMARY_CONTROLS = ("wrong", "mean", "swap", "reset")
DEVICE = "cuda:0"


def versions() -> dict:
    paths = (Path(__file__), Path(memory.__file__), Path(parent.__file__), Path(older.__file__),
             prior.OUT, parent.OUT, older.OUTPUT, older.exp.OUTPUT, ROOT/"analysis/mqr_jepa_recording.py",
             ROOT/"analysis/mqr_jepa_recording_protocol.md", ROOT/"test_mqr_jepa_recording_memory.py",
             ROOT/"test_mqr_jepa_recording.py", ROOT/"test_mqr_jepa_recording_audit.py")
    return {**prior.versions(), **{str(f.relative_to(ROOT)): sha(f) for f in paths}}


def methods(task: str) -> tuple[str, ...]:
    if task not in HEADS:
        raise ValueError("Unknown output head")
    return tuple(k for k in memory.MEMORIES if k != "no_jepa" or task != "policy")


def names(task: str) -> tuple[str, ...]:
    additional = () if task == "policy" else ("wrong_change",)
    return (*methods(task), *(k+"_fixed" for k in methods(task)), *PRIMARY_CONTROLS, *additional)


def design(gpu: str) -> dict:
    return dict(gpu=gpu, code=versions(), cameras=list(prior.VIEWS), weights=list(TRAIN),
                support=list(range(80)), episodes=list(range(80, 136)), batch=4,
                primary=PRIMARY, penalty=memory.REGULARIZATION,
                heads={task: list(names(task)) for task in HEADS}, scope="retrospective UR5 logs")


def combine(parts: dict) -> dict:
    """Keep a narrow list of factual inputs. Do not expose any state label or alternative action."""
    fields = ("z", "one_step", "raw", "context", "starts")
    merged = {k: np.concatenate([parts[split][k] for split in prior.SPLITS if split in parts])
              for k in fields}
    ids = merged["starts"]
    check(np.array_equal(np.lexsort(ids.T[::-1]), np.arange(len(ids)))
          and len(np.unique(ids, axis=0)) == len(ids), "Non-chronological windows")
    return merged


def tensor(x: np.ndarray) -> torch.Tensor:
    return torch.tensor(x.copy(), device=DEVICE, dtype=torch.float64)


def inputs(src: dict, rows: np.ndarray, task: str) -> tuple:
    """Only copy information available before the requested output."""
    if task not in HEADS:
        raise ValueError("Unknown output head")
    p = memory.Prefix(tensor(src["z"][rows, :6]), tensor(src["raw"][rows, :25]),
                      tensor(src["one_step"][rows]))
    if task == "policy":
        return p, p.policy(tensor(src["z"][rows, 10]))
    h = int(task[1:])
    return p, p.prediction(tensor(src["raw"][rows, 25:25+h]), tensor(src["context"][rows, h//5-1]))


def labels(src: dict, rows: np.ndarray, task: str, cap: torch.Tensor | None) -> torch.Tensor:
    """Targets for training only. Score on unmodified observations in the separate analysis."""
    if task != "policy":
        return tensor(src["z"][rows, 5 + int(task[1:])//5])
    if cap is None or not torch.isfinite(cap) or cap <= 0.:
        raise ValueError("Expected a positive support-only action bound")
    y = tensor(src["raw"][rows, 25:])
    peak = y.norm(dim=-1).amax(1)
    return (y * (cap/peak.clamp_min(cap))[:, None, None]).flatten(1)


def threshold(commands: torch.Tensor) -> torch.Tensor:
    peak = commands.norm(dim=-1).amax(1)
    center = peak.quantile(.5)
    return center + 6. * 1.4826 * (peak - center).abs().quantile(.5)


def schedule(ids: np.ndarray, start: int, stop: int) -> tuple[np.ndarray, list[np.ndarray]]:
    if (ids.ndim != 1 or not 0 < start < stop or (stop-start) % 4 or (np.diff(ids) < 0).any()
            or not np.array_equal(np.unique(ids[ids < stop]), np.arange(stop))):
        raise ValueError("Expected complete ordered episodes in groups of four")
    return np.flatnonzero(ids < start), [np.flatnonzero((i <= ids) & (ids < i+4))
                                         for i in range(start, stop, 4)]


def simulate(src: dict, task: str, start: int, stop: int) -> tuple[dict, dict]:
    ids = src["starts"][:, 0]
    train, batches = schedule(ids, start, stop)
    cap = threshold(tensor(src["raw"][train, 25:])) if task == "policy" else None
    base, terms = inputs(src, train, task)
    stats = memory.Support.fit(base, terms)
    y = labels(src, train, task, cap)
    result, logs = {}, {}
    for mode in methods(task):
        change = mode == PRIMARY and task != "policy"
        learner = memory.StreamingKernel(stats.inputs(base, terms, mode), y, change_control=change)
        keys = {"online": mode, "frozen": mode+"_fixed"}
        if mode == PRIMARY:
            keys.update({k: k for k in PRIMARY_CONTROLS})
        if change:
            keys["wrong_change"] = "wrong_change"
        outputs = {k: [] for k in keys.values()}
        records = []
        for step, rows in enumerate(batches):
            ob, features = inputs(src, rows, task)
            old = {} if mode != PRIMARY else {
                k: stats.inputs(ob, features, mode, k) for k in ("swap", "reset")}
            x = stats.inputs(ob, features, mode)
            check(learner.round == step and len(learner.x) == rows[0], "Invalid readout clock")
            issued = learner.submit(step, x, **old)
            receipt = {}
            for key, name in keys.items():
                values = issued[key].cpu().numpy().copy()
                check(np.isfinite(values).all(), "Nonfinite UR5 output")
                outputs[name].append(values)
                receipt[name] = digest(values)
            records.append(dict(batch=step, support=len(learner.x), rows=len(rows),
                                issued=receipt, input=digest(x.cpu().numpy())))
            batch_ids = torch.as_tensor(ids[rows], device=DEVICE)
            learner.reveal(step, labels(src, rows, task, cap), batch_ids, ob.frames[:, 5] if change else None)
        check(learner.round == len(batches) and learner.pending is None and len(learner.x) == (ids < stop).sum(),
              "Incomplete final update")
        logs[mode] = dict(rounds=records, peak_persistent=learner.nbytes(), width=learner.x.shape[1])
        result.update({k: np.concatenate(v) for k, v in outputs.items()})
        del learner
    check(set(result) == set(names(task)), "Partial panel")
    return result, dict(limit=None if cap is None else float(cap), logs=logs)


@torch.inference_mode()
def main(verify: bool, pilot: bool) -> None:
    gpu = e1.bind_gpu()
    reference, _ = parent.inventory()
    if not pilot:
        spec = design(gpu)
        save(OUT/"design.json", spec, verify)
    records = {}
    for weight in TRAIN:
        for view in prior.VIEWS:
            label = f"{view}-s{weight}"
            parts = prior.load(gpu, view, weight, {"support": reference["support"]} if pilot else reference)
            src = combine(parts)
            start, stop = (72, 80) if pilot else (80, 136)
            check(len(src["z"]) == (558 if pilot else 909), "Unexpected recording lengths")
            records[label] = {}
            for task in HEADS:
                proposed, log = simulate(src, task, start, stop)
                if not pilot:
                    signatures = prior.fit.retain(CACHE/f"{label}-{task}.npz", proposed, verify)
                    records[label][task] = dict(arrays=signatures, **log)
                print("Submitted recording forecasts", label, task, flush=True)
            if pilot:
                print("Verified recording pilot", len(HEADS))
                return
    check(spec == design(gpu) and len(records) == 6, "Incomplete or changed UR5 protocol")
    save(OUT/"submitted.json", dict(design=sha(OUT/"design.json"), cells=records), verify)
    print("Verified recording outputs", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.verify, args.pilot)
