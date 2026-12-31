"""Record, without changing either controller, exact consequences of encoding before early stops."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_marker_state as base
from mqr.jepa import marker_response as original

sha, store, state = base.sha, base.store, base.state
MODES = state.MarkerState.MODES
OUT = base.policy.src.OUT / "marker_precision"
LOGS = {
    "marker_state-tworoom-double-1.log": "c26291c352138316b18e7e5448ac5b87f0c2b70ae927c180e6958fb9e644d947",
    "marker-state-precision-1.log": "b30fdcb036d7c9e0a318ef2553df9d480cc3bb6b7657718c26bcdfdd5a07f641",
}


def design(args: argparse.Namespace) -> dict:
    """Bind the already timed code, its pilots and the initially failed exact comparison."""
    check(args.task in base.TASKS and not args.pilot and not args.nvidia, "Expected diagnostic inputs")
    timing = base.OUT / "timing"
    audit = read(timing / "audit.json")
    check(read(timing / "audit.verified.json") == dict(record=sha(timing / "audit.json"))
          and audit["design"] == sha(timing / "design.json")
          and read(timing / "design.json") == base.design(argparse.Namespace(task="timing")),
          "Changed compact or reference runtime")
    check({k: sha(ROOT / ".external/jepa-study/log" / k) for k in LOGS} == LOGS, "Changed failure evidence")
    files = (Path(__file__), ROOT / "analysis/mqr_jepa_marker_precision.py",
             ROOT / "analysis/mqr_jepa_marker_precision_protocol.md", ROOT / "test_mqr_jepa_marker_precision.py",
             ROOT / "mqr/jepa/temporal_trust.py", ROOT / "mqr/jepa/orthogonal_innovation.py")
    return dict(parent=base.design(args), timing=sha(timing / "audit.json"), earlier=LOGS,
                code={str(f.relative_to(ROOT)): sha(f) for f in files})


def host(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


@torch.inference_mode()
def collect(first: dict, x: np.ndarray, goal: np.ndarray, stop: np.ndarray,
            ref: dict, v, scale: np.ndarray, device: str = "cuda:0") -> tuple[dict, dict]:
    """Run full precomputation, then replay the two batch sizes for diagnostic keys only."""
    n, width = len(x), scale.shape[1]
    rows = np.flatnonzero(ref["live"]).tolist()
    command = first["commands"][:, 0]

    def path(z, y, a):
        return state.Path(*(torch.as_tensor(t, device=device) for t in (z, y, a)))

    all_first = path(first["start"], first["paths"][:, 0], first["requests"][:, 0])
    if rows:
        second = path(v.start[:, 1], v.predictions[:, 1], v.actions[:, 1])
    cache = dict(slots=np.asarray(rows, np.int64), stop=stop)
    memory = {}
    for mode in MODES:
        app = state.MarkerState(scale, n, mode)
        app.plan(list(range(n)), all_first, first["history"], x, goal)
        memory[mode] = dict(first=app.storage())
        prefix = []
        for j in range(25):
            active = np.flatnonzero(stop > j).tolist()
            prefix.append(app.send(command[:, j], active)[active])
        cache[mode+"_prefix"] = np.concatenate(prefix)
        if not rows:
            continue
        key = app._key
        value = app.plan(rows, second, command[rows, -5:], v.pixels[:, 2], goal[rows])
        physical = np.full((n, 25, width), np.nan, np.float32)
        physical[rows] = ref["nominal"]
        after = [app.send(physical[:, i], rows)[rows] for i in range(25)]
        memory[mode]["second"] = app.storage()
        cache[mode+"_queue"] = np.stack(after, 1)
        cache.update({mode+"_"+k: host(t) for k, t in value._asdict().items()})
        # Do not consult the subset-only prefix until after all 50 queue calls.
        subset = path(v.start[:, 0], v.predictions[:, 0], v.actions[:, 0])
        if mode == MODES[0]:
            cache["events_all"] = host(original.events(all_first)[rows])
            cache["events_subset"] = host(original.events(subset))
        cut = original.keys(subset, mode)[:, -1] if mode != "uniform" else key[rows]
        cache[mode+"_key_all"] = host(key[rows])
        cache[mode+"_key_subset"] = host(cut)
        cache[mode+"_subset_read"] = host(state.profile(cut, second, mode))
        cache[mode+"_all_read"] = host(state.profile(key[rows], second, mode))
    return cache, memory


def run(args: argparse.Namespace) -> None:
    cfg = design(args)
    gpu = store.bind()
    folder = OUT / args.task
    base.sim.save(folder / "design.json", cfg, args.verify)
    records = {}
    for name, *fields in base.fields(args):
        data, memory = collect(*fields)
        signatures = store.retain(folder / "cache" / (name+".npz"), data, args.verify)
        records[name] = dict(arrays=signatures, memory=memory)
        print("Submitted compact diagnostics", args.task, name, flush=True)
    check(len(records) == 48 and cfg == design(args), "Incomplete or changed compact comparison")
    base.sim.write(folder / "submitted.json", dict(source=sha(folder / "design.json"), gpu=gpu,
                                                   rows=records), args.verify)
    print("Verified compact diagnostic capture", args.task, flush=True)


if __name__ == "__main__":
    run(base.options())
