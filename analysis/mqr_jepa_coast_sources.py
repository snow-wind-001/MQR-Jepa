"""Audit the independent E1/E5 development frames and strictly previous requests."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_coast_sources as run


def reconstruct(f, starts: list, values: dict) -> int:
    """Recover histories in physical units without using the candidate slicing routine."""
    n = len(starts)
    commands = np.zeros((n, 5, 2), dtype=np.float32)
    padded = 0
    for i, (ep, t) in enumerate(starts):
        first = int(f["ep_offset"][ep])
        check(0 <= t and t+25 < int(f["ep_len"][ep]), "Out-of-bounds camera timeline")
        for label, tt in (("goal", t+25), ("rgb", t)):
            j = first+tt
            check(int(f["ep_idx"][j]) == ep and int(f["step_idx"][j]) == tt
                  and np.array_equal(f["pixels"][j], values[label][i]), "Wrong image or origin")
        for lag in range(1, 6):
            if t >= lag:
                j = first+t-lag
                check(f["ep_idx"][j] == ep and f["step_idx"][j] == t-lag
                      and np.isfinite(f["action"][j]).all(), "Invalid history request")
                commands[i, -lag] = f["action"][j]
            else:
                padded += 1
    check(set(values) == {"rgb", "goal", "history"} and digest(commands) == digest(values["history"]),
          "Noncausal or extra policy field")
    return padded


def audit(args) -> None:
    root, cache = run.paths(args.pilot)
    folder = root/"observations"
    book = run.signed(folder/"submitted.json")
    checks = {}
    with h5py.File(run.SOURCE, "r", swmr=True, rdcc_nbytes=64 << 20) as data:
        lengths = data["ep_len"][:].astype(np.int64)
        spec = run.design(args.pilot, lengths)
        check(spec == read(folder/"design.json") and book["design"] == run.sha(folder/"design.json")
              and book["batches"].keys() == spec["origins"].keys(), "Changed observations")
        assigned = set()
        for name, arms in spec["origins"].items():
            ids = {e for e, _ in arms}
            check(len(ids) == run.BATCH and assigned.isdisjoint(ids), "Overlapping sources")
            assigned |= ids
            values = run.load(cache/"observations"/name, book["batches"][name])
            checks[name] = dict(padded=reconstruct(data, arms, values), starts=digest(np.asarray(arms)))
            print("Rebuilt Reacher views", name, flush=True)
    run.seal(folder/"audit.json", dict(source=run.sha(folder/"submitted.json"),
             sources=len(assigned), checks=checks), args.verify)


if __name__ == "__main__":
    audit(run.options())
