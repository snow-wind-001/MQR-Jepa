"""Post hoc diagnostics of a fixed progress gate, not a policy selector."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, EVAL, check, digest, executed, paired, read
from analysis.mqr_jepa_intact_features import unpack
from experiments.mqr_jepa_intact_eval import sha256_file
from experiments.mqr_jepa_pusht_arrivals import save

OUT = ROOT/"analysis/results/mqr_jepa_v4/route_a"
MAIN = OUT/"e1_official"
NATIVE = OUT/"e1_sensitivity_reacher_nvidia"
TASKS = ("tworoom", "pusht", "reacher", "cube")


def ratio(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.linalg.norm(u)/max(np.linalg.norm(v), 1.e-12))


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    return float((u@v)/max(np.linalg.norm(u)*np.linalg.norm(v), 1.e-12))


def one(where: Path, checksums: dict, name: str) -> tuple:
    rows = {}
    for m in ("direct", "identity", "progress_always", "progress_ring"):
        file = where/(name+"-"+m+".json")
        check(sha256_file(file) == checksums[file.name], "Changed file "+str(file))
        rows[m] = read(file)
    base, identity, always, ring = rows.values()
    for alternative in (identity, always, ring):
        paired(base, alternative)
    trace = identity["trace"]
    slots = np.flatnonzero(np.array(trace["live_steps"]) > 25)
    logs = trace["identity_latents"]
    check(len(logs) == 1+int(bool(len(slots))), "Inconsistent planning calls")
    path = unpack(logs[0], 100)
    if not len(slots):
        return [], path, slots, np.empty((0, path.shape[2]))
    y = unpack(logs[1], len(slots))[:, 0]
    instr = ring["trace"]["plans"][1]
    a, b = executed(base), executed(ring)
    values = []
    for j, i in enumerate(slots):
        x, g, p = path[i, 0], path[i, 1], path[i, -1]
        length, error, remaining = g-x, y[j]-p, g-y[j]
        admitted = bool(np.linalg.norm(length) > 1.e-6 and ratio(remaining, length) > .8)
        check(admitted == instr["admitted"][j], "Gate not reproduced")
        d, u, r = (int(row["episode_successes"][i]) for row in (base, always, ring))
        check(r == (u if admitted else d), "Outcome disagrees with selected policy")
        n = min(row["trace"]["live_steps"][i] for row in (base, ring))
        left, right = a[25:n, i], b[25:n, i]
        check(bool((left != right).any()) == admitted, "Executed change and gate differ")
        values.append(dict(weight=base["train_seed"], draw=base["eval_seed"], slot=int(i),
                           source=base["starts"][i], direct=d, applied=r, always=u,
                           admitted=admitted, angle=instr["rotation_angle"][j],
                           command_ratio=ratio(left-right, left), ratio=ratio(remaining, length),
                           mse=float(np.square(error).mean()), persistence=float(np.square(y[j]-x).mean()),
                           predicted_goal=float(np.square(g-p).mean()), observed_goal=float(np.square(remaining).mean()),
                           error_minus_remaining=cosine(error, -remaining)))
    return values, path, slots, y


def summary(rows: list) -> dict:
    if not rows:
        return dict(n=0)
    result = dict(n=len(rows), base=sum(r["direct"] for r in rows), ring=sum(r["applied"] for r in rows),
                  always=sum(r["always"] for r in rows), rescued=sum(r["applied"]>r["direct"] for r in rows),
                  harmed=sum(r["applied"]<r["direct"] for r in rows),
                  cap=sum(r["angle"] >= .525-1.e-6 for r in rows))
    for k in ("mse", "predicted_goal", "observed_goal", "command_ratio", "ratio",
              "error_minus_remaining", "angle", "persistence"):
        x = np.array([r[k] for r in rows])
        check(np.isfinite(x).all(), "Infinite geometry")
        result[k] = dict(mean=float(x.mean()), quartiles=np.quantile(x, [.25,.5,.75]).tolist())
    return result


def audit() -> dict:
    regular, native = read(MAIN/"summary.json"), read(NATIVE/"paired.json")
    check(sha256_file(MAIN/"summary.json") == read(MAIN/"panel.json")["summary_sha256"]
          and len(regular["file_sha256"]) == 288 and len(native["inputs"]["file_sha256"]) == 72,
          "Incomplete parent evidence")
    logs = {name: [] for name in (*TASKS, "nvidia")}
    for task, weight, seed in product(TASKS, TRAIN, EVAL):
        key = f"official-{task}-s{weight}-e{seed}"
        rows, x, slots, y = one(MAIN, regular["file_sha256"], key)
        logs[task].extend(rows)
        if task != "reacher":
            continue
        more, xp, slots2, yp = one(NATIVE, native["inputs"]["file_sha256"], key)
        check(np.array_equal(slots, slots2) and digest(x) == digest(xp), "Different shared solve")
        for a, b, z, zp in zip(rows, more, y, yp, strict=True):
            check(all(a[k] == b[k] for k in ("source", "weight", "draw", "slot")), "Unpaired camera")
            a["renderer_mse"] = b["renderer_mse"] = float(np.square(z-zp).mean())
        logs["nvidia"].extend(more)
    groups = {}
    for k, rows in logs.items():
        groups[k] = dict(all=summary(rows), open=summary([r for r in rows if r["admitted"]]),
                         closed=summary([r for r in rows if not r["admitted"]]))
    return dict(groups=groups, rows=logs, code=sha256_file(Path(__file__)),
                renderer_mse=float(np.mean([v["renderer_mse"] for v in logs["nvidia"]])),
                parents=[sha256_file(p) for p in (MAIN/"panel.json", NATIVE/"paired.json")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = audit()
    save(OUT/"e1_progress_diagnostics.json", output, args.verify)
    print("Checked gate geometry", sum(len(v) for v in output["rows"].values()))
