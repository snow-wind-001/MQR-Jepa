"""Post-hoc identity checks on first hits versus final success; no new model selection."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_imagined_control as audited
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from analysis.mqr_jepa_predictor_content import contrast

study, e1 = audited.study, audited.e1
OUT = study.OUT/"timing.json"


def status(steps: np.ndarray, won: np.ndarray) -> np.ndarray:
    """0 first plan, 1 after replan, 2 did not succeed by step 50."""
    if (steps.shape != won.shape or not np.issubdtype(steps.dtype, np.integer)
            or not np.isin(won, (0, 1)).all() or not np.all((steps >= 1) & (steps <= 50))
            or np.any((won == 0) & (steps != 50))):
        raise ValueError("Invalid first-hit record")
    return np.where(won > 0, steps > 25, 2).astype(int)


def breakdown(t1: np.ndarray, s1: np.ndarray, t0: np.ndarray, s0: np.ndarray) -> dict:
    """Rows original and columns intervention. Later successes cannot double count a rescue."""
    base, active = status(t0, s0), status(t1, s1)
    if base.shape != active.shape or base.ndim != 2 or base.shape[0] != 3:
        raise ValueError("Need three paired weight rows")
    table = np.bincount((3*base+active).ravel(), minlength=9).reshape(3, 3)
    accelerated = int(table[1, 0]-table[0, 1])
    short = int(table[2, 0]-table[0, 2])
    late = int(table[2, 1]-table[1, 2])
    by_step = []
    for step in range(1, 51):
        a = (t1 <= step) & (s1 > 0)
        b = (t0 <= step) & (s0 > 0)
        by_step.append((a.astype(int)-b).sum(1).tolist())
    check(sum(by_step[24]) == accelerated+short
          and sum(by_step[49]) == short+late == int((s1.astype(int)-s0).sum())
          and np.array_equal(np.sum(by_step[:49], axis=0), np.sum(t0-t1, axis=1)),
          "Invalid time identity")
    change = (active == 0).astype(int)-(base == 0)
    return dict(table=table.tolist(), accelerated=accelerated, early_rescue=short, late_rescue=late,
                by_step=by_step, earlier=contrast(change), steps=contrast(t1-t0),
                net=contrast(s1.astype(int)-s0))


def timing(rows: list, summary: dict) -> dict:
    rows = sorted(rows, key=lambda r:(r["weight"], r["draw"], r["slot"]))
    ids = [(r["source"], r["start"], r["draw"], r["slot"]) for r in rows]
    check(len(rows) == 1800 and ids == ids[:600]*3 and len(set(i[0] for i in ids)) == 600
          and [r["weight"] for r in rows] == np.repeat(sorted(TRAIN), 600).tolist(), "Origin grid")
    def arrays(name):
        return [np.array([r["arms"][name][k] for r in rows]).reshape(3, -1)
                for k in ("stop", "success")]
    result = {}
    base = arrays("frozen")
    for name in study.ARMS:
        out = breakdown(*arrays(name), *base)
        saved = summary["frozen"][name]
        check(out["net"] == saved["contrast"] and out["by_step"][-1] == saved["weight_net"]
              and sum(out["by_step"][24]) == saved["early_successes"]-summary["frozen"]["frozen"]["early_successes"]
              and np.sum(out["by_step"][:49]) == summary["frozen"]["frozen"]["action_steps"]-saved["action_steps"],
              "Different readout counts")
        result[name] = out
    return result


def run(verify: bool) -> None:
    source = read(audited.OUT)
    check(source["receipts"] == e1.sha256_file(study.OUT/"receipts.json")
          and set(source["records"]) == set(study.PANELS), "Changed source analysis")
    result = {p:timing(rows, source["summary"][p]) for p, rows in source["records"].items()}
    study.diag.clips.save(OUT, dict(inputs=e1.sha256_file(audited.OUT), posthoc=True,
                                    code=e1.sha256_file(Path(__file__)), rows=result), verify)
    print("Verified temporal decomposition", len(result), len(study.ARMS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
