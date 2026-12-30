"""After both complete audits, pair every shared official PushT baseline across the two runs."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import EVAL, TRAIN, check, digest, executed, paired, read
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_signed_live as run

BASE = run.clean.DEV.parent/"e1_official"
SIGNED = run.directory("published", None)


def compare(a: dict, b: dict) -> dict:
    """All starts, observations, issued actions, stops and outcomes must agree exactly."""
    check(a["mode"] == b["mode"] and a["mode"] in run.COMMON, "Not a shared baseline")
    paired(a, b)
    u, v = executed(a), executed(b)
    check(u.dtype == v.dtype and u.shape == v.shape and np.array_equal(u, v, equal_nan=True),
          "Different commands across evaluations")
    for field in ("live_steps", "solver_calls", "all_actions_sha256", "module_inputs"):
        check(a["trace"][field] == b["trace"][field], "Different "+field)
    if a["mode"] == "identity":
        check(a["trace"]["identity_latents"] == b["trace"]["identity_latents"], "Changed visual encodings")
    check(a["episode_successes"] == b["episode_successes"] and a["successes"] == b["successes"],
          "Different outcomes")
    return dict(same_episodes=len(a["starts"]), primitive_commands=sum(a["trace"]["live_steps"]),
                success=a["successes"], actions=digest(u), stops=a["trace"]["live_steps"])


def audit(e1_lock: str, signed_lock: str) -> dict:
    # Refuse to open outcomes on either side until the entire paired experiment exists.
    a, b = run.panel.selection(BASE, e1_lock), run.panel.selection(SIGNED, signed_lock)
    spec = run.panel.validate_lock(a)
    names = run.panel.filenames(spec)
    d = b["design"]
    signed = {run.filename(d, *item) for item in product(d["weights"], d["draws"], d["arms"])}
    check(d["group"] == "published" and d == run.setup("published")[0] and
          len(names) == 288 and len(signed) == 144, "Unexpected locked design")
    for folder, expected in ((BASE, names), (SIGNED, signed)):
        check({f.name for f in folder.glob("official-*.json")} == set(expected)
              and (folder/"summary.json").is_file(), "Incomplete official comparison")
    summary, replay = read(BASE/"summary.json"), read(SIGNED/"summary.json")
    check(summary["full_released_design"] and summary["n_cells"] == 288 and
          replay["selection"] == signed_lock and len(replay["records"]) == 900 and
          replay["inputs"] == {k: run.e1.sha256_file(SIGNED/k) for k in sorted(signed)}, "Unverified receipts")
    results = {}
    for w, draw, mode in product(TRAIN, EVAL, run.COMMON):
        name = run.filename(d, w, draw, mode)
        run.panel.bind_cell(BASE, name, e1_lock)
        first = read(BASE/name)
        run.panel.validate_row(a, first, names[name])
        second = run.validate(SIGNED, signed_lock, d, w, draw, mode)
        results[name] = dict(original=run.e1.sha256_file(BASE/name), repeated=replay["inputs"][name],
                             **compare(first, second))
    return dict(code=run.e1.sha256_file(Path(__file__)), e1=e1_lock, comparison=signed_lock, rows=results,
                n_unique_weight_draw_slots=900, repetitions_per_slot=2,
                summaries=[run.e1.sha256_file(f/"summary.json") for f in (BASE, SIGNED)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1", required=True)
    parser.add_argument("--signed", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = audit(args.e1, args.signed)
    frames.save(SIGNED/"shared_baselines.json", result, args.verify)
    print("Checked paired baselines", len(result["rows"]))
