"""Pair SHA-bound official re-runs, separating the 36 E1 cells from 288 arm files.

The original cross-check is locked into a different experiment. The original
adapter check expects a non-null gain. Direct has no adapter, so compare its
entire trace, along with the full non-timing E1 record.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_published_pairing as original
from analysis.mqr_jepa_intact_audit import TRAIN, EVAL, check, digest, executed, read
from experiments.mqr_jepa_intact_eval import sha256_file
from experiments.mqr_jepa_pusht_arrivals import save


def check_primary(summary: dict, names: dict, folder: Path) -> None:
    """Validate all 4 x 3 x 3 cells, each with the same 8 registered arm files."""
    cells = {v[:3] for v in names.values()}
    arms = {v[3] for v in names.values()}
    check(len(names) == 288 and len(arms) == 8 and len(cells) == 36
          and cells == set(product(("tworoom", "pusht", "reacher", "cube"), TRAIN, EVAL))
          and set(names.values()) == {(*k, m) for k in cells for m in arms},
          "Missing E1 task, weight, draw or arm")
    check(summary["full_released_design"] and summary["n_cells"] == len(cells)
          and summary["n_eval"] == 100 and summary["split"] == "official"
          and {p.name for p in folder.glob("official-*.json")} == set(names)
          and summary["file_sha256"] == {k: sha256_file(folder/k) for k in names},
          "Unverified E1 cells, files or signatures")


def shared(first: dict, second: dict) -> dict:
    """Compare a repeated Direct run without treating it as an adapter."""
    if first["mode"] == "identity":
        check(first["paired_reset"] == second["paired_reset"], "Different reset")
        return original.compare(first, second)
    timing = {"eval_seconds", "rollout_started_ns", "rollout_finished_ns", "solver_timing"}
    check(first["mode"] == second["mode"] == "direct" and first["adapter"] is None
          and second["adapter"] is None, "Expected unmodified Direct")
    for field in first.keys() - timing:
        check(field in second and first[field] == second[field], "Direct mismatch in "+field)
    return dict(same_episodes=len(first["starts"]), primitive_commands=sum(first["trace"]["live_steps"]),
                success=first["successes"], actions=digest(executed(first)), stops=first["trace"]["live_steps"])


def signed(e1_lock: str, signed_lock: str) -> dict:
    """Recheck every input signature, then require 18 bitwise baseline matches."""
    run = original.run
    base, matched = original.BASE, original.SIGNED
    a, b = run.panel.selection(base, e1_lock), run.panel.selection(matched, signed_lock)
    names = run.panel.filenames(run.panel.validate_lock(a))
    d = b["design"]
    other = {run.filename(d, *item) for item in product(d["weights"], d["draws"], d["arms"])}
    check(d["group"] == "published" and d == run.setup("published")[0] and len(other) == 144
          and {f.name for f in matched.glob("official-*.json")} == other, "Unexpected signed design")
    check_primary(read(base/"summary.json"), names, base)
    replay = read(matched/"summary.json")
    check(replay["selection"] == signed_lock and len(replay["records"]) == 900 and
          replay["inputs"] == {k: sha256_file(matched/k) for k in other}, "Unverified signed receipts")
    results = {}
    for w, draw, mode in product(TRAIN, EVAL, run.COMMON):
        name = run.filename(d, w, draw, mode)
        run.panel.bind_cell(base, name, e1_lock)
        first = read(base/name)
        run.panel.validate_row(a, first, names[name])
        second = run.validate(matched, signed_lock, d, w, draw, mode)
        results[name] = dict(original=sha256_file(base/name), repeated=replay["inputs"][name],
                             **shared(first, second))
    check(len(results) == 18, "Missing shared baseline")
    return dict(code=sha256_file(Path(__file__)), comparator=sha256_file(Path(original.__file__)),
                e1=e1_lock, comparison=signed_lock, rows=results, n_unique_weight_draw_slots=900,
                repetitions_per_slot=2, summaries=[sha256_file(f/"summary.json") for f in (base, matched)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1", required=True)
    parser.add_argument("--signed", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = signed(args.e1, args.signed)
    save(original.SIGNED/"shared_baselines.json", result, args.verify)
    print("Checked paired baselines", len(result["rows"]))
