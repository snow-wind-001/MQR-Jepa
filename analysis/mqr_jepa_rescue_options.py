"""Independently reconstruct and execute paired interventions, support first."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_actor_control as physics
from analysis.mqr_jepa_intact_audit import TRAIN, check, check_cell, digest, executed, paired, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_rescue_options as menu
from experiments.mqr_jepa_rescue_options import enc, frames, options

SUPPORT = menu.OUT/"support.json"
SUBMITTED = menu.OUT/"submitted.json"
OUTCOMES = menu.OUT/"outcomes.json"


def check_menu(data: dict, m: dict, w: np.ndarray, plans: dict) -> float:
    """Reconstruct bounded physical commands independently in per-method order."""
    scaler = np.asarray(m["scaler"])
    old = data["commands"][100:]
    base = inverse_transform(old, scaler)
    goal = data["goal"][100:].astype(float)
    signal = (goal-data["path"][100:, -1])@w
    total = np.sum(base.astype(float), axis=1)
    fixed = (goal-data["start"][100:])@w-total
    limit = np.sqrt(np.dot(scaler[1], scaler[1])/2.)
    worst = 0.
    for j, (length, delta) in enumerate(((25, 0.*signal), (5, signal), (15, signal), (25, signal),
            (15, 2*signal), (25, 2*signal), (15, fixed), (15, -.5*total), (15, -signal))):
        inc = delta/length
        norm = np.hypot(*inc.T)
        saturated = norm > limit
        check(np.array_equal(plans["capped"][j], saturated)
              and np.allclose(plans["requested"][j], delta, rtol=0., atol=1.e-11), "Wrong requested dose")
        inc[saturated] *= (limit/norm[saturated])[:, None]
        want = base.copy()
        want[:, -length:] = base[:, -length:].astype(float)+inc[:, None]
        blocks = old.reshape(want.shape).copy()
        code = (want-scaler[0]).astype("f4")
        code = (code/scaler[1]).astype("f4")
        blocks[want != base] = code[want != base]
        issued = inverse_transform(blocks.reshape(old.shape), scaler)
        err = float(np.max(np.abs(issued-plans["physical"][j])))
        worst = max(worst, err)
        check(err == 0. and np.array_equal(issued[:, :-length], base[:, :-length])
              and plans["roundtrip"][j] == float(np.abs(issued-want).max()), "Incorrect physical option")
    return worst


def cell(key: str, fit: str, m: dict, submitted: dict, pool: ProcessPoolExecutor) -> tuple:
    stored = submitted["panels"][fit][key]
    p = menu.load(fit, key, stored["arrays"])
    weight = m["weight"]
    head = submitted["heads"][str(weight)][fit]
    data = enc.load(key, m)
    err = check_menu(data, m, np.asarray(head["coefficients"]), p)
    folder = frames.DEV/frames.PANELS[m["panel"]][0]
    ref, same = (read(folder/f"{key}-{name}.json") for name in ("direct", "identity"))
    check_cell(ref)
    check_cell(same)
    paired(ref, same)
    check(ref["split"] == "dev" and ref["actuator"] == "nominal" and ref["task"] == "pusht"
          and m["draw"] == ref["eval_seed"] and weight == ref["train_seed"]
          and p["slots"].tolist() == ref["trace"]["solver_calls"][1]["slots"]
          and (fit != "split" or key not in head["keys"]), "Wrong panel or leaked readout")
    sent = executed(ref)
    states = physics.initial_states(ref, enc.HOME)
    rows, args = [], []
    for i, (source, start) in enumerate(ref["starts"]):
        stop, ok = ref["trace"]["live_steps"][i], bool(ref["episode_successes"][i])
        rows.append(dict(panel=m["panel"], source=source, start=start, draw=m["draw"], weight=weight,
                         slot=i, direct=ok, steps=stop))
        if stop <= 25:
            check(ok, "Premature failure")
            continue
        j = len(args)
        actions = p["physical"][:, j]
        check(p["slots"][j] == i and np.array_equal(sent[:25, i], p["prefix"][j])
              and np.array_equal(sent[25:stop, i], actions[0, :stop-25]), "Direct control mismatch")
        args.append((states[i], m["draw"]+i, sent[:25, i], actions, ok, stop, options.ARMS, 26))
    check(len(rows) == 100 and len(args) == stored["replanned"], "Missing start")
    for i, result in zip(p["slots"], pool.map(physics.evaluate, args), strict=True):
        for name, tail in zip(options.ARMS, options.TAILS, strict=True):
            t = result[name]["first_change"]
            check(t is None or t >= 51-tail, "Changed prefix")
        rows[i]["results"] = result
    return rows, err


def opportunity(rows: list[dict]) -> dict:
    scores = np.asarray([[r["results"][m]["success"] if r["steps"] > 25 else r["direct"]
                         for m in options.OPTIONS] for r in rows], dtype=int)
    counts = scores.sum(0)
    top = scores.max(1)
    return dict(fixed=counts.tolist(), best_fixed=int(counts.max()), hindsight=int(top.sum()),
                disagreement=int(np.ptp(scores, axis=1).sum()), sources_with_disagreement=len({r["source"]
                for r, d in zip(rows, np.ptp(scores, axis=1), strict=True) if d}),
                gap=int(top.sum()-counts.max()), extra_vs_15=int(top.sum()-counts[2]))


def run(stage: str, workers: int, verify: bool) -> None:
    setup = {p.name: e1.sha256_file(p) for p in (Path(__file__), Path(physics.__file__),
             ROOT/"analysis/mqr_jepa_intact_recovery.py", menu.OUTPUT)}
    info = read(menu.OUTPUT)
    meta, heads = menu.inputs()
    check(info["code"] == menu.versions() and info["heads"] == {str(k): v for k, v in heads.items()}
          and info["arms"] == list(options.ARMS), "Different intervention submission")
    source = stage == "support"
    if not source:
        from experiments import mqr_jepa_rescue_selector as selector
        submission = read(SUBMITTED)
        check(submission["code"] == selector.versions() and submission["frozen"]
              and read(SUPPORT)["code"] == setup, "Selections incomplete or changed")
        setup["selection"] = e1.sha256_file(SUBMITTED)
    reports = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for fit, panels in info["panels"].items():
            records, errors = {}, []
            keys = [k for k in panels if (meta[k]["panel"] == "source") == source]
            if not source:
                check(set(keys) == set(submission["results"][fit]["evaluation"]), "Missing frozen choices")
            for key in sorted(keys):
                records[key], err = cell(key, fit, meta[key], info, pool)
                errors.append(err)
                print("Replayed physical", stage, fit, key, flush=True)
            summary = {}
            for name in (("source",) if source else ("validation", "replication")):
                items = [r for rows in records.values() for r in rows if r["panel"] == name]
                check(len(items) == (900 if fit == "split" and source else 1800)
                      and {r["weight"] for r in items} == set(TRAIN), "Missing origins")
                summary[name] = dict(options=physics.compare(items, options.ARMS),
                                     opportunity=opportunity(items),
                                     by_weight={str(w): opportunity([r for r in items if r["weight"] == w])
                                                for w in TRAIN})
            reports[fit] = dict(records=records, summary=summary, command_error=max(errors))
    frames.save(SUPPORT if source else OUTCOMES, dict(code=setup, stage=stage, fits=reports), verify)
    print("Checked physical", stage, sum(len(r["records"]) for r in reports.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("support", "evaluation"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    check(1 <= args.workers <= 8, "Choose one to eight physics workers")
    run(args.stage, args.workers, args.verify)
