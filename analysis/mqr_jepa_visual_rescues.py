"""Upper bound from selecting among the measured development actions after the fact."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_audit as raw
from analysis.mqr_jepa_intact_audit import check, read
from analysis import mqr_jepa_intact_progress as progress
from analysis import mqr_jepa_intact_temporal as temporal
from analysis.mqr_jepa_intact_features import unpack
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json
from experiments.mqr_jepa_intact_reset import validate

WORK = ROOT/"analysis/results/mqr_jepa_v4/route_a/e1_development"
CASES = {"selection": "pusht-progress-six", "temporal": "pusht-temporal"}
COMMON = ("progress_ring", "progress_swap", "progress_sum")


def counts(rows: list[dict], modes: tuple) -> dict:
    """Count union and exclusive rescues among complete, observable paired outcomes."""
    rescue, harm, alone = Counter(), Counter(), Counter()
    for item in rows:
        check(set(modes) <= set(item["y"]), "Incomplete measured actions")
        gains = [m for m in modes if not item["direct"] and item["y"][m]]
        losses = [m for m in modes if item["direct"] and not item["y"][m]]
        rescue.update(gains)
        harm.update(losses)
        if len(gains) == 1:
            alone.update(gains)
    def predicate(r, gain):
        return (r["direct"] == (not gain)) and any(r["y"][m] == gain for m in modes)
    improve = [r for r in rows if predicate(r, True)]
    lose = [r for r in rows if predicate(r, False)]
    return dict(n=len(rows), sources=len({r["source"] for r in rows}),
                direct=sum(r["direct"] for r in rows), failed=sum(1-r["direct"] for r in rows),
                any_rescue=len(improve), any_harm=len(lose),
                source_any_rescue=len({r["source"] for r in improve}), source_any_harm=len({r["source"] for r in lose}),
                per_arm={m:dict(rescued=rescue[m], harmed=harm[m], unique_rescue=alone[m]) for m in modes})


def aggregate(rows: list[dict], modes: tuple) -> dict:
    active = [d for d in rows if d["gate"]]
    closed = [d for d in rows if d["live"] and not d["gate"]]
    rest = [d for d in rows if not d["live"]]
    check(all(r["direct"] for r in rest) and all(r["live"] for r in active), "Invalid intervention boundary")
    return dict(full=counts(rows, modes), active=counts(active, modes), closed=counts(closed, modes),
                early=len(rest), by_weight={str(s): counts([r for r in rows if r["weight"] == s], modes)
                                            for s in raw.TRAIN})


def observations(folder: Path, kind: str, summary: dict) -> list[dict]:
    result = []
    for p in sorted(folder.glob("dev-*-direct.json")):
        row = read(p)
        check(row["task"] == "pusht" and row["split"] == "dev" and row["n_eval"] == 100
              and row["actuator"] == "nominal" and row["eval_seed"] in (
                  progress.DRAWS if kind == "selection" else temporal.run.DRAWS), "Development only")
        prefix = p.name.removesuffix("-direct.json")
        trials = {}
        for name in ("direct", *summary["comparisons"]):
            q = folder/f"{prefix}-{name}.json"
            check(sha256_file(q) == summary["file_sha256"][q.name], "Changed result")
            trials[name] = read(q)
            validate(trials[name], row["paired_reset"])
            if name != "direct":
                raw.paired(row, trials[name])
        mask = np.array(row["trace"]["live_steps"]) > 25
        eligible = np.zeros(100, dtype=bool)
        if mask.any():
            first, second = trials["identity"]["trace"]["identity_latents"]
            x, y = unpack(first, 100)[mask], unpack(second, int(mask.sum()))
            dist = np.linalg.norm(x[:, 1]-x[:, 0], axis=-1)
            eligible[mask] = (dist > 1.e-6) & (np.linalg.norm(y[:, 1]-y[:, 0], axis=-1) > .8*dist)
            for name, trial in trials.items():
                if name not in ("direct", "identity", "progress_always"):
                    check(trial["trace"]["plans"][1]["admitted"] == eligible[mask].tolist(), "Wrong gate")
        for i, (source, step) in enumerate(row["starts"]):
            result.append(dict(source=source, start=step, slot=i, draw=row["eval_seed"], weight=row["train_seed"],
                               direct=int(row["episode_successes"][i]), live=bool(mask[i]), gate=bool(eligible[i]),
                               y={m:int(t["episode_successes"][i]) for m,t in trials.items()
                                  if m not in ("direct", "identity")}))
    check(len(result) == 1800 and len(set(r["source"] for r in result)) == 600
          and len({(r["source"], r["start"]) for r in result}) == 600
          and len({(r["source"], r["weight"]) for r in result}) == 1800, "Missing source-weight pairs")
    return result


def report(kind: str) -> dict:
    folder = WORK/CASES[kind]
    if kind == "selection":
        audit = folder/"summary.json"
        check(progress.inputs(folder, DEFAULT_HOME) == read(audit), "Unverified reference")
        summary = read(audit)
    else:
        audit = folder/"temporal_summary.json"
        check(temporal.audit(folder) == read(audit), "New panel not yet complete or verified")
        summary = read(audit)["inputs"]
    rows = observations(folder, kind, summary)
    methods = tuple(rows[0]["y"])
    matched = tuple(m for m in methods if m != "progress_always")
    group = aggregate(rows, matched)
    check(not group["closed"]["any_rescue"] and not group["closed"]["any_harm"], "Gate did not close")
    return dict(scope="posthoc_measured_actions_only", kind=kind, parent=sha256_file(audit),
                protocol=sha256_file(ROOT/"analysis/mqr_jepa_visual_action_protocol.md"),
                script=sha256_file(Path(__file__)), all_arms=aggregate(rows, methods),
                matched=group, shared_three=aggregate(rows, COMMON), records=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=CASES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = WORK/CASES[args.kind]/"measured_rescues.json"
    data = report(args.kind)
    if out.exists() or args.verify:
        check(read(out) == data, "Changed measured rescues")
    else:
        write_json(out, data)
    for label in ("shared_three", "matched", "all_arms"):
        x = data[label]
        print(label, x["full"]["any_rescue"], x["full"]["any_harm"], x["active"])


if __name__ == "__main__":
    main()
