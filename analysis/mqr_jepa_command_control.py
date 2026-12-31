"""Independently replay each control decision, actuator prefix and first successful transition."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motion_control as reference
from analysis.mqr_jepa_intact_audit import check, digest
from experiments import mqr_jepa_command_control as run

replay, train = reference.replay, run.train
study = run.study


class Controller:
    """The independent route calls neither get_action nor the injection hook."""
    projection = None

    def __init__(self, name: str, net):
        self.name = name
        self.net = net
        self.gaps = []

    def plan(self, model, start, goal, previous, method):
        view = study.bound(self.net, self.name, previous)
        result = view.plan(model, start, goal, previous, method=method)
        first = model.intent_actor.action_mean(start, model.goal_intent(start, goal, 5),
                                               model.action_encoder(previous[:, None])[:, -1])
        check(torch.equal(first, result.actions[:, 0]), "Actor history changed")
        if self.name == "frozen":
            original = train.old.original_roll(model, start, result.actions)
            check(torch.equal(result.prediction, original), "Original plan drifted")
            gap = {}
        else:
            gap = study.checked.validate(model, self.net, start, result.actions, previous,
                                         result.prediction, study.EXTRA.get(self.name), method)
        self.gaps.append(gap)
        return result


def records(arms: dict, errors: dict, meta: dict, starts: list) -> list:
    check(set(arms) == set(run.ARMS) == set(errors), "Missing a registered method")
    rows = [dict(weight=meta["weight"], draw=meta["draw"], slot=i, source=s, start=t, arms={})
            for i,(s,t) in enumerate(starts)]
    for name, item in arms.items():
        first, peak, rms = replay.difference(item, arms["frozen"])
        when, magnitude, _ = replay.difference(item, arms["ring"])
        check(np.all((first == 0) | (first > 5)) and np.all((when == 0) | (when > 5)),
              "First action changed")
        for i,row in enumerate(rows):
            steps = int(item["stops"][i])
            row["arms"][name] = dict(stop=steps, success=int(item["success"][i]), first=int(first[i]),
                peak=float(peak[i]), rms=float(rms[i]), first_to_primary=int(when[i]),
                peak_to_primary=float(magnitude[i]), issued=digest(item["sent"][i, :steps]),
                final_error=errors[name][i].tolist())
    return rows


def verify(archive, key: str, meta: dict, model, nets: dict, scaler, processor, pool,
           args, cache: Path, history: dict, cell: dict) -> tuple:
    origin = run.old.physical.baseline(key, meta)
    starts = origin["starts"]
    check(cell["origins"] == starts and len(starts) == 100 and set(cell["arms"]) == set(run.ARMS)
          and np.array_equal(cell["scale"], np.stack((scaler.mean_, scaler.scale_))), "Unmatched records")
    source = replay.reconstruct(run.restriction.selected(archive, starts), starts)
    traces, errors, details = {}, {}, {}
    for name in run.ARMS:
        entry = cell["arms"][name]
        live = traces[name] = run.fit.retrieve(cache/key/(name+".npz"), entry["arrays"])
        run.previous(history, key, cell, name, args.pilot)
        run.validate(name, traces, cell["arms"])
        if name == "frozen":
            run.old.physical.check_baseline(origin, entry["receipt"], live)
        agent = Controller(name, nets[study.reader(name)])
        errors[name] = replay.replay(model, agent, run.variant(name), source, entry["receipt"],
                                     live, processor, scaler, meta["draw"], pool)
        check(len(agent.gaps) == 1+bool(len(live["slots"])), "Unverified second plan")
        details[name] = agent.gaps
        print("Rebuilt live primed control", key, name, flush=True)
    return records(traces, errors, meta, starts), details


def score(rows: list) -> dict:
    """Three weights share sources. Never count independent episodes after termination."""
    rows = sorted(rows, key=lambda x:(x["weight"], x["draw"], x["slot"]))
    check(len(rows) == 1800 and all(set(r["arms"]) == set(run.ARMS) for r in rows), "Incomplete data")
    success = {name:np.array([r["arms"][name]["success"] for r in rows]).reshape(3, 600)
               for name in run.ARMS}
    groups, contrasts = {}, {}
    for name, hits in success.items():
        group = replay.paired(rows, name, "frozen")
        entry = [r["arms"][name] for r in rows]
        group["prefix"] = sum(x["stop"] <= 25 for x in entry)
        group["steps"] = sum(x["stop"] for x in entry)
        groups[name] = group
        d = success["ring"] - hits
        reverse = replay.paired(rows, name, "ring")
        signs = reference.flips(d.sum(0).tolist())
        check(signs["net"] == int(d.sum()) == reverse["harmed"]-reverse["rescued"],
              "Different paired outcomes")
        first, peak = (np.array([x[k] for x in entry]).reshape(3, 600)
                       for k in ("first_to_primary", "peak_to_primary"))
        contrasts[name] = dict(rescued=reverse["harmed"], lost=reverse["rescued"], net=signs["net"],
                               signs=signs, weights=d.sum(1).tolist(), changed=reverse["changed"],
                               action_sensitivity=reference.flips_by_action(d, first, peak),
                               contrast=replay.contrast(d, seed=612037))
    return dict(groups=groups, primary_minus=contrasts)


def complete(panels: dict) -> dict:
    check(set(panels) == set(run.PANELS) and
          len({r["source"] for rows in panels.values() for r in rows}) == 1200, "Overlapping source panels")
    report = {k:score(v) for k,v in panels.items()}
    family = {panel+"/"+arm:report[panel]["primary_minus"][arm]["signs"]["p"]
              for panel in run.PANELS for arm in study.METHODS}
    check(len(family) == 14 and "ring" not in study.METHODS, "Missing planned contrast")
    return dict(summary=report, holm=reference.paired.holm(family))


def audit(args) -> None:
    cells, table = run.execute(args, verify)
    root, _ = run.paths(args.pilot)
    result = dict(input=run.sha(root/"receipts.json"), checks={k:v[1] for k,v in cells.items()})
    if not args.pilot:
        panels = {p:[] for p in run.PANELS}
        for key,(rows, _) in cells.items():
            panels[table[key]["panel"]].extend(rows)
        result.update(records=panels, **complete(panels))
    train.rgb.seal(root/"outcomes.json", result, args.verify)
    print("Verified own-history control replays", len(cells), len(run.ARMS), flush=True)


if __name__ == "__main__":
    audit(run.options())
