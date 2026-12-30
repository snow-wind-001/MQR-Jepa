"""Reproduce all camera-stream decisions and test them in the original PushT physics."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_camera_replay as independent
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_intact_recovery import initial_states, simulate
from experiments import mqr_jepa_camera_memory as run

OUTPUT = run.data.OUT/"control.json"
ARMS = run.cm.ARMS


def physical_trial(item: tuple) -> dict:
    """Identical raw commands share one deterministic environment replay."""
    initial, seed, prefix, stop, plans = item
    if stop:
        check(plans is None, "Planned after stopping")
        success, t = simulate(initial, seed, prefix, np.full_like(prefix, np.nan))
        check(success and t == stop, "Wrong early stop")
        return dict(early=t, unique=1)
    comparison, unique = {}, {}
    for name, command in zip(ARMS, plans, strict=True):
        key = command.tobytes()
        if key not in unique:
            unique[key] = simulate(initial, seed, prefix, command)
        success, t = unique[key]
        check(t > 25, "Prefix did not survive to replan")
        comparison[name] = dict(success=bool(success), stop=t, issued=digest(command[:t-25]))
    for alternate in ("frozen", "bank"):
        i = ARMS.index(alternate)
        for j, name in enumerate(ARMS):
            a, b = comparison[alternate], comparison[name]
            n = min(a["stop"], b["stop"])-25
            changed = np.flatnonzero((plans[i, :n] != plans[j, :n]).any(1))
            b["vs_"+alternate] = int(26+changed[0]) if len(changed) else None
            if not len(changed):
                check((a["success"], a["stop"]) == (b["success"], b["stop"]), "Unexplained causal difference")
    return dict(early=0, results=comparison, unique=len(unique))


def revision_id(slot: dict) -> str:
    return digest(np.array([slot["angle"], *slot["appearance"]], dtype="<f8"))


def history(records: list, rows: list, state, order: str) -> None:
    """True conditions enter only this post-decision attribution stage."""
    for row in rows:
        t = row["batch"]
        env = order[t]
        row["view"] = env
        previous = [j for j in range(t) if order[j] == env]
        row["revisit"] = bool(env != "A" and previous and previous[-1] < t-1)
        if not row["revisit"] or row["early"] or not row.get("dormant"):
            continue
        uid = row["slot"]
        born = state.created[uid]
        check(1 <= born < t, "Unconfirmed lookup")
        version = row["version"]
        fit_same = (order[born-1] == order[born] == env)
        check(all(revision_id(records[j]["after"]["adaptive"]["slots"][uid]) == version
                  for j in range(born, t+1)), "Old calibration overwritten")
        last = previous[-1]
        past = [r for r in rows if born < r["batch"] <= last and order[r["batch"]] == env and
                r.get("slot") == uid and r.get("version") == version and
                r["results"]["neutral"]["vs_bank"] is not None]
        errors = sum(1 for r in rows if last < r["batch"] < t and r.get("slot") == uid)
        activated = sum(records[j]["after"]["adaptive"]["active"] == uid for j in range(last+1, t))
        used = row["results"]["clear"]["vs_bank"] is not None
        check(not used or row["results"]["neutral"]["vs_bank"] is not None, "Unexplained clearing")
        row.update(created=born, same_fit=fit_same, earlier_actions=len(past), missed_between=errors,
                   warm=bool(fit_same and past), changed=used, loose=bool(fit_same and past and used),
                   other_activations=activated, strict=bool(fit_same and past and not errors and used),
                   quiet_active=bool(fit_same and past and not errors and not activated and used))


def audit_stream(name: str, weight: int, order: str, record: dict, cells: dict, pool) -> tuple[list, dict]:
    logs = record["decisions"]
    check(len(logs) == len(order) == 12, "Missing chronological batch")
    states, rows, errors = {}, [], []
    prior = set()
    last_draw = -1
    for i, entry in enumerate(logs):
        key, tag = entry["input"], entry["name"]
        meta = cells[key]
        sources = {s for s, _ in meta["origins"]}
        check(tag == f"{name}-{i:02d}" and not sources.intersection(prior) and len(sources) == 100 and
              meta["weight"] == weight and key == meta["original"]+"-"+run.VIEWS[order[i]] and
              meta["panel"] == ("validation" if i < 6 else "replication") and
              (i == 6 or meta["draw"] > last_draw) and
              entry["before"] == (logs[i-1]["after"] if i else {}), "Input/snapshot leak")
        last_draw = meta["draw"]
        prior |= sources
        table = run.data.load(key, meta)
        plans = run.load(tag, entry["arrays"])
        scale = np.array(meta["scale"])
        if i == 0:
            heads, head_error = independent.readout(table, scale, record, name)
        errors.append(independent.audit_step(table, meta, entry, plans, heads, states, i))
        initial = initial_states({"starts": meta["origins"]}, run.data.HOME)
        prefixes = inverse_transform(table["commands"][:100], scale)
        live = {slot: j for j, slot in enumerate(table["slots"])}
        items = [(x, meta["draw"]+j, prefixes[j], meta["stops"][j],
                  plans["physical"][:, live[j]] if j in live else None) for j, x in enumerate(initial)]
        if order[i] == "A":
            archive = read(run.data.frames.DEV/run.data.frames.PANELS[meta["panel"]][0]/
                           (meta["original"]+"-identity.json"))
            check(archive["starts"] == meta["origins"], "Original reset mismatch")
        for j, result in enumerate(pool.map(physical_trial, items, chunksize=2)):
            source, step = meta["origins"][j]
            row = dict(source=source, step=step, draw=meta["draw"], batch=i, position=j, weight=weight, **result)
            if order[i] == "A":
                outcome = (True, row["early"]) if row["early"] else (
                    row["results"]["frozen"]["success"], row["results"]["frozen"]["stop"])
                check(outcome == (bool(archive["episode_successes"][j]), archive["trace"]["live_steps"][j]),
                      "Original Direct outcome mismatch")
            if i and j in live:
                pos = live[j]
                uid, ok, asleep, rgb, border = plans["routes"][0, pos].tolist()
                entry_slot = entry["before"]["adaptive"]["slots"][uid]
                check(bool(asleep) == bool(uid and uid != entry["before"]["adaptive"]["active"]),
                      "Wrong dormant decision")
                row.update(slot=uid, version=revision_id(entry_slot), angle=entry_slot["angle"],
                           accepted=bool(ok), dormant=bool(asleep), rgb=rgb, border=border)
            rows.append(row)
        print("Checked camera physics", name, i, flush=True)
    history(logs, rows, states["adaptive"], order)
    check(len(prior) == len(rows) == 1200, "Incomplete chronological stream")
    return rows, dict(head=head_error, steps=errors, created=states["adaptive"].created)


def scores(rows: list, base: str) -> dict:
    if not rows:
        return dict(count=0)
    flags = np.array([[1 if r["early"] else int(r["results"][k]["success"]) for k in ARMS] for r in rows])
    changes = flags-flags[:, ARMS.index(base), None]
    weights = np.array([r["weight"] for r in rows])
    by_weight = np.stack([changes[weights == w].sum(0) for w in TRAIN])
    flips = np.array(list(product((-1, 1), repeat=len(TRAIN))))
    p = (np.abs(flips@by_weight) >= abs(by_weight.sum(0))).mean(0)
    stats = {}
    for j, k in enumerate(ARMS):
        stats[k] = dict(success=int(flags[:, j].sum()), delta=int(changes[:, j].sum()),
                        rescue=int((changes[:, j] > 0).sum()), harm=int((changes[:, j] < 0).sum()),
                        weight_changes=by_weight[:, j].tolist(), p=float(p[j]),
                        actual=sum(not r["early"] and r["results"][k]["vs_"+base] is not None for r in rows))
    return dict(count=len(rows), live=sum(not r["early"] for r in rows), arms=stats)


def summary(rows: list) -> dict:
    check(len(rows) == 3600 and len({(r["source"], r["weight"]) for r in rows}) == 3600 and
          len({(r["source"], r["step"], r["batch"], r["draw"], r["position"]) for r in rows}) == 1200,
          "Unbalanced origins or starts")
    groups = {"all": rows, "revisit": [r for r in rows if r["revisit"]],
              "loose": [r for r in rows if r.get("loose")], "strict": [r for r in rows if r.get("strict")],
              "quiet_active": [r for r in rows if r.get("quiet_active")]}
    groups.update({env: [r for r in rows if r["view"] == env] for env in "ABC"})
    groups.update({f"batch{j}": [r for r in rows if r["batch"] == j] for j in range(12)})
    result = {s: {base: scores(group, base) for base in ("bank", "frozen")} for s, group in groups.items()}
    returns = groups["revisit"]
    result["flow"] = dict(revisit=len(returns), live=sum(not r["early"] for r in returns),
                          accepted=sum(r.get("accepted", 0) for r in returns),
                          dormant=sum(r.get("dormant", 0) for r in returns),
                          same_fit=sum(r.get("same_fit", 0) for r in returns),
                          warm=sum(r.get("warm", 0) for r in returns),
                          quiet=sum(bool(r.get("warm") and not r["missed_between"]) for r in returns),
                          loose=len(groups["loose"]), strict=len(groups["strict"]),
                          quiet_active=len(groups["quiet_active"]))
    return result


def verify(workers: int, checking: bool) -> None:
    records = read(run.OUTPUT)
    check(records["code"] == run.versions() and records["arms"] == list(ARMS) and
          records["schedules"] == run.SCHEDULES and len(records["streams"]) == 9, "Manifest changed")
    cells = read(run.data.OUTPUT)["cells"]
    results, traces, alignment = {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for schedule, order in run.SCHEDULES.items():
            full = []
            for w in TRAIN:
                name = f"{schedule}-{w}"
                rows, traces[name] = audit_stream(name, w, order, records["streams"][name], cells, pool)
                for row in rows:
                    link = (w, row["source"])
                    pairing = (row["step"], row["draw"], row["position"])
                    check(alignment.setdefault(link, pairing) == pairing, "Unpaired sequence")
                full.extend(rows)
            aggregation = summary(full)
            check(aggregation["flow"]["revisit"] == (0 if schedule == "stable" else 600), "Lost revisit")
            results[schedule] = dict(rows=full, summary=aggregation)
    hashes = {str(p.relative_to(ROOT)): run.data.e1.sha256_file(p)
              for p in (Path(__file__), Path(independent.__file__), run.OUTPUT, Path(independent.geometry.__file__))}
    run.data.frames.save(OUTPUT, dict(traces=traces, streams=results, code=hashes), checking)
    print("Checked camera control", len(results)*3600)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(1 <= args.workers <= 12, "Invalid simulation pool size")
    verify(args.workers, args.verify)
