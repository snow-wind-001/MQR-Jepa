"""Reconstruct the actuator physics, control effects and time of first causal use of every added level."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_lattice_reference as ref
from analysis import mqr_jepa_motor_execution as previous
from analysis.mqr_jepa_intact_audit import check, digest
from experiments import mqr_jepa_lattice_execution as run

study, sensor, source = run.study, previous.sensor, run.source
ARMS, METHODS = study.ARMS, run.METHODS
BASE, ALT, LATE, DROP = map(METHODS.index, ("lattice", "limited", "late", "drop_level"))
LAST = METHODS.index("last")


def validate(selected, info: dict, key: str, channel: str, draw: int, visible: dict,
             choices: list, data: dict, pool) -> dict:
    """Convolve all 50 requests in the evaluator, then check stepping and rendering independently."""
    x, goal, states, prior = sensor.test.replay.reconstruct(selected, info["starts"])
    entry = info["channels"][channel]
    live = source.fit.retrieve(source.CACHE / "native" / key / channel / "live.npz", entry["live"])
    i, index, paths = (data[k] for k in ("index", "lookup", "trajectory"))
    stops, hit, sent = (data[k] for k in ("stops", "success", "sent"))
    slots = visible["slots"]
    n = len(i)
    check(np.array_equal(slots, live["slots"]) and np.array_equal(visible["prior"], prior[:, -1])
          and digest(x) == entry["calls"][0]["rgb"] and digest(goal) == entry["calls"][0]["goal"],
          "Changed initial observations")
    check(paths.shape == (n, 52, 10) and paths.dtype == np.float64 and sent.shape == (n, 50, 2)
          and sent.dtype == np.float32 and hit.dtype == np.bool_ and hit.shape == stops.shape == (n,)
          and np.issubdtype(stops.dtype, np.integer) and ((stops >= 1) & (stops <= 50)).all()
          and (hit | (stops == 50)).all() and index.shape == (len(choices), len(ARMS), 100)
          and np.array_equal(np.unique(index), np.arange(n)) and np.all(i[index] == np.arange(100))
          and np.array_equal(paths[:, :27], live["prefix"].transpose(1, 0, 2)[i]), "Changed prefix or stops")
    unique = {}
    for s, submitted in enumerate(choices):
        check(np.array_equal(submitted["slots"], slots), "Different survivors")
        for j, arm in enumerate(ARMS):
            pos = index[s, j]
            given = np.zeros((100, 50, 2), dtype=np.float32)
            given[:, :25] = visible["first"]
            given[slots, 25:] = submitted[arm]
            physical = sensor.response(given, channel)
            actual = physical.copy()
            actual[np.arange(50) >= stops[pos, None]] = 0.
            check(np.array_equal(actual, sent[pos]) and np.array_equal(slots, np.flatnonzero(stops[pos] > 25)),
                  "Changed commands, survivors or padding")
            for row, uid in enumerate(pos):
                signature = (row, physical[row].tobytes())
                check(unique.setdefault(signature, int(uid)) == uid, "Wrong sharing of physical paths")
            if arm in ("direct", "late"):
                columns = dict(stops=stops[pos], success=hit[pos], plan=physical[slots, 25:], sent=actual,
                               final=paths[pos, -1])
                check({k: digest(v) for k, v in columns.items()} == entry["arms"][arm], "Changed reference")
    check(len(unique) == n, "Distinct requests sharing execution")
    selected = set(index[0, ARMS.index("direct")][slots])
    tasks = [(states[row], draw+int(row), sent[pos, :stops[pos]], hit[pos], paths[pos], pos in selected)
             for pos, row in enumerate(i)]
    images = list(pool.map(previous.replay, tasks, chunksize=5))
    check(sum(im is not None for im in images) == len(slots), "Wrong number of observations")
    if len(slots):
        rgb = np.stack([images[pos] for pos in index[0, ARMS.index("direct")][slots]])
        call = entry["calls"][1]
        check(digest(rgb) == call["rgb"] and digest(goal[slots]) == call["goal"]
              and digest(visible["first"][slots, -5:]) == call["issued"], "Changed replan inputs")
    return dict(unique=n, actions=int(stops.sum()), resets=len(states), survivors=len(slots))


def align(current: dict, older: dict, stream: int, arrays: dict, old_arrays: dict) -> tuple:
    """Join prior experiments by identical reset and path. Old results never enter submit()."""
    a, b = current["lookup"][stream], older["lookup"][stream]
    check(np.array_equal(arrays["slots"], old_arrays["slots"]), "Foreign baseline")
    for name in ("direct", "late"):
        first, second = a[ARMS.index(name)], b[previous.METHODS.index(name)]
        check(np.array_equal(arrays[name], old_arrays[name]) and all(
            np.array_equal(current[k][first], older[k][second])
            for k in ("stops", "sent", "trajectory", "success", "index")), "Different native trajectory")
    take = b[[previous.METHODS.index(k) for k in run.REFERENCE]]
    all_arrays = dict(arrays, **{"old_"+k: old_arrays[k] for k in run.REFERENCE})
    values = [np.concatenate((current[k][a], older[k][take]), axis=0) for k in ("sent", "stops", "success")]
    return (*values, all_arrays)


def fresh() -> dict:
    return dict(levels={}, heads={}, used={}, sleep={}, known=set(), history_use={})


def timed(events: list, stage: int, context: dict, channel: str, ids: np.ndarray, won: np.ndarray,
          both: np.ndarray, x: np.ndarray, valid: np.ndarray) -> tuple:
    """Track an allocation separately from effects of reading its last coordinate, with fixed routing."""
    levels, heads = context["levels"], context["heads"]
    active_rows = np.repeat([e["active"] for e in events], 25)
    held = (ids > 0) & (active_rows != ids)
    changed = both[DROP]
    hit = won[BASE]-won[DROP]
    report = dict(temporary=0, has_ports=0, stable=0, dormant=int(held.sum()), reused=0,
                  uses_history=0, vs_late=0)
    revisit = {"short": np.zeros(len(ids), bool), "history": np.zeros(len(ids), bool)}
    effective_reuse = np.zeros(len(ids), bool)
    batches = []
    for j, e in enumerate(events):
        t = 4*stage+j
        part = slice(25*j, 25*(j+1))
        routed = ids[part]
        available = set(e["stable"] + e["pending"])
        check(available == context["known"] and set(routed) <= {0, *available}
              and e["active"] in {0, *available} and len(levels) == len(e["poles"]), "Stale route")
        for v in e["pending"]:
            report["temporary"] += int((routed == v).sum())
        for v in e["stable"]:
            mask = routed == v
            report["stable"] += int(mask.sum())
            if v != e["active"] and not mask.any():
                context["sleep"][v, channel] = t
        for v in sorted(available):
            d = heads[v]["depth"]
            mask = routed == v
            if v in e["stable"]:
                if v != e["active"]:
                    dormant = max((when for (k, c), when in context["sleep"].items()
                                   if k == v and c != channel), default=-1)
                    if dormant > context["used"].get((v, channel), t):
                        revisit["history" if d else "short"][part] |= mask & both[ALT, part]
                        if dormant > context["history_use"].get((v, channel), t):
                            effective_reuse[part] |= mask & both[ALT, part] & both[LAST, part]
                if (mask & both[LATE, part]).any():
                    context["used"][v, channel] = t
                if d and heads[v]["index"] and (mask & both[LATE, part] & both[LAST, part]).any():
                    context["history_use"][v, channel] = t
            if not d:
                continue
            level = levels[d]
            check(t >= level["created"]+2 and heads[v]["fit"] >= level["created"]+1,
                  "Used a level before observing it")
            report["has_ports"] += int(mask.sum())
            report["vs_late"] += int((mask & both[LATE, part]).sum())
            report["uses_history"] += int((mask & both[LAST, part]).sum())
            check(heads[v]["index"] or not (mask & both[LAST, part]).any(), "Zero-pole history effect")
            if v == e["active"]:
                h = heads[v]
                full = ref.Head(h["index"], d, np.array(h["gain"]))
                short = full._replace(depth=d-1)
                poles = tuple(e["poles"])
                delta = ref.predict(x[part], full, "lattice", poles)-ref.predict(x[part], short, "lattice", poles)
                effective = np.linalg.norm(delta, axis=1) > 1.e-7
                if (effective & valid[part]).any():
                    level.setdefault("first_visible_prediction", t)
                level["visible_predictions"] += int((effective & valid[part]).sum())
            effect = mask & changed[part]
            if effect.any():
                level.setdefault("first_sent", t)
            if (hit[part][effect] != 0).any():
                level.setdefault("first_flip", t)
            for k, n in previous.tally(hit[part][mask], changed[part][mask]).items():
                level[k] += n
        if "admit" in e:
            heads[e["admit"]]["admitted"] = t
        if "evict" in e:
            heads[e["evict"]]["evicted"] = t
        if "fit" in e and e["fit"][1]:
            levels[e["fit"][1]].setdefault("first_fitted", t)
        if "temporary" in e and e["temporary"] and e["temporary"] != e["pending"]:
            v, = e["temporary"]
            a, d, gain = e["fit"]
            check(v not in heads and d == len(levels), "Head version collision or future memory")
            heads[v] = dict(fit=t, depth=d, index=a, gain=gain)
            if d:
                levels[d].setdefault("first_candidate", t)
        if "appended" in e:
            levels[len(levels)+1] = dict(created=t, pole=e["appended"], visible_predictions=0, saved=0,
                                        lost=0, net=0, changed=0)
        context["known"] = set(e["versions"]+e["temporary"])
        batches.append(dict(step=t, active=e["active"], selected=[int(k) for k in routed],
                            chosen_depth=[heads[k]["depth"] if k else -1 for k in routed]))
    report["reused"] = int(sum(m.sum() for m in revisit.values()))
    scores = {k: previous.tally((won[BASE]-won[ALT])[m], both[ALT][m]) for k, m in revisit.items()}
    for name, arm in (("effective_vs_last", LAST), ("effective_vs_limited", ALT)):
        scores[name] = previous.tally((won[BASE]-won[arm])[effective_reuse], both[arm][effective_reuse])
    return report, scores, batches


def outcomes(record: tuple, events: dict, visible: dict, unit: float, channel: str, stage: int, state: dict) -> dict:
    sent, stops, success, arrays = record
    slots = visible["slots"]
    common = np.minimum(stops[BASE], stops)
    win = success.astype(int)
    change = previous.differing(sent, sent[BASE], common)
    commands = np.zeros_like(sent[:, :, :25])
    commands[:, slots] = np.stack([arrays[k] for k in METHODS])
    issued = previous.differing(commands, commands[BASE], np.maximum(common-25, 0))
    check(not (change & ~issued).any(), "Unexplained actuator difference")
    route = np.zeros(100, np.int64)
    route[slots] = arrays["route_lattice"]
    valid = np.zeros(100, bool)
    valid[slots] = visible["valid"]
    selection, revisit, batches = timed(events["lattice"], stage, state, channel, route, win, issued & change,
                                       visible["first"].astype(float)/unit, valid)
    result = dict(channel=channel, n=100, early=100-len(slots), live=len(slots), valid=int(valid.sum()),
                  selection=selection, revisit=revisit, batches=batches, arms={}, prediction={}, usage={})
    for i, arm in enumerate(METHODS):
        diff = win[BASE]-win[i]
        result["arms"][arm] = dict(won=int(win[i].sum()), steps=int(stops[i].sum()), issued=int(issued[i].sum()),
            **previous.tally(diff, change[i]))
    for name, log in events.items():
        err = arrays["pred_"+name][valid] - visible["delta"][visible["valid"]].astype(float)
        sse = (err**2).sum(1)
        scaled = sse / (unit * 17.79997728263376)**2
        result["prediction"][name] = dict(sse=float(sse.sum()), scaled=float(scaled.sum()),
                                           clipped=float(np.minimum(25., scaled).sum()))
        result["usage"][name] = dict(history=sum(e["history_bytes"] for e in log), batches=len(log),
            tables=sum(e["table_bytes"] for e in log), stable=sum(56*len(e["stable"]) for e in log),
            temporary=sum(56*len(e["pending"]) for e in log), entries=sum("admit" in e for e in log),
            appends=sum("appended" in e for e in log), switches=sum(e["active"] != e["next"] for e in log),
            replacements=sum("evict" in e for e in log))
    return result


def summarize(rows: list) -> dict:
    check(len(rows) == 6 and sum(r["n"] for r in rows) == 600, "Incomplete transfer stream")

    def combine(items):
        return {k: sum(v[k] for v in items) for k in items[0]}

    result = {k: sum(r[k] for r in rows) for k in ("n", "live", "valid", "early")}
    for k in ("arms", "prediction", "usage", "revisit"):
        result[k] = {name: combine([r[k][name] for r in rows]) for name in rows[0][k]}
    result["selection"] = combine([r["selection"] for r in rows])
    return result


def complete(spec: dict, signed: dict, groups: dict, commits: dict, old: dict, baseline: dict) -> dict:
    table = {}
    reference = study.prior.verified(run.prior.OUT / "outcomes.json")
    for label, sequence in spec["streams"].items():
        stages, context = [], fresh()
        for t, (key, channel) in enumerate(sequence):
            stream = groups[key, channel].index((label, t))
            case = key+"-"+channel
            record = source.fit.retrieve(run.CACHE / "native" / (case+".npz"), commits["records"][case])
            prior = source.fit.retrieve(run.prior.CACHE / "native" / (case+".npz"), baseline["records"][case])
            arrays, log = run.retrieve(signed, label, t)
            old_arrays = run.prior.plans(old, label, t)[0]
            visible, unit = study.prior.load(spec, key, channel)
            merged = align(record, prior, stream, arrays, old_arrays)
            stage = outcomes(merged, log, visible, unit, channel, t, context)
            prev = reference["streams"][label]["stages"][t]
            for k in run.REFERENCE:
                check(prev["arms"][k]["won"] == stage["arms"]["old_"+k]["won"], "Misaligned prior result")
            stages.append(stage)
        summary = summarize(stages)
        check(all(sum(e[k] for e in context["levels"].values()) == summary["arms"]["drop_level"][k]
                  for k in ("saved", "lost", "changed")), "Unexplained history effect")
        table[label] = dict(stages=stages, summary=summary, levels={str(k):v for k, v in context["levels"].items()},
                            heads={str(k):v for k, v in context["heads"].items()})
    paired = {}
    for panel in study.prior.MIXED:
        for policy in ("mixed", "A", "B", "C", "D"):
            summaries = [table[f"{panel}-s{w}-{policy}"]["summary"] for w in (0, 42, 3072)]
            paired[f"{panel}-{policy}"] = {k: previous.weights([r["arms"][k] for r in summaries], "net")
                                           for k in METHODS}
    return dict(streams=table, comparisons=paired)


if __name__ == "__main__":
    run.evaluate(study.source.options(), sys.modules[__name__])
