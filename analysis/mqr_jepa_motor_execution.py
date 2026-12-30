"""Independently verify the delivery, physical state and terminal rule of each issued plan."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motor_observation as sensor
from analysis.mqr_jepa_intact_audit import check, digest
from experiments import mqr_jepa_motor_execution as run


study, source = run.study, run.source
METHODS = study.ARMS
BASE = METHODS.index("dynamic")
ALT = METHODS.index("limited")


def replay(item: tuple) -> tuple:
    """Check native first attainment and every one of the ten raw coordinates."""
    from stable_worldmodel.envs.pusht.env import PushT

    (initial, goal), seed, sent, hit, path, want_image = item
    env = PushT()

    def current():
        return (*env.agent.position, *env.agent.velocity, *env.block.position, env.block.angle,
                *env.block.velocity, env.block.angular_velocity)

    try:
        env.reset(seed=int(seed))
        actual = [current()]
        env._set_state(initial)
        env._set_goal_state(goal)
        actual.append(current())
        image = None
        for n, command in enumerate(sent, 1):
            state, _, done, trunc, _ = env.step(command)
            won, _ = sensor.test.replay.status(state["state"], goal)
            check(not trunc and won == bool(done) == (n == len(sent) and bool(hit)), "Wrong stopping time")
            actual.append(current())
            if want_image and n == 25 and not won:
                image = env.render().copy()
        check(np.array_equal(actual, path[:len(actual)]) and np.all(path[len(actual):] == path[len(actual)-1]),
              "Incorrect physical trajectory")
        return image
    finally:
        env.close()


def validate(selected, info: dict, key: str, channel: str, draw: int, visible: dict,
             choices: list, data: dict, pool) -> dict:
    """Check branch identity without calling the production deduplication or actuator."""
    x, g, states, prior = sensor.test.replay.reconstruct(selected, info["starts"])
    entry = info["channels"][channel]
    live = source.fit.retrieve(source.CACHE / "native" / key / channel / "live.npz", entry["live"])
    i, index, path = (data[k] for k in ("index", "lookup", "trajectory"))
    stop, hit, sent = (data[k] for k in ("stops", "success", "sent"))
    slots = visible["slots"]
    n = len(i)
    check(np.array_equal(slots, live["slots"]) and np.array_equal(visible["prior"], prior[:, -1])
          and digest(x) == entry["calls"][0]["rgb"] and digest(g) == entry["calls"][0]["goal"],
          "Changed initial observations")
    check(path.shape == (n, 52, 10) and path.dtype == np.float64 and sent.shape == (n, 50, 2)
          and sent.dtype == np.float32 and hit.dtype == np.bool_ and hit.shape == stop.shape == (n,)
          and np.issubdtype(stop.dtype, np.integer) and ((stop >= 1) & (stop <= 50)).all()
          and (hit | (stop == 50)).all() and index.shape == (len(choices), len(METHODS), 100)
          and np.array_equal(np.unique(index), np.arange(n)) and np.all(i[index] == np.arange(100))
          and np.array_equal(path[:, :27], live["prefix"].transpose(1, 0, 2)[i]),
          "Invalid physical branch table")
    first = visible["first"]
    witnessed = {}
    for s, submitted in enumerate(choices):
        check(np.array_equal(slots, submitted["slots"]), "Foreign survivor")
        for j, name in enumerate(METHODS):
            use = index[s, j]
            all_u = np.zeros((100, 50, 2), np.float32)
            all_u[:, :25] = first
            all_u[slots, 25:] = submitted[name]
            physical = sensor.response(all_u, channel)
            actual = physical.copy()
            actual[np.arange(50) >= stop[use, None]] = 0.
            check(np.array_equal(actual, sent[use]) and np.array_equal(slots, np.flatnonzero(stop[use] > 25)),
                  "Lost prefix, late request or terminal")
            for row, uid in enumerate(use):
                raw = (row, physical[row].tobytes())
                check(witnessed.setdefault(raw, int(uid)) == uid, "Redundant or foreign branch")
            if name in ("direct", "late"):
                required = dict(stops=stop[use], success=hit[use], plan=physical[slots, 25:], sent=sent[use],
                                final=path[use, -1])
                check({k: digest(v) for k, v in required.items()} == entry["arms"][name],
                      "Different first and second plans")
    check(len(witnessed) == n, "Inexact trajectory sharing")
    anchor = set(index[0, METHODS.index("direct")][slots])
    todo = [(states[row], draw+int(row), sent[pos, :stop[pos]], hit[pos], path[pos], pos in anchor)
            for pos, row in enumerate(i)]
    images = list(pool.map(replay, todo, chunksize=5))
    check(sum(pic is not None for pic in images) == len(slots), "Inactive observation")
    if len(slots):
        rgb = np.stack([images[pos] for pos in index[0, METHODS.index("direct")][slots]])
        call = entry["calls"][1]
        check(digest(rgb) == call["rgb"] and digest(g[slots]) == call["goal"]
              and digest(first[slots, -5:]) == call["issued"], "Incorrect second input")
    return dict(unique=n, actions=int(stop.sum()), resets=len(states), survivors=len(slots))


def tests(values: list) -> float:
    """Exact paired two-sided sign flips over the three training weights."""
    check(len(values) == 3, "Missing weight")
    perms = np.array(list(product((-1, 1), repeat=3)))
    return float((np.abs(perms @ values) >= abs(sum(values))).mean())


def differing(items: np.ndarray, other: np.ndarray, end: np.ndarray) -> np.ndarray:
    """At least one change before either trajectory has stopped, excluding padding."""
    return ((items != other).any(-1) & (np.arange(items.shape[-2]) < end[..., None])).any(-1)


def weights(rows: list, field: str) -> dict:
    values = [r[field] for r in rows]
    return dict(total=int(sum(values)), by_weight=values, p_weight=tests(values))


def used(events: list, channel: str, routed: np.ndarray, against_late: np.ndarray,
         against_limited: np.ndarray, offset: int, state: dict) -> tuple:
    """Audit-only test for version reuse after a whole dormant batch under a different channel."""
    kinds, used_on, slept = (state[k] for k in ("kinds", "use", "sleep"))
    masks = np.zeros((2, len(routed)), dtype=bool)
    for t, event in enumerate(events):
        batch = offset + t
        part = slice(25*t, 25*t+25)
        picks = routed[part]
        previous = event["versions"]
        check(sorted(previous) == [0, *sorted(kinds)] and event["active"] in previous,
              "Forgotten or unavailable routing decision")
        for version, kind in kinds.items():
            key = (version, channel)
            match = picks == version
            if event["active"] != version and not match.any():
                slept[(version, channel)] = batch
            if event["active"] != version and key in used_on:
                elsewhere = any(k == version and c != channel and when > used_on[key]
                                for (k, c), when in slept.items())
                if elsewhere:
                    masks[int(kind == "ring3"), part] |= match & against_limited[part]
        # Evaluate a whole visit against earlier visits before updating the last-use time.
        for version in kinds:
            if ((picks == version) & against_late[part]).any():
                used_on[(version, channel)] = batch
        if "evict" in event:
            del kinds[event["evict"]]
        if "admit" in event:
            version, kind, _ = event["admit"]
            kinds[version] = kind
    return masks[0], masks[1]

def tally(delta: np.ndarray, changed: np.ndarray) -> dict:
    check(not np.any((delta != 0) & ~changed), "Same physical requests with different outcomes")
    return dict(saved=int((delta > 0).sum()), lost=int((delta < 0).sum()), net=int(delta.sum()),
                changed=int(changed.sum()))


def outcomes(data: dict, arrays: dict, events: dict, visible: dict, unit: float,
             channel: str, stream_id: int, stage: int, state: dict) -> dict:
    index = data["lookup"][stream_id]
    sent = data["sent"][index]
    stops = data["stops"][index]
    y = data["success"][index].astype(int)
    slots = visible["slots"]
    common = np.minimum(stops[BASE], stops)
    changed = differing(sent, sent[BASE], common)
    raw = np.zeros_like(sent[:, :, :25])
    raw[:, slots] = np.stack([arrays[k] for k in METHODS])
    requested = differing(raw, raw[BASE], np.maximum(common-25, 0))
    check(not (changed & ~requested).any(), "Unexplained actuator difference")
    routed = np.zeros(100, np.int64)
    routed[slots] = arrays["route_dynamic"]
    late = METHODS.index("late")
    old, memory = used(events["dynamic"], channel, routed, requested[late] & changed[late],
                       requested[ALT] & changed[ALT], 4*stage, state)
    result = dict(channel=channel, n=100, early=100-len(slots), live=len(slots),
                  valid=int(visible["valid"].sum()), arms={}, forecast={}, use={})
    for i, arm in enumerate(METHODS):
        delta = y[BASE]-y[i]
        result["arms"][arm] = dict(won=int(y[i].sum()), steps=int(stops[i].sum()),
            issued=int(requested[i].sum()), **tally(delta, changed[i]))
    for name, log in events.items():
        error = arrays["pred_"+name][slots] - visible["delta"].astype(np.float64)
        square = (error[visible["valid"]]**2).sum(1)
        normalized = square / (unit * 17.79997728263376)**2
        result["forecast"][name] = dict(sse=float(square.sum()), scaled=float(normalized.sum()),
                                         clipped=float(np.minimum(25., normalized).sum()))
        result["use"][name] = dict(history=sum(e["history_bytes"] for e in log),
            slots=sum(e["model_bytes"] for e in log), pending=sum(e["pending_bytes"] for e in log),
            batches=len(log), n_fit=sum("fit" in e or ("admit" in e and name=="recent") for e in log),
            enters=sum("admit" in e for e in log), replaced=sum("evict" in e for e in log),
            allocated=sum("expanded" in e for e in log), valid_tests=sum("validation" in e for e in log),
            switch=sum(e["active"] != e["next"] for e in log))
    # The candidate is admitted at the END of a batch. Only already-present slots count.
    adapted = routed != 0
    versions = state["labels"]
    for event in events["dynamic"]:
        if "admit" in event:
            i, kind, _ = event["admit"]
            check(i not in versions, "Reused identifier")
            versions[i] = kind
    active = np.repeat([e["active"] for e in events["dynamic"]], 25)
    hist = np.array([versions.get(i) == "ring3" for i in routed])
    result["selection"] = dict(routed=int(adapted.sum()), history=int(hist.sum()),
        history_effect=int((hist & changed[late]).sum()), history_uses_order=int((hist & changed[METHODS.index("swapped")]).sum()),
        selected_asleep=int((adapted & (routed != active)).sum()),
        memory_admitted=sum(e.get("admit", [0, ""])[1] == "ring3" for e in events["dynamic"]))
    result["revisit"] = {}
    for what, mask in (("static", old), ("ring3", memory)):
        versions_here = np.unique(routed[mask])
        result["revisit"][what] = {str(k): tally((y[BASE] - y[ALT])[mask & (routed == k)],
            changed[ALT][mask & (routed == k)]) for k in versions_here}
    return result


def summarize(rows: list) -> dict:
    check(len(rows) == 6 and sum(r["n"] for r in rows) == 600, "Truncated panel")

    def combine(items):
        return {k: sum(item[k] for item in items) for k in items[0]}

    def group(key):
        return {name: combine([r[key][name] for r in rows]) for name in rows[0][key]}

    by_name = group("arms")
    valid = sum(r["valid"] for r in rows)
    merged = dict(n=600, active=sum(r["live"] for r in rows), valid=valid, arms=by_name,
                  usage=group("use"), prediction=group("forecast"),
                  selection=combine([r["selection"] for r in rows]), revisit={})
    for kind in ("ring3", "static"):
        events = [v for row in rows for v in row["revisit"][kind].values()]
        zero = dict(changed=0, saved=0, lost=0, net=0)
        merged["revisit"][kind] = dict(stage_versions=len(events), **combine([zero, *events]))
    return merged


def complete(spec: dict, signed: dict, groups: dict, commits: dict) -> dict:
    table = {}
    for stream, sequence in spec["streams"].items():
        stages = []
        state = dict(kinds={}, use={}, sleep={}, labels={})
        for t, (key, channel) in enumerate(sequence):
            pos = groups[key, channel].index((stream, t))
            case = key + "-" + channel
            record = source.fit.retrieve(run.CACHE / "native" / (case+".npz"), commits["records"][case])
            arrays, log = run.plans(signed, stream, t)
            visible, unit = study.load(spec, key, channel)
            stages.append(outcomes(record, arrays, log, visible, unit, channel, pos, t, state))
        table[stream] = dict(stages=stages, summary=summarize(stages))
    matches = {}
    for panel in study.MIXED:
        for policy in ("mixed", "A", "B", "C", "D"):
            rows = [table[f"{panel}-s{w}-{policy}"]["summary"] for w in (0, 42, 3072)]
            matches[f"{panel}-{policy}"] = {k: weights([r["arms"][k] for r in rows], "net")
                                             for k in METHODS}
    return dict(streams=table, comparisons=matches)


if __name__ == "__main__":
    run.evaluate(source.options(), sys.modules[__name__])
