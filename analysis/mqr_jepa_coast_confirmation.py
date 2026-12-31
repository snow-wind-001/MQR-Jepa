"""Reconstruct residual Reacher corrections and compare paired outcomes at fixed weights."""
from __future__ import annotations

import numpy as np

from analysis import mqr_jepa_coast_control as physics
from analysis import mqr_jepa_coast_observer as estimates
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest

METHODS = (*estimates.run.model.METHODS, "linear", "reverse")
ARMS = ["direct", *("residual-" + name for name in METHODS)]
MECHANISMS = ("swap", "sum", "lag", "command", "time", "end", "linear")


def verify_estimate(obs: dict, start_rgb: np.ndarray, actual: dict, inputs: dict) -> dict:
    """Rebuild real slots and both interventions using ordinary, two-dimensional damping."""
    ix = obs["slots"]
    z = obs["initial"][ix]
    x = dict(before=start_rgb[ix], after=obs["observed"], measured=obs["current"][:, 0],
             previous=obs["history"][ix], first=obs["command"][ix], queue=obs["queue"],
             start=z[:, 0], pred=z[:, [2, 3, 4, 5]], normalized=obs["nominal"][ix])
    check(inputs == {a: digest(b) for a, b in x.items()}, "Unexpected decision inputs")
    ref = estimates.recover(x, ["residual"])
    straight = np.stack([((5-j)*x["start"].astype(float) + j*x["measured"].astype(float))/5
                         for j in range(1, 5)], axis=1).astype(x["pred"].dtype)
    knots = estimates.interpolate(dict(x, pred=straight), ref["bend"], "ring")
    for nodes, commands in ((knots, x["first"]),
                            (ref["knots"][:, 0], x["first"][:, [*range(19, -1, -1), *range(20, 25)]])):
        long, short = estimates.contractive(nodes, x["previous"], commands, "ring")
        q = x["queue"].copy()
        for j in np.flatnonzero(ref["valid"]):
            delta = long[j]-short[j]
            q[j, :5] = q[j, :5].astype(float)-delta/max(5., np.linalg.norm(delta)/.12)
        for label, value in (("knots", nodes), ("full", long), ("recent", short)):
            ref[label] = np.concatenate((ref[label], value[:, None]), axis=1)
        ref["plans"] = np.concatenate((ref["plans"], q[:, None, None]), axis=2)
    gap = {k: float(np.max(np.abs(actual[k]-ref[k]), initial=0.)) for k in ("bend", "knots", "full", "recent")}
    peak = float(np.max(actual["energy"], initial=0.))
    check(actual.keys() == set(ref) | {"energy"} and peak < 1.e-12 and max(gap.values()) < 1.e-11
          and digest(actual["plans"]) == digest(ref["plans"]) and digest(actual["valid"]) == digest(ref["valid"])
          and digest(actual["plans"][:, 0, METHODS.index("recent")]) == digest(x["queue"]),
          "Changed or unreproducible correction")
    return dict(n=len(ix), gap=gap, energy=peak, requests=digest(ref["plans"]))


def paired(rows: list, expected: list) -> tuple[dict, dict, np.ndarray]:
    """Keep early hits and use only the common prefix for action changes."""
    check([(r["slot"], r["origin"], r["weight"]) for r in rows] == expected,
          "Different starts, order or checkpoint assignment")
    hits, stop, ticks, live = physics.matrices(rows, ARMS)
    w = np.array([r["weight"] for r in rows])
    errors = physics.precision([rows[i]["diagnostic"] for i in live], list(METHODS), "residual")
    changes = {}
    for tag in ("direct", "residual-ring"):
        changes[tag] = {}
        for field in ("issued", "motors"):
            bits = [np.unpackbits(np.array(rows[i]["changes"][tag][field], np.uint8))[:len(ARMS)] for i in live]
            changes[tag][field] = np.array(bits, int).reshape(-1, len(ARMS)).sum(0).tolist()
    stats, contrasts, diffs = {}, {}, {}
    for j, arm in enumerate(ARMS):
        name = arm.removeprefix("residual-")
        d = hits[:, j].astype(int)-hits[:, 0]
        stats[name] = dict(success=int(hits[:, j].sum()), saved=int((d > 0).sum()), lost=int((d < 0).sum()),
                           weights=[int(d[w == k].sum()) for k in TRAIN],
                           final=int((hits[:, j] & (stop[:, j] == 50)).sum()),
                           **{k: v[j] for k, v in changes["direct"].items()})
        if name == "ring":
            continue
        diff = hits[:, 1].astype(int)-hits[:, j]
        diffs[name] = diff
        saved, lost = int((diff > 0).sum()), int((diff < 0).sum())
        contrasts[name] = dict(saved=saved, lost=lost, net=saved-lost, p=physics.exact(saved, lost),
                               ticks=int((ticks[:, j] != ticks[:, 1]).sum()),
                               **{k: v[j] for k, v in changes["residual-ring"].items()})
    check(stats["recent"]["issued"] == stats["recent"]["motors"] == 0
          and np.array_equal(hits[:, 0], hits[:, ARMS.index("residual-recent")]), "Recent-only branch changed")
    return dict(n=len(rows), live=len(live), errors=errors, arms=stats, comparisons=contrasts), diffs, w


def score(cells: dict, spec: dict) -> dict:
    expected = [(i, origin, spec["weights"][key]) for i, (key, origin) in enumerate(
        (key, start) for key, starts in sorted(spec["origins"].items()) for start in starts)]
    check(len(set(r[1][0] for r in expected)) == len(expected), "Repeated source in paired comparison")
    summaries, paired_differences, tests = {}, {}, {}
    for version in ("e1", "e5"):
        records = [row for key, val in sorted(cells.items()) if key.startswith(version+"-") for row in val["rows"]]
        result, columns, w = paired(records, expected)
        summaries[version] = result
        for key, diff in columns.items():
            tests[version, key] = result["comparisons"][key]
            paired_differences[version, key] = diff
    limits = physics.intervals(paired_differences, w, 819103, 10000)
    all_tests = {k: row["p"] for k, row in tests.items()}
    primary = physics.holm({k: p for k, p in all_tests.items() if k[1] == "direct"})
    mechanisms = physics.holm({k: p for k, p in all_tests.items() if k[1] != "direct"})
    check(len(primary) == 2 and len(mechanisms) == 24, "Unexpected comparison family")
    adjusted = physics.holm(all_tests)
    for key, row in tests.items():
        row.update(interval=limits[key], holm=(primary if key in primary else mechanisms)[key],
                   pooled_holm=adjusted[key])
    def wins(version: str, name: str) -> bool:
        item = tests[version, name]
        return item["net"] > 0 and item["holm"] < .05

    direct = all(wins(v, "direct") for v in summaries)
    mechanism = all(
        r["live"] and wins(v, k) and r["errors"]["methods"]["ring"]["mse"] < r["errors"]["methods"][k]["mse"]
        for v, r in summaries.items() for k in MECHANISMS)
    return dict(versions=summaries, both_improved=direct, mechanism_supported=mechanism,
                trajectories=sum(c["replays"] for c in cells.values()))
