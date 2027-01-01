"""Recompute admission from counts and aggregate paired development streams.

The compact summaries allow checking decisions and totals. Use the MuJoCo
--verify entry points for observation, command and split-level checks.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "skill_checkpoints"
SEEDS = tuple(range(18101, 18112, 2))
SHIFTS = ("slippery_light", "heavy_sticky", "aniso_lateral_skew")
OPS = {"keep": "keep", "static": "calibrate", "decay": "fixed", "phase": "grow"}
ARMS = ("base", "selected", "mean_key", "static", "decay", "phase")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def flip(deltas: list[int]) -> float:
    """Exact two-sided paired sign flip on seed-level totals, including ties."""
    values = [sum(a*b for a, b in zip(deltas, signs, strict=True))
              for signs in product((-1, 1), repeat=len(deltas))]
    return sum(abs(v) >= abs(sum(deltas)) for v in values) / len(values)


def check_decision(d: dict, old_size: int) -> str:
    counts = d["counts"]
    require(counts.keys() == OPS.keys(), "Unexpected menu")
    keep = counts["keep"]
    reasons = {}
    for name, c in counts.items():
        require(all(type(x) is int and x >= 0 for x in c.values())
                and c["successes"] + c["collisions"] <= 12
                and max(c["old_lost"], c["old_new_collisions"]) <= old_size
                and c["saved"] <= 12 - keep["successes"] and c["lost"] <= keep["successes"]
                and c["successes"] - keep["successes"] == c["saved"] - c["lost"],
                "Invalid paired validation counts")
        if c["old_lost"] or c["old_new_collisions"]:
            reasons[name] = "old_regression"
        elif c["collisions"] > keep["collisions"]:
            reasons[name] = "more_collisions"
    require(not any(keep[k] for k in ("saved", "lost", "old_lost", "old_new_collisions")),
            "Incumbent compared against a different policy")
    ordered = sorted(OPS, key=lambda n: (-counts[n]["successes"], counts[n]["collisions"]))
    small = next(n for n in ordered if n != "phase" and n not in reasons)
    for name in ("static", "decay", "phase"):
        ref = small if name == "phase" else "keep"
        if counts[name]["successes"] < counts[ref]["successes"] + 2:
            reasons.setdefault(name, "insufficient_gain")
    winner = next(n for n in ordered if n not in reasons)
    for name in OPS:
        reasons.setdefault(name, "selected" if name == winner else "outscored")
    require((d["winner"], d["operation"], d["best_small"], d["reasons"])
            == (winner, OPS[winner], small, reasons), "Admission mismatch")
    return winner


def check(row: dict, seed: int, source: str) -> None:
    require((row["seed"], row["source"]) == (seed, source), "Source mismatch")
    require([row[k] for k in ("support_per_method", "validation", "anchors_per_setting",
                               "test_per_setting", "distinct_starts")] == [64, 12, 8, 12, 312],
            "Wrong split sizes")
    require(sorted(x["setting"] for x in row["adaptation"]) == sorted(SHIFTS)
            and set(row["settings"]) == {"nominal", *SHIFTS}, "Incomplete panel")
    modes = ["base"]
    for i, step in enumerate(row["adaptation"], 1):
        winner = check_decision(step["decision"], i*8)
        if winner != "keep":
            modes.append(winner)
        require(step["version"] == len(modes)-1 and len(step["rounds"]) == 4, "Bad version")
        for r in step["rounds"]:
            require(set(r) == set(OPS)-{"keep"} and all(0 <= s <= s+c <= 16 and
                    16 <= t <= 800 for s, c, t in r.values()), "Bad support budget")
        payload = {k: row["policy"][k][:len(modes)] for k in ("keys", "heads")}
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        require(sha256(data).hexdigest() == step["digest"], "Admitted policy changed")
    require([h["mode"] for h in row["policy"]["heads"]] == modes
            and len(row["policy"]["keys"]) == len(modes)
            and len(data) == row["policy_bytes"], "Bad snapshot size or head order")
    for panel in row["settings"].values():
        routes, rows = panel["routes"], panel["methods"]
        require(sum(routes) == 12 and min(routes) >= 0 and len(routes) == len(modes)
                and set(rows) == {*ARMS, *(f"mask_{i}" for i in range(1, len(modes)))},
                "Missing routes or controls")
        base = rows["base"]["success"]
        for r in rows.values():
            s = r["success"]
            require(0 <= s <= s+r["collisions"] <= 12 and 12 <= r["steps"] <= 600
                    and s-base == r["saved"]-r["lost"] and 0 <= r["saved"] <= 12-base
                    and 0 <= r["lost"] <= base and r["saved"]+r["lost"] <= r["changed"] <= 12,
                    "Invalid paired test counts")
            if not r["changed"]:
                require(r == rows["base"], "Same commands, different result")
        for i in range(1, len(modes)):
            if not routes[i]:
                require(rows[f"mask_{i}"] == rows["selected"], "Inactive head changed output")


def report(data: list[dict], methods: tuple[str, ...], settings: tuple[str, ...]) -> None:
    """Print counts, success deltas and exploratory p-values, using streams as units."""
    for name in methods:
        totals, deltas = Counter(), []
        for d in data:
            rows = [d["settings"][s]["methods"] for s in settings]
            deltas.append(sum(r[name]["success"] - r["base"]["success"] for r in rows))
            for m in rows:
                totals.update({k: m[name][k] for k in ("success", "collisions", "saved", "lost")})
        print(name, dict(totals), deltas, "p_two", flip(deltas))


def main() -> None:
    data, decisions = [], Counter()
    mask_net = []
    for seed in SEEDS:
        row = json.loads((ROOT / "actions" / f"{seed}.json").read_text())
        fork = json.loads((ROOT / "forks" / f"{seed}.json").read_text())
        check(row, seed, fork["source"])
        data.append(row)
        decisions.update(x["decision"]["winner"] for x in row["adaptation"])
        for i in range(1, len(row["policy"]["heads"])):
            mask_net.append(sum(p["methods"]["selected"]["success"]
                                - p["methods"][f"mask_{i}"]["success"]
                                for p in row["settings"].values()))
    print("decisions", dict(decisions), "net vs individual masks", mask_net)
    for setting in ("nominal", *SHIFTS):
        print(setting)
        report(data, ("base", "selected"), (setting,))
    print("combined shifts")
    report(data, ARMS, SHIFTS)


if __name__ == "__main__":
    main()
