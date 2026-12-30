"""Recover the development observations used to propose a progress threshold.

All rows here were available before the hypothesis. This is a diagnostic of
old ungated trials, never independent evidence for a rule suggested by them.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, audit, check, read
from analysis.mqr_jepa_intact_features import unpack
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json
from experiments.mqr_jepa_intact_reset import validate

MODES = ("direct", "identity", "path_ring", "path_swap", "path_sum", "path_last", "endpoint")
PANELS = (("check3", "pathcheck", (32223,)), ("check4", "pathcheck4", (32261, 32263, 32267)))


def distances(identity: dict) -> dict[int, float | None]:
    """Return observed, squared remaining / starting distance at t=25 per survivor."""
    t = identity["trace"]
    values = t["identity_latents"]
    if len(values) == 1:
        return {}
    slots = t["solver_calls"][1]["slots"]
    first, second = unpack(values[0], identity["n_eval"])[slots], unpack(values[1], len(slots))
    goal = second[:, 1]
    check(np.allclose(first[:, 1], goal, atol=1.e-4, rtol=1.e-4), "Goal change")
    a = np.square(first[:, 0] - goal).sum(1)
    b = np.square(second[:, 0] - goal).sum(1)
    return {s: float(y/x) if x > 1.e-12 else None for s, x, y in zip(slots, a, b)}


def report(folder: Path, home: Path) -> dict:
    fingerprint = folder / "pusht_screen.json"
    prior = read(fingerprint)["panels"]
    old = read(folder / "pusht-dev3-nominal/dev-pusht-s3072-e32171-direct.json")
    seen = {e for e, _ in old["starts"]}
    result = {"scope": "post-hoc hypothesis construction only", "screen": sha256_file(fingerprint),
              "panels": {}, "discordant": []}
    for name, key, draws in PANELS:
        root = folder / f"pusht-{key}-nominal"
        summary = audit(root, home)
        check(summary == read(root / "summary.json") and summary["n_cells"] == len(draws)*len(TRAIN)
              and set(summary["comparisons"]) == set(MODES[1:]), "Incomplete prior audit")
        counts = {"all": Counter(), "new_sources": Counter()}
        for draw in draws:
            first = read(root / f"dev-pusht-s0-e{draw}-direct.json")["starts"]
            check(len({e for e, _ in first}) == len(first) == 100, "Duplicate draw")
            fresh = [i for i, (e, _) in enumerate(first) if e not in seen]
            seen.update(e for e, _ in first)
            allowed = prior[name]["new_sources"][str(draw)]
            check(fresh == allowed["slots"] and [first[i] for i in fresh] == allowed["starts"],
                  "Previously filtered slots do not match")
            for weight in TRAIN:
                rows = {m: read(root / f"dev-pusht-s{weight}-e{draw}-{m}.json") for m in MODES}
                for row in rows.values():
                    check(row["starts"] == first, "Start mismatch across checkpoints")
                    validate(row, rows["direct"]["paired_reset"])
                checked = read(folder / f"pusht-{name}-nominal/dev-pusht-s{weight}-e{draw}-direct.json")
                check(checked["starts"] == first and checked["paired_reset"] == rows["direct"]["paired_reset"]
                      and checked["trace"]["all_actions_sha256"] == rows["direct"]["trace"]["all_actions_sha256"]
                      and checked["episode_successes"] == rows["direct"]["episode_successes"],
                      "Independent dev Direct replay differs")
                ratio = distances(rows["identity"])
                for i, start in enumerate(first):
                    y = {m: r["episode_successes"][i] for m, r in rows.items()}
                    delta = y["path_ring"] - y["direct"]
                    items = dict(y, n=1, replanned=int(i in ratio), rescued=int(delta > 0), harmed=int(delta < 0))
                    counts["all"].update(items)
                    if i in fresh:
                        counts["new_sources"].update(items)
                    if delta:
                        result["discordant"].append({"draw": draw, "weight": weight, "slot": i,
                            "start": start, "new_source": i in fresh, "delta": delta, "success": y,
                            "squared_remaining_fraction": ratio[i]})
        result["panels"][name] = {**{k: dict(v) for k, v in counts.items()},
                                 "source": sha256_file(root / "summary.json")}
    result["unique_sources_including_first_draw"] = len(seen)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path, default=DEFAULT_HOME)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data = report(a.folder, a.home)
    file = a.folder / "pusht_paths.json"
    if a.verify or file.exists():
        check(data == read(file), "Prior observations changed")
    else:
        write_json(file, data)
    print(data["panels"])
    print([(row["delta"], round(row["squared_remaining_fraction"], 4)) for row in data["discordant"]])


if __name__ == "__main__":
    main()
