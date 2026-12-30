"""Audit actual PushT contacts and goal errors on the two development panels.

The read-only contact probe observes the original collision callback. It never
changes an action, supplies a feature to the actor, or rolls past termination.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_visual_rescues as measured
from analysis.mqr_jepa_intact_audit import check, executed, paired, read
from analysis.mqr_jepa_intact_pusht import episode, forecast_at_25, summarize
from analysis.mqr_jepa_intact_recovery import initial_states
from analysis.mqr_jepa_intact_reset import require_paired
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json


def snapshot(env) -> tuple:
    """Ten physics variables in the same order as the upstream reset receipt."""
    a, b = env.agent, env.block
    return (*a.position, *a.velocity, *b.position, b.angle, *b.velocity, b.angular_velocity)


def replay(base: dict, identity: dict, home: Path) -> list[dict]:
    """Replay [time,slot,2] issued actions and recheck every first success."""
    from stable_worldmodel.envs.pusht.env import PushT

    class Observed(PushT):
        touched = False

        def _handle_collision(self, arbiter, space, data):
            super()._handle_collision(arbiter, space, data)
            a, b = (s.body for s in arbiter.shapes)
            if ((a is self.agent and b is self.block) or
                    (b is self.agent and a is self.block)):
                self.touched = True

    require_paired(base)
    paired(base, identity)
    sent = executed(base)
    err = forecast_at_25(identity)
    n = base["n_eval"]
    prefix = np.empty((27, n, 10), dtype="<f8")
    receipt = base["paired_reset"]
    rows = []
    for i, (x, y) in enumerate(initial_states(base, home)):
        env = Observed()
        steps = base["trace"]["live_steps"][i]
        success = bool(base["episode_successes"][i])
        check((i in err) == (steps > 25), "Different live slots")
        states, touch = [], []
        try:
            env.reset(seed=base["eval_seed"] + i)
            prefix[0, i] = snapshot(env)
            env._set_state(x)
            env._set_goal_state(y)
            prefix[1, i] = snapshot(env)
            for t in range(steps):
                env.touched = False
                obs, _, term, trunc, info = env.step(sent[t, i])
                check(not trunc and term == (success and steps == t + 1),
                      "Recorded stop or outcome did not reproduce")
                check(not env.touched or info["n_contacts"] > 0, "Unrecorded contact")
                if t < 25:
                    prefix[t + 2, i] = snapshot(env)
                states.append(obs["state"])
                if env.touched:
                    touch.append(t + 1)
            if steps < 25:
                prefix[steps + 2:, i] = snapshot(env)
        finally:
            env.close()
        first = [t for t in touch if t <= 25]
        late = [t for t in touch if t > 25]
        item = episode(np.array(states), y, success)
        item.update(contact_steps=touch, first_contact_count=len(first), late_contact_count=len(late),
                    forecast=err.get(i))
        rows.append(item)
    hashes = [sha256(a.tobytes()).hexdigest() for a in prefix]
    check(hashes == [receipt["reset_sha256"], receipt["restored_sha256"], *receipt["physical_prefix"]],
          "Reset or physics before second decision changed")
    return rows


def diagnostics(rows: list[dict]) -> dict:
    """Counts are by source and weight combination. Do not pool as iid episodes."""
    failed = [r for r in rows if not r["success"]]
    immobile = [r for r in failed if r["max_object_translation_after_25"] < 1.]
    untouched = [r for r in failed if not r["late_contact_count"]]
    return dict(**summarize(rows), sources=len({r["source"] for r in rows}),
                failure_sources=len({r["source"] for r in failed}),
                failed_no_contact_after_25=len(untouched),
                failed_no_contact_either=sum(not r["first_contact_count"] for r in untouched),
                failed_immobile_but_contact=sum(r["late_contact_count"] > 0 for r in immobile),
                failed_no_late_contact_group=dict(Counter(r["group"] for r in untouched)),
                failed_contact_group=dict(Counter(r["group"] for r in failed if r["late_contact_count"])),
                late_success_no_late_contact=sum(r["steps"] > 25 and r["success"]
                                                 and not r["late_contact_count"] for r in rows))


def aggregate(rows: list[dict]) -> dict:
    late = [r for r in rows if r["live"]]
    sources = defaultdict(list)
    for r in rows:
        check(r["live"] == (r["steps"] > 25) and (r["live"] or not r["gate"])
              and bool(r["direct"]) == r["success"], "Inconsistent pairing")
        sources[r["source"]].append(r)
    for group in sources.values():
        check(sorted(r["weight"] for r in group) == sorted(measured.raw.TRAIN), "Missing weight")
    fail_counts = Counter(sum(not r["success"] for r in group) for group in sources.values())
    result = dict(full=diagnostics(rows), active=diagnostics([r for r in late if r["gate"]]),
                  closed=diagnostics([r for r in late if not r["gate"]]),
                  weights={str(w): diagnostics([r for r in rows if r["weight"] == w])
                           for w in measured.raw.TRAIN},
                  failures_per_source={str(i): fail_counts[i] for i in range(4)})
    # All three scores are observable immediately before the second solve.
    # Tied observations are ordered by weight, draw and slot for repeatability.
    quartiles = {}
    for metric in ("forecast_mse", "remaining_mse", "predicted_remaining_mse"):
        ordered = sorted(late, key=lambda r: (r["forecast"][metric], r["weight"], r["draw"], r["slot"]))
        quartiles[metric] = []
        for idx in np.array_split(np.arange(len(ordered)), 4):
            if len(idx):
                group = [ordered[i] for i in idx]
                quartiles[metric].append(dict(minimum=group[0]["forecast"][metric],
                                               maximum=group[-1]["forecast"][metric],
                                               counts=diagnostics(group)))
    return {**result, "observed_error_quartiles": quartiles}


def report(kind: str) -> dict:
    folder = measured.WORK / measured.CASES[kind]
    path = folder / "measured_rescues.json"
    verified = read(path)
    check(verified == measured.report(kind), "Input panel changed")
    scores = defaultdict(list)
    for row in verified["records"]:
        scores[row["weight"], row["draw"]].append(row)
    rows = []
    for (weight, draw), records in sorted(scores.items()):
        prefix = f"dev-pusht-s{weight}-e{draw}"
        base, identity = (read(folder/f"{prefix}-{mode}.json") for mode in ("direct", "identity"))
        batch = replay(base, identity, DEFAULT_HOME)
        check([r["slot"] for r in records] == list(range(len(batch)))
              and [[r["source"], r["start"]] for r in records] == base["starts"], "Mismatched source")
        rows.extend({**meta, **data} for meta, data in zip(records, batch, strict=True))
        print("Checked", prefix, len(batch), flush=True)
    sources = [Path(__file__), Path(measured.__file__),
               *(ROOT / f"analysis/mqr_jepa_intact_{x}.py" for x in ("pusht", "reset", "recovery"))]
    return dict(scope="posthoc_direct_physics_only", kind=kind, parent=sha256_file(path),
                protocol=verified["protocol"], sources={p.name: sha256_file(p) for p in sources},
                versions={k: version(k) for k in ("stable-worldmodel", "pymunk", "numpy")},
                **aggregate(rows), records=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=measured.CASES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = measured.WORK / measured.CASES[args.kind] / "physical_failures.json"
    result = report(args.kind)
    if args.verify or out.exists():
        check(read(out) == result, "Physical replay changed")
    else:
        write_json(out, result)
    for name in ("full", "active", "closed"):
        print(name, result[name])


if __name__ == "__main__":
    main()
