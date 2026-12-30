"""Collect real, reached five-step images from three completed Direct development panels.

Replays historical simulator commands on CPU. It never loads an actor, proposes
alternative actions or supplies intermediate images to a deployed controller.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, check_cell, digest, executed, paired, read
from analysis.mqr_jepa_intact_recovery import initial_states
from analysis.mqr_jepa_visual_failures import snapshot
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file

DEV = ROOT/"analysis/results/mqr_jepa_v4/route_a/e1_development"
CACHE = DEFAULT_HOME/"cache/pusht-arrivals"
PANELS = {"source": ("pusht-progress-six", "summary.json", "progress"),
          "validation": ("pusht-temporal", "temporal_summary.json", "temporal"),
          "replication": ("pusht-live-blocks", "live_summary.json", "live-blocks")}
PROTOCOL = ROOT/"analysis/mqr_jepa_pusht_arrivals_protocol.md"
OUT = DEV/"pusht-arrivals"


def groups() -> dict:
    """Require disjoint, balanced development draws and the original audited command files."""
    result, prior = {}, set()
    for name, (directory, index, _) in PANELS.items():
        folder = DEV/directory
        report = read(folder/index)
        checked = report.get("inputs", report)
        draws = sorted(checked["eval_seeds"])
        check(len(draws) == 6 and set(checked["train_seeds"]) == set(TRAIN)
              and checked["tasks"] == ["pusht"] and checked["split"] == "dev", "Bad development panel")
        origins = {}
        for w in TRAIN:
            for draw in draws:
                key = f"dev-pusht-s{w}-e{draw}"
                paths = [folder/f"{key}-{m}.json" for m in ("direct", "identity")]
                digests = [sha256_file(p) for p in paths]
                check(digests == [checked["file_sha256"][p.name] for p in paths], "Changed Direct recording")
                row = read(paths[0])
                check(row["n_eval"] == 100 and row["task"] == "pusht" and row["actuator"] == "nominal"
                      and row["train_seed"] == w and row["eval_seed"] == draw, "Different task or condition")
                check(origins.setdefault(draw, row["starts"]) == row["starts"], "Unmatched training weights")
                result[key] = dict(panel=name, weight=w, draw=draw, direct=digests[0], identity=digests[1])
        ids = [episode for batch in origins.values() for episode, _ in batch]
        check(len(set(ids)) == len(ids) == 600 and prior.isdisjoint(ids), "Overlapping physical sources")
        prior.update(ids)
    return result


def render_cell(item: tuple) -> dict:
    """Return real RGB and block-contact indicators at reached times only."""
    from stable_worldmodel.envs.pusht.env import PushT

    class Observed(PushT):
        touched = False

        def _handle_collision(self, arbiter, space, data):
            super()._handle_collision(arbiter, space, data)
            left, right = (s.body for s in arbiter.shapes)
            if ((left is self.agent and right is self.block) or
                    (right is self.agent and left is self.block)):
                self.touched = True

    key, meta, verify = item
    folder = DEV/PANELS[meta["panel"]][0]
    ref, identity = (read(folder/f"{key}-{m}.json") for m in ("direct", "identity"))
    for row in (ref, identity):
        check_cell(row)
        reset.validate(row, ref["paired_reset"])
    paired(ref, identity)
    receipt = ref["paired_reset"]
    sent = executed(ref)
    prefix = np.empty((27, 100, 10), dtype="<f8")
    rgb, slots, times, contacts = [], [], [], []
    for i, (x, y) in enumerate(initial_states(ref, DEFAULT_HOME)):
        env = Observed()
        stop = ref["trace"]["live_steps"][i]
        success = ref["episode_successes"][i]
        try:
            env.reset(seed=meta["draw"]+i)
            prefix[0, i] = snapshot(env)
            env._set_state(x)
            env._set_goal_state(y)
            prefix[1, i] = snapshot(env)
            count = 0
            for t, action in enumerate(sent[:stop, i], start=1):
                env.touched = False
                _, _, term, trunc, info = env.step(action)
                check(not trunc and bool(term) == bool(success and t == stop), "Different stop")
                check(not env.touched or info["n_contacts"] > 0, "Contact discrepancy")
                if t <= 25:
                    prefix[t+1, i] = snapshot(env)
                count += int(env.touched)
                if t % 5 == 0:
                    rgb.append(env.render().copy())
                    slots.append(i)
                    times.append(t)
                    contacts.append(count)
                    count = 0
            if stop < 25:
                prefix[stop+2:, i] = snapshot(env)
        finally:
            env.close()
    check([sha256(v.tobytes()).hexdigest() for v in prefix] ==
          [receipt["reset_sha256"], receipt["restored_sha256"], *receipt["physical_prefix"]],
          "Different restored physics or prefix")
    fields = dict(slot=np.asarray(slots, dtype=np.int16), step=np.asarray(times, dtype=np.int16),
                  contact_steps=np.asarray(contacts, dtype=np.int8), rgb=np.stack(rgb))
    check(fields["rgb"].dtype == np.uint8 and fields["rgb"].shape == (len(slots), 224, 224, 3)
          and len(slots) == sum(t//5 for t in ref["trace"]["live_steps"]), "Different image coverage")
    file = CACHE/(key+".npz")
    digests = {k: digest(v) for k, v in fields.items()}
    if file.exists() or verify:
        with np.load(file, allow_pickle=False) as f:
            check(set(f.files) == set(fields) and all(digest(f[k]) == v for k, v in digests.items()),
                  "Frame reconstruction changed")
    else:
        with file.open("xb") as f:
            np.savez_compressed(f, **fields)
    counts = np.bincount(fields["step"]//5, minlength=11)[1:]
    return dict(**meta, images=len(slots), counts=counts.tolist(), arrays=digests)


def save(path: Path, data: dict, verify: bool) -> None:
    """Refuse to replace earlier records."""
    if verify or path.exists():
        check(data == read(path), "Changed record "+str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(1 <= args.workers <= 12, "Choose a moderate CPU replay batch")
    cache = groups()
    CACHE.mkdir(parents=True, exist_ok=True)
    tasks = [(key, meta, args.verify) for key, meta in cache.items()]
    reports = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for key, result in zip(cache, pool.map(render_cell, tasks), strict=True):
            reports[key] = result
            print("Reached", key, result["counts"], flush=True)
    check(cache == groups(), "Inputs changed during reconstruction")
    result = dict(scope="development_observations_only", panels=reports, inputs=cache,
                  images=sum(r["images"] for r in reports.values()), code=sha256_file(Path(__file__)),
                  protocol=sha256_file(PROTOCOL), versions={name: version(name) for name in ("pymunk", "pygame")})
    save(OUT/"frames.json", result, args.verify)
    print("Checked", len(reports), result["images"])


if __name__ == "__main__":
    main()
