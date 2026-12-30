"""Compare CLEAR v0.8 sources with E1 and local development, without reading E1 outcomes."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import EVAL, TASKS, check, dev_starts, digest, read, starts_from_rows
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, write_json
from experiments.mqr_jepa_intact_progress import DRAWS, fresh_pools
from experiments.mqr_jepa_intact_stream import sample_stream

OUT = ROOT / "analysis/results/mqr_jepa_v4/route_a/clear_v08"
PROTOCOLS = ("moderate", "strict")
DEV = {"pusht": ((32171, 12), (32171, 100), (32223, 100), (32261, 100), (32263, 100), (32267, 100)),
       "tworoom": ((32171, 24), (32171, 100), (32173, 100), (32175, 100), (32177, 100),
                   (32191, 12), (32211, 100), (32223, 100)),
       "reacher": ((32171, 100),), "cube": ((32171, 100),)}


def overlap(starts: list[tuple[int, int]], pools: dict) -> dict:
    """Keep the full manifest and mark intersecting source slots without using outcomes."""
    groups = {}
    used = set()
    for label, pairs in pools.items():
        ids = {e for e, _ in pairs}
        rows = [j for j, (e, _) in enumerate(starts) if e in ids]
        exact = [j for j, x in enumerate(starts) if x in pairs]
        groups[label] = dict(episodes=len(ids), unique_starts=sum(t >= 0 for _, t in pairs),
                             same_episode=rows, same_start=exact)
        used.update(rows)
    return dict(groups=groups, outside=[i for i in range(len(starts)) if i not in used])


def actual_draw(task: str, seed: int, count: int, dev: list[int], lengths: np.ndarray) -> list:
    """Do not count an unexecuted diagnostic or substitute a larger draw for a short one."""
    expected = dev_starts(dev, lengths, count, seed)
    directory = OUT.parent/"e1_development"
    for suffix in ("direct", "plain", "identity"):
        for p in sorted(directory.glob(f"*/dev-{task}-s*-e{seed}-{suffix}.json")):
            starts = read(p)["starts"]
            if len(starts) == count:
                check(expected == starts, f"Unexpected draw {p.name}")
                return starts
    raise FileNotFoundError(f"Need recorded development draw {task} {seed} n={count}")


def pools(task: str, lengths: np.ndarray, expected: set[tuple[int, int]]) -> dict:
    """Use conservative full local dev pools, including any planned interface tests."""
    reserved = sorted({e for e, _ in expected})
    eligible = sorted(set(np.flatnonzero(lengths > 25)) - set(reserved))
    n = max(100, min(400, len(eligible)//4))
    dev = sorted(np.random.default_rng(51211).choice(eligible, n, replace=False).tolist())
    train = sorted(set(range(len(lengths)))-set(reserved)-set(dev))
    seen = {tuple(p) for seed, count in DEV[task] for p in actual_draw(task, seed, count, dev, lengths)}
    groups = {"e1": expected, "development_draws": seen}
    if task == "pusht":
        draws = fresh_pools(lengths, dict(train=train, test=dev, val=reserved))
        select = {tuple(p) for seed in DRAWS
                  for p in actual_draw(task, seed, 100, draws[seed]["test"], lengths)}
        check(len(select) == len({e for e, _ in select}) == 600, "Wrong selection partition")
        groups["selection"] = select
    if task == "tworoom":
        samples = [sample_stream(lengths, train, smoke)[1] for smoke in (False, True)]
        groups["transfer_streams"] = {tuple(p) for sample in samples for _, _, rows in sample for p in rows}
    # Unused parts of the dev pool are excluded too, even if only small trials took place.
    # The sentinel -1 means source-only exclusion, and cannot match any valid step.
    groups["development_pool"] = {(e, -1) for e in dev}
    return groups


def source_record(task: str, manifests: Path, home: Path) -> dict:
    """Reconstruct reset rows, global action scaling and expert-continuation histories."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler
    with h5py.File(home/"datasets"/(TASKS[task]+".h5"), "r") as f:
        e = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].ravel().astype(np.int64)
        t = f["step_idx"][:].ravel().astype(np.int64)
        length, start = (f[key][:].ravel().astype(np.int64) for key in ("ep_len", "ep_offset"))
        action = f["action"][:]
    expected = {tuple(x) for s in EVAL for x in starts_from_rows(e, t, s)}
    registry = pools(task, length, expected)
    scale = StandardScaler().fit(action[~np.isnan(action).any(axis=1)])
    records = {}
    for level in PROTOCOLS:
        for seed in EVAL:
            name = f"{level}-seed{seed}-n100.json"
            path = manifests/task/name
            manifest = read(path)
            p = manifest["protocol"]
            check(manifest["task"] == task and manifest["policy_seed"] == manifest["seed"] == seed
                  and p["name"] == level and p["goal_offset"] == 25 and p["eval_budget"] == 50
                  and p["exclude_initial_success"] and len(manifest["pairs"]) == 100, "Changed public list")
            pairs = []
            h = np.zeros((100, 5, action.shape[-1]), np.float32)
            for slot, row in enumerate(manifest["pairs"]):
                ep, step = row["episode_id"], row["start_step"]
                check(0 <= ep < len(length) and 0 <= step < length[ep]-25
                      and row["pair_id"] == slot and not row["initial_success"], "Invalid manifest slot")
                a = int(start[ep] + step)
                check(row["goal_step"] == step+25 and row["start_row"] == a and row["goal_row"] == a+25
                      and e[a] == e[a+25] == ep and t[a] == step and t[a+25] == step+25, "Start or goal mismatch")
                pairs.append((ep, step))
                if step:
                    k = min(step, 5)
                    h[slot, -k:] = np.nan_to_num(action[a-k:a], nan=0.)
            check(len(set(ep for ep, _ in pairs)) == 100, "Expected episode-balanced manifest")
            records[name] = dict(starts=[list(x) for x in pairs],
                                 sha256=sha256(path.read_bytes()).hexdigest(),
                                 initial_history_sha256=digest(h), overlap=overlap(pairs, registry))
    for level in PROTOCOLS:
        check(len([n for n in records if n.startswith(level+"-")]) == 3, "Missing seed")
    return dict(task=task, action_statistics_sha256=digest(np.stack([scale.mean_, scale.scale_])),
                manifests=records, sources={str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest()
                                          for f in (Path(__file__), ROOT/"analysis/mqr_jepa_intact_audit.py",
                                                    ROOT/"experiments/mqr_jepa_intact_stream.py",
                                                    ROOT/"experiments/mqr_jepa_intact_progress.py")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=DEFAULT_HOME)
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=tuple(TASKS))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--inspect", type=Path, help="Use provisional lists for printing only")
    args = parser.parse_args()
    for task in args.tasks:
        data = source_record(task, args.inspect or args.home/"CLEAR-LeWM/manifests/v0.8", args.home)
        for name, r in data["manifests"].items():
            groups = r["overlap"]["groups"]
            print(task, name, {k: (len(v["same_episode"]), len(v["same_start"])) for k, v in groups.items()},
                  "outside", len(r["overlap"]["outside"]), flush=True)
        output = OUT/"sources"/(task+".json")
        if args.verify or (output.exists() and args.inspect is None):
            check(data == read(output), "Source selection changed")
        elif args.inspect is None:
            write_json(output, data)
