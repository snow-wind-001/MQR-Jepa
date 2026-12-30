"""Allocate untouched PushT origins and collect support-only, unadapted Direct runs."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, check_cell, dev_starts, digest, read, starts_from_rows
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_reset as reset

HOME = e1.DEFAULT_HOME
DEV = ROOT/"analysis/results/mqr_jepa_v4/route_a/e1_development"
OUT = DEV/"pusht-clean-support"
PROTOCOL = ROOT/"analysis/mqr_jepa_clean_pusht_protocol.md"
SEED = 54271
DRAWS = tuple(46101+101*i for i in range(48))
GROUPS = {"support": DRAWS[:6], "diagnostic": DRAWS[6:12], "validation": DRAWS[12:24],
          "reserve": DRAWS[24:]}


def allocate(pool: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select episode identifiers from metadata without looking at actions, images or successes."""
    check(lengths.ndim == pool.ndim == 1 and len(np.unique(pool)) == len(pool)
          and np.all((pool >= 0) & (pool < len(lengths))), "Invalid independent pool")
    eligible = np.sort(pool[lengths[pool] > 25])
    draws = np.random.default_rng(SEED).choice(eligible, (len(DRAWS), 100), replace=False)
    train = np.setdiff1d(pool, draws.ravel())
    check(len(train) > 0 and len(train)+draws.size == len(pool), "No common scaler")
    return train, draws


def prepare() -> tuple[dict, dict, np.ndarray]:
    """Cross-check older source manifests, including external and interface-only origins."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    with h5py.File(HOME/"datasets/pusht_expert_train.h5", "r") as f:
        lengths = f["ep_len"][:].ravel().astype(np.int64)
        ids = f["episode_idx"][:].ravel().astype(np.int64)
        times = f["step_idx"][:].ravel().astype(np.int64)
        actions = f["action"][:]
    cache = HOME/"cache"
    origin = cache/"guard-v2-pusht-36101.json"
    base = read(origin)
    check(base["dataset_name"] == "pusht_expert_train" and base["num_episodes"] == len(lengths)
          and sha256(lengths.tobytes()).hexdigest() == base["episode_lengths_sha256"], "Changed source index")
    pool = np.array(base["splits"]["train"])
    reserved = {i for s in (0, 1, 42) for i, _ in starts_from_rows(ids, times, s)}
    earlier = [cache/"dev-v2-pusht-400.json"]
    for prefix in ("progress", "temporal", "live-blocks", "guarded-prefix", "guard-v2"):
        manifests = sorted(cache.glob(prefix+"-pusht-*.json"))
        check(len(manifests) == 6, "Missing earlier origins for "+prefix)
        earlier.extend(manifests)
    for m in earlier:
        reserved.update(read(m)["splits"]["test"])
    clear = sorted((HOME/"CLEAR-LeWM/manifests/v0.8/pusht").glob("*-n100.json"))
    probes = sorted(cache.glob("clear-smoke-pusht-*/diagnostic.json"))
    check(len(clear) == 6 and len(probes) >= 2, "Missing public or interface-only manifests")
    for manifest in clear+probes:
        reserved.update(a["episode_id"] for a in read(manifest)["pairs"])
    check(reserved.isdisjoint(pool), "Origin pool overlaps a previous development or comparison")
    train, groups = allocate(pool, lengths)
    resets = {d+i for d in DRAWS for i in range(100)}
    check(len(resets) == groups.size, "Reused reset seeds")
    selected = actions[np.isin(ids, train)]
    scaler = StandardScaler().fit(selected[np.isfinite(selected).all(1)])
    paths = {}
    for draw, group in zip(DRAWS, groups, strict=True):
        path = cache/f"arrival-clean-pusht-{draw}.json"
        val = np.setdiff1d(np.arange(len(lengths)), np.union1d(train, group))
        spec = dict(base, seed=SEED, splits=dict(train=train.tolist(), test=sorted(group.tolist()), val=val.tolist()))
        if path.exists():
            check(read(path) == spec, "Changed origin assignment")
        else:
            panel.create(path, spec)
        paths[draw] = path
    facts = dict(pool=len(pool), excluded=len(reserved), scaler=len(train),
                 selected=int(groups.size), scaler_sha256=sha256(train.tobytes()).hexdigest(),
                 action_statistics=digest(np.stack((scaler.mean_, scaler.scale_))), reset_seeds=len(resets),
                 source={str(f.relative_to(HOME)): e1.sha256_file(f) for f in earlier+clear+probes},
                 draws={str(k): e1.sha256_file(v) for k, v in paths.items()},
                 groups={k: list(v) for k, v in GROUPS.items()})
    return paths, facts, lengths


def key(w: int, draw: int) -> str:
    return f"dev-pusht-s{w}-e{draw}"


def design(facts: dict) -> dict:
    return dict(scope="additional_support_only", weights=list(TRAIN), modes=["direct", "identity"],
                assignments=facts, runner=e1.sha256_file(Path(__file__)), parent=panel.sources(),
                protocol=e1.sha256_file(PROTOCOL), reference=e1.runtime_hashes(), runtime=panel.environment())


def verify(folder: Path, filename: str, lock: str, manifest: Path, lengths: np.ndarray,
           w: int, draw: int, mode: str) -> dict:
    panel.bind_cell(folder, filename, lock)
    row = read(folder/filename)
    check_cell(row)
    design_item = panel.selection(folder, lock)["design"]
    check(row["trace"]["action_statistics_sha256"] == design_item["assignments"]["action_statistics"]
          and design_item["runtime"] == dict(gpu=row["physical_gpu_uuid"], render=row["render_environment"]),
          "Actual action scaling or device does not match the design")
    check(row["clean_selection"] == lock and row["manifest_sha256"] == e1.sha256_file(manifest)
          and (row["task"], row["split"], row["train_seed"], row["eval_seed"], row["mode"],
               row["actuator"], row["n_eval"]) == ("pusht", "dev", w, draw, mode, "nominal", 100)
          and row["starts"] == dev_starts(read(manifest)["splits"]["test"], lengths, 100, draw),
          "Unexpected control inputs")
    src = HOME/"cache/upstream"/folder.name/filename.replace(".json", ".txt.json")
    check(row["upstream_sha256"] == e1.sha256_file(src) and
          row["episode_successes"] == read(src)["metrics"]["episode_successes"], "Changed original output")
    reset.validate(row)
    if mode != "direct":
        panel.validate_pair(read(folder/(key(w, draw)+"-direct.json")), row)
    return row


def run(lock: str, cfg: dict, manifests: dict, lengths: np.ndarray) -> None:
    """Restrict e1.main to unadapted support. All other new origins remain untouched."""
    original, writer = e1.run_cell, e1.write_json

    def dispatch(evaluator, args, task, train, draw, mode, policy, _manifest, pairs, uuid):
        check(args.out == OUT and args.split == "dev" and args.n_dev == 100 and task == "pusht"
              and train in TRAIN and draw in GROUPS["support"] and mode in cfg["modes"], "Not source data")
        filename = f"{key(train, draw)}-{mode}.json"
        if not (OUT/filename).exists():
            panel.bind_cell(OUT, filename, lock, before=True)
            text = HOME/"cache/upstream"/OUT.name/filename.replace(".json", ".txt.json")
            check(not text.exists(), "Unexpected earlier run")
            print("Support", train, draw, mode, flush=True)

            def record(path, row):
                check(path == OUT/filename and cfg["runner"] == e1.sha256_file(Path(__file__)),
                      "Changed collector")
                row.update(clean_selection=lock, upstream_sha256=e1.sha256_file(text))
                panel.create(path, row)

            log = HOME/"log"/(OUT.name+"-"+filename+f"-{time.time_ns()}.txt")
            with patch.object(e1, "write_json", record), patch.object(e1, "run_cell", original), \
                    reset.registered(), log.open("x") as handle, redirect_stdout(handle):
                e1.run_cell(evaluator, args, task, train, draw, mode, policy, manifests[draw], pairs, uuid)
        return verify(OUT, filename, lock, manifests[draw], lengths, train, draw, mode)

    argv = [__file__, "--out", str(OUT), "--tasks", "pusht", "--train-seeds", *map(str, TRAIN),
            "--eval-seeds", *map(str, GROUPS["support"]), "--modes", *cfg["modes"]]
    with patch.object(e1, "run_cell", dispatch), patch.object(sys, "argv", argv):
        e1.main()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "freeze", "run", "verify"))
    parser.add_argument("--selection")
    args = parser.parse_args()
    manifests, facts, lengths = prepare()
    cfg = design(facts)
    if args.command == "check":
        print({k: facts[k] for k in ("pool", "excluded", "scaler", "selected")})
        return
    if args.command == "freeze":
        check(not OUT.exists(), "Do not overwrite locked collection")
        panel.create(OUT/"design.json", dict(design=cfg, created_ns=time.time_ns()))
        print(e1.sha256_file(OUT/"design.json"))
        return
    lock = args.selection or ""
    check(panel.selection(OUT, lock)["design"] == cfg, "Different collection setup")
    if args.command == "run":
        run(lock, cfg, manifests, lengths)
    hashes = {}
    for w in TRAIN:
        for d in GROUPS["support"]:
            for m in cfg["modes"]:
                filename = f"{key(w, d)}-{m}.json"
                verify(OUT, filename, lock, manifests[d], lengths, w, d, m)
                hashes[filename] = e1.sha256_file(OUT/filename)
    check(len(hashes) == 36 and cfg == design(prepare()[1]), "Changed sources during collection")
    result = dict(selection=lock, inputs=hashes)
    target = OUT/"verified.json"
    if args.command == "run" and not target.exists():
        panel.create(target, result)
    check(read(target) == result, "Unverified source run")
    print("Verified sources", len(hashes))


if __name__ == "__main__":
    main()
