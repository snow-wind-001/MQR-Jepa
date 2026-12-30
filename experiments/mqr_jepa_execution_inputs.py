"""Split old UR5 recordings into per-batch fields before the two inference jobs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_ur5_inverse as inverse
from experiments import mqr_jepa_ur5_horizons as sensors
from mqr.jepa import execution_alignment as channel

sha, fit, old, prior = inverse.sha, inverse.fit, inverse.old, inverse.prior
receipt = sensors.receipt
OUT = inverse.OUT.parent / "execution"
CACHE = inverse.CACHE.parent / "execution"
SENSOR = dict(design="c56f1bc4c389b8f9c1db2ab293525cde1a3d8bf42fd158e92ecb076742657d00",
              submitted="1355e6d11658640644f17017e58eff98ab1863c4d62a69fbf6208e658a60044c",
              scores="59a48d3b01b31af0daf4ffa9bf691de106ef6b8f441115243241a695eb39f164")
SECTIONS = {"prefix": {"past", "frames", "starts"}, "goal": {"goal"},
            "given": {"u"}, "observed": {"seen"}}


def folders(pilot: bool) -> tuple[Path, Path]:
    return (CACHE/"pilot", CACHE/"pilot") if pilot else (OUT, CACHE/"native")


def parameters(pilot: bool) -> tuple:
    return (72, 80, TRAIN[:1], old.prior.VIEWS[:1]) if pilot else (80, 136, TRAIN, old.prior.VIEWS)


def heads(i: int, book: dict) -> dict:
    """Select individual batch-start fields. Never deserialize the response predictions."""
    path = sensors.OUT/f"batch-{i}.json"
    check(sha(path) == book["blocks"][str(i)]["commit"], "Changed sensor commitment")
    data = read(path)["arrays"]
    names = sorted(set(channel.HEADS.values()))
    with np.load(sensors.CACHE/"live"/f"{i}.npz", allow_pickle=False) as f:
        values = {k:f[k] for k in names}
    for name, x in values.items():
        check(digest(x) == data[name] and len(x) <= 8 and x.shape[1] == 2 and np.isfinite(x).all(),
              "Wrong sensor model")
        if i > 80:
            check(data[name] == book["blocks"][str(i-4)]["next"][name], "Future command fit")
    return values


def provenance(gpu: str) -> dict:
    for folder, seals in ((sensors.OUT,SENSOR),(prior.OUT,inverse.PREVIOUS)):
        for k, v in seals.items():
            path = folder/(k+".json")
            check(sha(path) == v, "Changed parent experiment")
            if k != "design":
                check(read(path.with_suffix(".verified.json")) == {"record":v}, "Missing parent receipt")
    files = (Path(__file__), Path(channel.__file__), ROOT/"analysis/mqr_jepa_ur5_execution_protocol.md",
             Path(inverse.__file__), Path(prior.__file__), Path(old.__file__))
    return dict(gpu=gpu, sensor=SENSOR, visual=inverse.PREVIOUS,
                files={str(p.relative_to(ROOT)): sha(p) for p in files})


def fields(data: dict, ids: np.ndarray) -> dict:
    images = data["z"][ids]
    u = data["raw"][ids]
    check(images.shape == (len(ids),11,192) and u.shape == (len(ids),50,2), "Truncated windows")
    return dict(prefix=dict(past=u[:,:25], frames=images[:,3:6], starts=data["starts"][ids]),
                goal=dict(goal=images[:,10]), given=dict(u=u[:,25:]), observed=dict(seen=images[:,6:]))


def prepare(pilot: bool, verify: bool) -> None:
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    base, cache = folders(pilot)
    start, stop, weights, views = parameters(pilot)
    spec = provenance(gpu)
    archive, _ = prior.inventory(pilot)
    sensor_book = read(sensors.OUT/"submitted.json")
    check(sensor_book["design"] == SENSOR["design"], "Displaced actuator archive")
    first = list(range(start,stop,4))
    matrices = {}
    for i in sorted({80} if pilot else set(first)):
        matrices[str(i)] = fit.retain(cache/"inputs"/f"head-{i}.npz",heads(i,sensor_book),verify)
    records = {}
    for w in weights:
        for view in views:
            data, stats = inverse.load(gpu,archive,w,view)
            label = f"{view}-s{w}"
            n, groups = old.schedule(data["starts"][:,0],start,stop)
            check(pilot or (len(n) == 558 and sum(map(len,groups)) == 351), "Incorrect episode alignment")
            data_dir = cache/"inputs"/label
            meta = records[label] = dict(stats=stats.tolist(), blocks={})
            for batch, ids in zip(["support",*map(str,first)], [n,*groups], strict=True):
                parts = fields(data,ids)
                check(all(set(parts[k]) == v for k,v in SECTIONS.items()), "Mixed inference fields")
                meta["blocks"][batch] = {k:fit.retain(data_dir/f"{batch}-{k}.npz",v,verify)
                                         for k,v in parts.items()}
            print("Separated UR5 input fields", label, len(groups), flush=True)
    manifest = dict(provenance=spec, pilot=pilot, start=start, stop=stop, heads=matrices, panels=records)
    check(provenance(gpu) == spec, "Changed parents")
    receipt.seal(base/"inputs.json",manifest,verify)
    print("Verified UR5 execution fields",len(records),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    prepare(args.pilot,args.verify)
