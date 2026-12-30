"""Bind two PushT comparisons before evaluation and run the registered native physical forks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, EVAL, check, dev_starts, digest, read, source_facts
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_local_sources as sources
from experiments import mqr_jepa_predictor_control as physical

fit, clips, e1 = physical.fit, physical.clips, physical.e1
forecast = physical.forecast
HOME = clips.HOME
E1 = clips.OUT.parents[1]/"e1_official"
PRIMARY = physical.PRIMARY
ARMS = ("frozen", PRIMARY, "multi_ring_off", "multi_ring_swap", "multi_ring_reset",
        "multi_last", "multi_commuting", "multi_gru", "multi_linear")
GROUPS = ("pilot", "published", "novel")
DRAWS = sources.GROUPS["reserve"][:24]
PROTOCOL = ROOT/"analysis/mqr_jepa_predictor_confirmation_protocol.md"
PRIOR = physical.OUT/"outcomes.json"


def directory(group: str, pilot: Path | None = None) -> Path:
    check(group in GROUPS and (group == "pilot") == (pilot is not None), "Wrong panel name")
    if group == "pilot":
        check(HOME/"cache" in pilot.resolve().parents, "Pilot must be isolated")
        return pilot.resolve()
    return clips.OUT/("confirmation-"+group)


def versions() -> dict:
    files = [Path(__file__), PROTOCOL, PRIOR, Path(sources.__file__), sources.PROTOCOL,
             ROOT/"experiments/mqr_jepa_predictor_published.py",
             ROOT/"analysis/mqr_jepa_predictor_confirmation.py",
             ROOT/"test_mqr_jepa_predictor_confirmation.py"]
    return {**physical.versions(), **{str(f.relative_to(ROOT)):e1.sha256_file(f) for f in files}}


def origins(archive, paths: dict, metadata: dict, excluded: set[int]) -> dict:
    """Read the chosen 24 groups only, bound to an existing 4,852-source scaler."""
    length, offsets = (archive[k][:].ravel().astype(np.int64) for k in ("ep_len","ep_offset"))
    facts = {}
    seen = set(excluded)
    for d in DRAWS:
        path = paths[d]
        item = read(path)
        selected = item["splits"]["test"]
        check(len(set(selected)) == len(selected) == 100 and seen.isdisjoint(selected)
              and metadata["draws"][str(d)] == e1.sha256_file(path), "Reused or changed episode")
        seen.update(selected)
        starts = dev_starts(selected, length, 100, d)
        u = np.zeros((100,5,2), dtype=np.float32)
        for i,(episode,start) in enumerate(starts):
            if start:
                j, k = int(offsets[episode])+start, min(start,5)
                u[i,-k:] = np.nan_to_num(archive["action"][j-k:j])
        facts[str(d)] = dict(starts=starts, initial_history_sha256=digest(u),
                             action_statistics_sha256=metadata["scale"], manifest_sha256=e1.sha256_file(path))
    check(len(seen) == len(excluded)+2400 and len(DRAWS) == 24
          and len({d+i for d in DRAWS for i in range(100)}) == 2400, "Incorrect confirmation size")
    return facts


def public_name(weight: int, draw: int, mode: str = "direct") -> str:
    return f"official-pusht-s{weight}-e{draw}-{mode}.json"


def setup(group: str) -> dict:
    """No condition or hardware can select different subjects or settings after registration."""
    import h5py
    import hdf5plugin  # noqa: F401
    check(group in GROUPS, "Unknown group")
    previous = read(PRIOR)
    check(previous["positive_both"] and previous["primary"] == PRIMARY
          and previous["receipts"] == e1.sha256_file(physical.OUT/"receipts.json")
          and all(v["frozen"][PRIMARY]["successes"] > v["frozen"]["frozen"]["successes"]
                  for v in previous["summary"].values()), "Development gate failed")
    records, _, manifest = forecast.training()
    fitted = [i for i,t in manifest["windows"]]
    check(len(set(fitted)) == 4852, "Unexpected fitting set")
    n, weights, draws = (12,(3072,),(32171,)) if group == "pilot" else (100,TRAIN,EVAL)
    original, assignment = {}, None
    if group == "novel":
        paths, assignment, earlier = sources.prepare()
        check(sorted(fitted) == read(paths[DRAWS[0]])["splits"]["train"]
              and assignment["groups"]["reserve"][:24] == list(DRAWS), "Wrong normalization pool")
        excluded = set(fitted)
        excluded.update(e for r in earlier.values() for e,_ in r["starts"])
        public = source_facts(HOME,"pusht","official",100,list(EVAL))
        excluded.update(e for r in public.values() for e,_ in r["starts"])
        excluded.update(r["source"] for rows in previous["records"].values() for r in rows)
        draws = DRAWS
        with h5py.File(clips.SOURCE, "r") as archive:
            facts = origins(archive, paths, assignment, excluded)
    else:
        split = "dev" if group == "pilot" else "official"
        facts = {str(k):v for k,v in source_facts(HOME,"pusht",split,n,list(draws)).items()}
        if group == "published":
            for w in weights:
                for d in draws:
                    key = public_name(w,d)
                    original[key] = e1.sha256_file(E1/key)
    ids = [e for r in facts.values() for e,_ in r["starts"]]
    check(len(ids) == n*len(draws) and set(fitted).isdisjoint(ids), "Overlap with adapter data")
    return dict(group=group, weights=list(weights), draws=list(draws), arms=list(ARMS), primary=PRIMARY,
                n=n, origins=len(set(ids)), original=original, assignments=assignment, inputs=facts,
                world=["direct",PRIMARY] if group != "novel" else [],
                variants={k:asdict(forecast.VARIANTS[k]) for k in ARMS},
                checkpoints={str(w):records["weights"][str(w)]["weights"] for w in weights},
                code=versions(), parent=panel.sources(), runtime=panel.environment())


def bind(folder: Path, group: str, lock: str) -> dict:
    registered = panel.selection(folder,lock)
    check(registered["design"] == setup(group), "Frozen design, sources or inputs changed")
    return registered["design"]


def normalization(archive, spec: dict):
    from sklearn.preprocessing import StandardScaler
    actions = archive["action"][:]
    if spec["group"] != "published":
        name = f"local-split-pusht-{DRAWS[0]}.json" if spec["group"] == "novel" else "dev-v2-pusht-400.json"
        train = read(HOME/"cache"/name)["splits"]["train"]
        actions = actions[np.isin(archive["episode_idx"][:].ravel(), train)]
    result = StandardScaler().fit(actions[np.isfinite(actions).all(1)])
    stats = digest(np.stack([result.mean_, result.scale_]))
    check(all(s["action_statistics_sha256"] == stats for s in spec["inputs"].values()), "Scaler mismatch")
    return result


def validate_execution(name: str, x: dict, receipt: dict, previous: dict, rows: dict) -> None:
    base = x if name == "frozen" else previous["frozen"]
    ring = x if name == PRIMARY else previous.get(PRIMARY)
    physical.prefix_checks(name,x,base,ring)
    physical.replan_check(name,receipt,x,rows,base,ring)
    if name == "frozen":
        return
    check(receipt["calls"][0]["inputs"] == rows["frozen"]["receipt"]["calls"][0]["inputs"],
          "Changed first decision inputs")
    if name == "multi_ring_off":
        check(receipt == rows["frozen"]["receipt"], "Disable did not restore the unmodified solver")
    if name == "multi_ring_reset":
        check(np.array_equal(x["first"][:, :2],ring["first"][:, :2])
              and np.array_equal(x["prefix"][:12],ring["prefix"][:12]), "Premature memory effect")
        if (len(receipt["calls"]) == 2 and np.array_equal(x["slots"],ring["slots"])
                and receipt["calls"][1]["inputs"] == rows[PRIMARY]["receipt"]["calls"][1]["inputs"]):
            check(np.array_equal(x["second"][:, :2],ring["second"][:, :2]), "Premature replan effect")


def cache(folder: Path, key: str, name: str) -> Path:
    return clips.CACHE/folder.name/key/(name+".npz")


def collect(folder: Path, spec: dict, w: int, draw: int, model, nets: dict,
            archive, processor, scaler, pool, verify: bool) -> dict:
    fact = spec["inputs"][str(draw)]
    source = physical.camera.inputs(archive,fact["starts"])
    check(digest(source[-1]) == fact["initial_history_sha256"], "Wrong expert history")
    scale = np.stack([scaler.mean_, scaler.scale_])
    key = f"s{w}-e{draw}"
    previous, rows = {}, {}
    for name in ARMS:
        branch = forecast.VARIANTS[name]
        net = nets[branch.trained]
        def solver(rgb, goal, issued):
            return physical.solve(model,net,branch,processor,scaler,rgb,goal,issued)
        receipt, x = physical.fork(solver,source,draw,scale,pool)
        validate_execution(name,x,receipt,previous,rows)
        if name == "frozen" and spec["group"] == "published":
            physical.check_baseline(read(E1/public_name(w,draw)),receipt,x)
        info = dict(receipt=receipt, arrays=fit.retain(cache(folder,key,name),x,verify))
        clips.save(folder/"native"/key/(name+".json"),info,verify)
        rows[name],previous[name] = info,x
    print("Verified native forks" if verify else "Committed native forks",spec["group"],key,flush=True)
    return dict(weight=w,draw=draw,arms=rows,origins=fact["starts"],scale=scale.tolist())


def native(folder: Path, group: str, selection: str, workers: int, verify: bool) -> None:
    gpu = e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    spec = bind(folder,group,selection)
    check(gpu == spec["runtime"]["gpu"] and 1 <= workers <= 12, "Sensor or worker budget")
    receipts, _, _ = forecast.training()
    _, processor = forecast.tokens.preprocess()
    cells = {}
    with h5py.File(clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        scaler = normalization(archive,spec)
        for w in spec["weights"]:
            model = fit.checkpoint(w,receipts["weights"][str(w)])
            nets = forecast.networks(w)
            signatures = [fit.hashes(m) for m in (model,*nets.values())]
            for draw in spec["draws"]:
                key = f"s{w}-e{draw}"
                cells[key] = collect(folder,spec,w,draw,model,nets,archive,processor,scaler,pool,verify)
                check(signatures == [fit.hashes(m) for m in (model,*nets.values())], "Changed parameters")
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == bind(folder,group,selection), "Changed native run")
    clips.save(folder/"receipts.json",dict(selection=selection,cells=cells),verify)
    print("Verified native panel",group,len(cells),len(ARMS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","run"))
    parser.add_argument("group",choices=GROUPS)
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--selection")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    path = directory(args.group,args.pilot)
    if args.command == "freeze":
        check(not args.selection and not args.verify and not path.exists(), "Prior registration exists")
        panel.create(path/"design.json",dict(design=setup(args.group),created_ns=time.time_ns()))
        print("Selection",e1.sha256_file(path/"design.json"),flush=True)
    else:
        check(bool(args.selection), "Require the registered selection")
        native(path,args.group,args.selection,args.workers,args.verify)
