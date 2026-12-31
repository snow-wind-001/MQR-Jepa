"""Submit calibrated TwoRoom queues before replay. All decisions are per-episode."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import multiprocessing as mp
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_room_plans as plans
from mqr.jepa import room_response as net

PHASES = ("choices", "audit", "execution", "controls")
NAMES = net.MODES+("x_first", "y_first")
VERSIONS = ("e1", "e5")
archive, native, seal, TASK = plans.archive, plans.native, plans.seal, plans.TASK


def options(audit: bool = False) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("audit", "controls", "effects", "admission", "policy") if audit else
                   ("choices", "execution"))
    p.add_argument("--version", choices=(*VERSIONS, "both"), required=True)
    p.add_argument("--part", choices=("pilot", "dev", "confirm"), required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if (a.phase in ("effects", "admission", "policy")) != (a.version == "both") or not 1 <= a.workers <= 16:
        p.error("Invalid phase, versions or worker count")
    if (a.part == "pilot") != (a.trial > 0) or a.phase == "admission" and a.part != "dev":
        p.error("Choose a separate pilot trial, admit only from development")
    return a


def folders(args) -> tuple[Path, Path]:
    data = plans.CACHE/"response"
    folder = data/f"pilot{args.trial}" if args.trial else plans.OUT/args.part
    if args.version == "both":
        return folder, data
    return folder/args.version/"response", data/(f"pilot{args.trial}" if args.trial else args.part)/args.version


def source(version: str, part: str) -> tuple:
    args = argparse.Namespace(part=part, version=version, pilot=3 if part=="pilot" else 0)
    root, data = plans.paths(args)
    cfg = read(root/"design.json")
    submission, audit = signed(root/"submitted.json"), signed(root/"audit.json")
    allocation = (root.parent if args.pilot else plans.OUT)/"allocation.json"
    check(cfg["allocation"] == sha(allocation) and cfg["version"] == version and cfg["part"] == part
          and cfg["pilot"] == args.pilot and submission["design"] == sha(root/"design.json")
          and audit["source"] == sha(root/"submitted.json") and
          len(cfg["grid"])*plans.BATCH == plans.SIZES[part] and
          cfg["grid"].keys() == submission["records"].keys() == audit["records"].keys()
          and all(sha(ROOT/k) == x for k,x in cfg["files"].items()), "Stale native rollout")
    starts = np.asarray([u for name in sorted(cfg["grid"]) for u in cfg["grid"][name]["origins"]])
    check(read(allocation)["parts"][part] == digest(starts) and plans.batches(starts,part) == cfg["grid"],
          "Unbalanced plan sources")
    if part == "confirm":
        check(cfg["gate"] == plans.allow_confirm(), "Confirmation lost admission")
    evidence = dict(allocation=sha(allocation), design=sha(root/"design.json"),
                    source=sha(root/"submitted.json"), audit=sha(root/"audit.json"))
    if version == "e5":
        check(signed(root/"layout.json") == dict(reviewer=sha(ROOT/"analysis/mqr_jepa_room_paper.py"),
              audit=evidence["audit"], inputs=evidence["source"]), "Missing paper layout review")
        evidence["layout"] = sha(root/"layout.json")
    return cfg, data, submission["records"], evidence


def load_array(src: tuple, key: str, label: str = "visible") -> dict:
    return archive.retrieve(src[1]/(key+"-"+label+".npz"),src[2][key][label])


def visible(x: dict) -> dict:
    """Remove stopped slots and all identifiers before entering the policy."""
    keys = ("history", "initial", "nominal", "first", "start_rgb", "goal_rgb")
    keep = ("query", "proposal", "queue", "measured")
    check(set(x) == {"slots", *keys, *keep}, "Unexpected decision field")
    return {**{k:x[k][x["slots"]] for k in keys}, **{k:x[k] for k in keep}}


def calibration(src: tuple) -> float:
    """Median observed free-axis slope for the frozen comparators. Fit split only."""
    check(src[0]["part"] == "fit", "Calibration leakage")
    values = []
    for key in sorted(src[2]):
        x = visible(load_array(src,key))
        if not len(x["first"]):
            continue
        image = torch.from_numpy(np.stack([x[k] for k in ("start_rgb","goal_rgb","measured")],1))
        gain = net.measure(image[:,0],image[:,2],torch.from_numpy(x["first"]))
        values.extend(gain[net.marker_response.compatible(image) & (gain > 0)].tolist())
    check(len(values)>0, "No visible markers in fit split")
    return float(np.median(values))


def method() -> dict:
    files = [Path(__file__), Path(net.__file__), Path(net.marker_response.__file__),
             ROOT/"mqr/jepa/temporal_trust.py", ROOT/"mqr/jepa/orthogonal_innovation.py",
             ROOT/"analysis/mqr_jepa_room_response.py", ROOT/"analysis/mqr_jepa_room_response_protocol.md",
             ROOT/"analysis/mqr_jepa_room_paper.py", ROOT/"analysis/mqr_jepa_marker_response.py",
             ROOT/"test_mqr_jepa_room_response.py"]
    fit = {v:source(v,"fit") for v in VERSIONS}
    return dict(names=list(NAMES), fixed={v:calibration(s) for v,s in fit.items()},
                fit={v:s[3] for v,s in fit.items()}, main="ring", draws=10000, seed=520651,
                code={str(f.relative_to(ROOT)):sha(f) for f in files})


def design(args, src) -> dict:
    rule = method()
    if args.part != "pilot":
        check(signed(plans.OUT/"policy.json") == rule, "Method changed")
    return dict(part=args.part, trial=args.trial, version=args.version, sources=src[3],
                fixed=rule["fixed"][args.version], rule=rule)


def choose(x: dict, scale: np.ndarray, fixed: float) -> dict:
    """Operate on the current caller's visible rows only. The main arm never reads fixed."""
    if not len(x["queue"]):
        return {"queue":np.empty((0,len(NAMES),25,2),dtype=np.float32)}
    t = {k:torch.from_numpy(v) for k,v in x.items()}
    def path(k: str, u: str) -> net.Path:
        return net.Path(t[k][:,0],t[k][:,2:],t[u])
    first = net.Prefix(path("initial","nominal"),t["history"],t["first"],t["start_rgb"],t["goal_rgb"])
    last = net.Query(path("query","proposal"), t["queue"], t["measured"])
    strategies = [net.revise(first,last,name,fixed=fixed if name.startswith("fixed_") else None,
        old_limit=float(np.sqrt(np.mean(scale[1]**2))) if name=="old" else None) for name in net.MODES]
    out = {name:torch.stack(entries,1).cpu().numpy() for name,entries in
           zip(net.Revision._fields,zip(*strategies,strict=True),strict=True)}
    a,b = net.order_pair(strategies[net.MODES.index("ring")].queue)
    out["queue"] = np.concatenate((out["queue"],torch.stack((a,b),1).cpu().numpy()),axis=1)
    return out


def owners(suffixes: np.ndarray) -> np.ndarray:
    """Deduplicate only identical 25-request float32 arrays for this single survivor."""
    book = {}
    return np.asarray([book.setdefault(a.tobytes(),j) for j,a in enumerate(suffixes)],np.int64)


def replay(env, db, origins: list, x: dict, decision: dict) -> dict:
    rows, slots = [], x["slots"]
    mapping = np.empty((len(slots),len(NAMES)), np.int64)
    for j,i in enumerate(slots):
        suffix = decision["queue"][j]
        seen = {}
        for k,owner in enumerate(owners(suffix)):
            if owner == k:
                commands = np.concatenate((x["first"][i],suffix[k]))
                native.reset(env,TASK,native.initial(TASK,db,origins[i]),11,int(i))
                positions = np.zeros((50,2), np.float32)
                for stop,u in enumerate(commands,1):
                    obs,_,hit,timeout,_ = env.step(u.copy())
                    check(not timeout and (stop > 25 or not hit), "Replay stopped in first stage")
                    positions[stop-1] = native.coordinates(env,TASK,obs)
                    if hit:
                        break
                seen[k] = len(rows)
                rows.append((positions,stop,hit))
            mapping[j,k] = seen[owner]
    return dict(mapping=mapping,positions=np.asarray([r[0] for r in rows],dtype=np.float32).reshape(-1,50,2),
                stops=np.asarray([r[1] for r in rows],np.int64),hits=np.asarray([r[2] for r in rows],bool))


def parents(folder: Path, spec: dict, phase: str) -> tuple:
    check(read(folder/"design.json") == spec, "Changes after design")
    known, cells = {"design":sha(folder/"design.json")}, {}
    for s in PHASES[:PHASES.index(phase) if phase in PHASES else len(PHASES)]:
        p = folder/(s+".json")
        item = signed(p)
        check(item["parents"] == known and item["cells"].keys() == spec["grid"].keys(), "Changed receipt chain")
        known[s],cells[s] = sha(p),item["cells"]
    return known,cells


def work(job: tuple) -> dict:
    """Replay a chunk of native environments in a fresh CPU worker."""
    args,src,cache,stages,keys = job
    torch.set_num_threads(1)
    if args.phase == "controls":
        from analysis import mqr_jepa_room_response as reviewer
    results = {}
    with native.simulator(TASK) as env, h5py.File(plans.DB,"r",swmr=True) as f:
        for key in keys:
            x = load_array(src,key)
            origins = src[0]["grid"][key]["origins"]
            dec = archive.retrieve(cache/"choices"/(key+".npz"),stages["choices"][key])
            path = cache/"execution"/(key+".npz")
            if args.phase == "execution":
                row = archive.retain(path,replay(env,f,origins,x,dec),args.verify)
            else:
                trace = archive.retrieve(path,stages["execution"][key])
                row = reviewer.verify_physics(env,f,origins,x,load_array(src,key,"audit"),dec,trace)
            results[key] = row
            print("Native TwoRoom",args.phase,args.version,key,flush=True)
    return results


def run(args, auditor=None) -> None:
    if args.phase in ("effects","admission","policy"):
        return auditor.aggregate(args)
    folder,cache = folders(args)
    src = source(args.version,args.part)
    cfg = dict(design(args,src),grid=src[0]["grid"])
    if args.phase == "choices":
        seal(folder/"design.json",cfg,False)
    ledger,stages = parents(folder,cfg,args.phase)
    cells = {}
    if args.phase in ("choices","audit"):
        for key in sorted(src[2]):
            x = visible(load_array(src,key))
            path = cache/"choices"/(key+".npz")
            if auditor is None:
                row = choose(x,np.array(src[0]["scale"]),cfg["fixed"])
                cells[key] = archive.retain(path,row,args.verify)
            else:
                row = archive.retrieve(path,stages["choices"][key])
                cells[key] = auditor.validate(x,np.array(src[0]["scale"]),cfg["fixed"],row)
        if auditor is not None:
            auditor.check_calibration(source(args.version,"fit"),cfg["fixed"])
    else:
        keys = sorted(src[2])
        jobs = [(args,src,cache,stages,keys[i::args.workers]) for i in range(min(len(keys),args.workers))]
        context = (ProcessPoolExecutor(max_workers=len(jobs),mp_context=mp.get_context("fork"))
                   if len(jobs)>1 else nullcontext())
        with context as pool:
            results = pool.map(work,jobs) if pool else map(work,jobs)
            for part in results:
                cells.update(part)
    check(cells.keys()==cfg["grid"].keys() and dict(design(args,src),grid=src[0]["grid"]) == cfg,
          "Incomplete or altered calibration")
    seal(folder/(args.phase+".json"),dict(parents=ledger,cells=cells),args.verify)
    print("Verified TwoRoom",args.phase,args.version,args.part,len(cells),flush=True)


if __name__ == "__main__":
    run(options())
