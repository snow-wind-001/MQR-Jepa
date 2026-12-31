"""Commit matched, camera-only Direct observations in the original TwoRoom environment."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_e5_runtime as paper


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("e1", "e5"), required=True)
    parser.add_argument("--part", choices=("pilot", "fit", "probe", "dev", "confirm"), required=True)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    paper.require((args.part == "pilot") == (args.pilot > 0) and args.pilot >= 0, "Specify a pilot number for wiring")
    return args


if __name__ == "__main__":
    flags = options()
    if flags.version == "e5":
        gpu, rt = paper.device(), paper.start()

from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_temporal_counts import BASE, signed
from experiments import mqr_jepa_coast_plans as direct
from experiments import mqr_jepa_predictor_fusion as archive
from mqr.jepa import marker_response as marker

TASK = "tworoom"
SIZES = {"pilot":96, "fit":1536, "probe":768, "dev":768, "confirm":3072}
SEED, BATCH = 925861, 32
OUT = BASE/"e1_development/room"
src, inputs, native = direct.sources, direct.old, direct.native
sha, seal = src.sha, src.seal
CACHE = src.HOME/"cache/room"
DB = src.HOME/"datasets/tworoom.h5"


def paths(args) -> tuple[Path,Path]:
    if args.pilot:
        folder = CACHE / f"pilot{args.pilot}" / args.version
        return folder, folder/"arrays"
    return OUT / args.part / args.version, CACHE / args.part / args.version


def split(pool: np.ndarray, lengths: np.ndarray, used: set[int]) -> dict:
    """One random start per unused training trajectory. No recycling between parts."""
    check(pool.shape == (inputs.POOL[TASK],2) and np.all(pool[:,1]==-1)
          and set(pool[:,0]) >= used and len(np.unique(pool[:,0]))==len(pool)
          and pool[:,0].min()>=0 and pool[:,0].max()<len(lengths), "Different pool")
    free = np.asarray(sorted(set(pool[:,0])-used),np.int64)
    need = sum(SIZES.values())
    check(len(free)>=need and np.all(lengths[free]>25), "Insufficient eligible trajectories")
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(free)[:need]
    starts = np.column_stack((ids,rng.integers(0,lengths[ids]-25)))
    parts, offset = {},0
    for name,n in SIZES.items():
        parts[name] = starts[offset:offset+n]
        offset += n
    return parts


def allocation() -> tuple:
    with h5py.File(DB,"r",swmr=True) as f:
        lengths = f["ep_len"][:].astype(np.int64)
    pool = inputs.pool(TASK,lengths)
    old, pilot = [inputs.allocate(pool,lengths,TASK,p) for p in (False, True)]
    previous = inputs.OUT / TASK / "inputs"
    check(read(previous/"design.json")["origins"] == old.tolist()
          and signed(previous/"submitted.json")["design"] == sha(previous/"design.json")
          and signed(previous/"audit.json")["source"] == sha(previous/"submitted.json"), "Previous sources changed")
    used = set(np.r_[old[:,0],pilot[:,0]])
    check(len(used)==1936, "Duplicated old samples")
    for label in ("e1_temporal", "e5_causal"):
        table = signed(BASE/label/"mesa/audit-tworoom.json")
        ids = {e for item in table["cells"].values() for e,_ in item["starts"]}
        check(len(ids) == 295 and ids.isdisjoint(pool[:,0]), "Published trajectories in training pool")
    groups = split(pool,lengths,used)
    design = dict(lengths=digest(lengths), pool=digest(pool), excluded=digest(np.array(sorted(used))),
                  seed=SEED, sizes=SIZES, parts={k:digest(x) for k,x in groups.items()},
                  protocol=sha(ROOT/"analysis/mqr_jepa_room_plans_protocol.md"))
    return design,groups


def allow_confirm() -> str:
    p = OUT/"admission.json"
    data = signed(p)
    check(data["advance"] is True and data["split"] == sha(OUT/"allocation.json")
          and data["results"] == sha(OUT/"dev/effects.json") and signed(OUT/"dev/effects.json")["advance"]
          and data["method"] == sha(OUT/"policy.json"), "No registered development gate")
    return sha(p)


def batches(starts: np.ndarray, part: str) -> dict:
    check(len(starts)==SIZES[part] and len(starts) % (BATCH*len(TRAIN)) == 0, "Unbalanced group")
    return {f"{part}-{i:03}": dict(weight=TRAIN[i%len(TRAIN)], origins=g.tolist())
            for i,g in enumerate(starts.reshape(-1,BATCH,2))}


def design(args, gpu: str) -> dict:
    allocation_record, groups = allocation()
    file = (CACHE/f"pilot{args.pilot}" if args.pilot else OUT)/"allocation.json"
    if file.exists() or args.verify:
        check(read(file) == allocation_record, "Changed recording split")
    else:
        try:
            seal(file, allocation_record, False)
        except FileExistsError:
            check(read(file) == allocation_record, "Competing split")
    gate = allow_confirm() if args.part=="confirm" else None
    model = (dict(runtime=paper.fingerprint(), shards=[paper.shard(TASK,w) for w in TRAIN])
             if args.version=="e5" else dict(runtime=inputs.e1.runtime_hashes(),manifest=sha(src.HOME/"meta/e1_MANIFEST.json")))
    code = [Path(__file__), ROOT/"analysis/mqr_jepa_room_plans.py", ROOT/"test_mqr_jepa_room_plans.py",
            ROOT/"analysis/mqr_jepa_temporal_replan.py", ROOT/"analysis/mqr_jepa_coast_plans.py",
            ROOT/"analysis/mqr_jepa_e5_study.py", ROOT/"analysis/mqr_jepa_marker_response.py",
            ROOT/"analysis/mqr_jepa_secant_physics.py", ROOT/"experiments/mqr_jepa_e5_control.py"]
    code += [Path(m.__file__) for m in (src,inputs,direct,marker,direct.fork,native,archive,paper)]
    return dict(allocation=sha(file), gate=gate, part=args.part, version=args.version, pilot=args.pilot,
                model=model, gpu=gpu, torch=str(torch.__version__), scale=inputs.stats(TASK).tolist(),
                grid=batches(groups[args.part],args.part), files={str(p.relative_to(ROOT)):sha(p) for p in code})


def frozen(args, rt, weight):
    if args.version=="e5":
        return direct.e5.frozen(rt,TASK,weight)
    return direct.fork.kernel.load_model(rt.eval,TASK,weight)


def advance(env, u: np.ndarray, begin: int, evidence: dict, i: int) -> np.ndarray | None:
    """Simulate one 25-command queue. Do not return in-between observations."""
    for n,command in enumerate(u, begin+1):
        obs,_,hit,done,_ = env.step(command.copy())
        check(not done, "Unexpected native truncation")
        evidence["positions"][i,n-1] = native.coordinates(env,TASK,obs)
        evidence["stop"][i] = n
        if n%5 == 0:
            image = env.render().copy()
            j = n//5-1
            evidence["image"][i,j] = digest(image)
            evidence["tracks"][i,j] = marker.detect(image[None])[0]
        if hit:
            evidence["hit"][i] = True
            return None
    return image


@torch.inference_mode()
def collect(args, model, pre, env, f, scale: np.ndarray, origins: list) -> tuple:
    rgb,goal,past = inputs.visible(f,origins,2)
    plan,log = direct.solve(args.version,model,pre,rgb,goal,past)
    first = direct.inverse_transform(plan["nominal"],scale)
    n = len(origins)
    labels = dict(positions=np.zeros((n,50,2),np.float32), image=np.full((n,10),"",dtype="U64"),
                  tracks=np.zeros((n,10,8)), stop=np.zeros(n,np.int64), hit=np.zeros(n,bool))
    active, frames = [],[]
    for i,origin in enumerate(origins):
        native.reset(env,TASK,native.initial(TASK,f,origin),11,i)
        frame = advance(env,first[i],0,labels,i)
        if frame is not None:
            active.append(i)
            frames.append(frame)
    slots = np.asarray(active,np.int64)
    current = np.stack(frames) if frames else rgb[:0]
    check(np.array_equal(slots,direct.alive(labels["hit"],labels["stop"])), "Lost live rows")
    if active:
        branch,last = direct.solve(args.version,model,pre,current,goal[slots],first[slots,-5:])
        actual = direct.inverse_transform(branch["nominal"],scale)
    else:
        branch,last,actual = {k:v[:0] for k,v in plan.items()}, {}, first[:0]
    visible = dict(history=past, initial=plan["seen"], nominal=plan["nominal"], first=first,
                   slots=slots, query=branch["seen"], proposal=branch["nominal"], queue=actual,
                   start_rgb=marker.detect(rgb), goal_rgb=marker.detect(goal),
                   measured=marker.detect(current) if active else np.zeros((0,8)))
    snapshots = dict(first=digest(rgb), target=digest(goal), observed=digest(current))
    for k,i in enumerate(active):
        native.reset(env,TASK,native.initial(TASK,f,origins[i]),11,i)
        for command in first[i]:
            check(not any(env.step(command.copy())[2:4]), "Stopped during repeated prefix")
        check(digest(env.render())==digest(current[k]), "Different replanning image")
        advance(env,actual[k],25,labels,i)
    return dict(first=log,second=last,images=snapshots),visible,labels


def execute(args, gpu, rt, reviewer=None) -> None:
    import cv2
    cv2.setNumThreads(1)
    folder,cache = paths(args)
    spec = design(args,gpu)
    if reviewer is None:
        seal(folder/"design.json",spec,False)
    else:
        check(read(folder/"design.json")==spec, "Model, inputs or code changed")
        submitted = signed(folder/"submitted.json")
        check(submitted["design"]==sha(folder/"design.json") and submitted["records"].keys()==spec["grid"].keys(),
              "Incomplete Direct records")
    records = {}
    scale = np.asarray(spec["scale"])
    pre = (direct.processor(args.version,rt,scale) if reviewer is None
           else rt.utils.get_img_preprocessor("pixels","pixels",224))
    with direct.math_mode(args.version), h5py.File(DB,"r",swmr=True) as f, native.simulator(TASK) as env:
        for w in TRAIN:
            with frozen(args,rt,w) as model:
                for k,job in spec["grid"].items():
                    if w != job["weight"]:
                        continue
                    if reviewer is None:
                        calls,obs,labels = collect(args,model,pre,env,f,scale,job["origins"])
                        records[k] = dict(calls=calls, visible=archive.retain(cache/(k+"-visible.npz"),obs,args.verify),
                                          audit=archive.retain(cache/(k+"-audit.npz"),labels,args.verify))
                    else:
                        r = submitted["records"][k]
                        obs,labels = (archive.retrieve(cache/(k+"-"+s+".npz"),r[s]) for s in ("visible","audit"))
                        records[k] = reviewer(args.version,model,pre,env,f,scale,job["origins"],r["calls"],obs,labels)
                    print("Validated TwoRoom", args.version, k, flush=True)
    check(design(args,gpu)==spec and records.keys()==spec["grid"].keys(), "Incomplete plan grid")
    source = dict(design=sha(folder/"design.json")) if reviewer is None else dict(source=sha(folder/"submitted.json"))
    seal(folder/("submitted.json" if reviewer is None else "audit.json"),dict(records=records,**source),args.verify)
    print("Verified TwoRoom Direct", args.version, args.part, len(records), flush=True)


if __name__ == "__main__":
    if flags.version=="e1":
        gpu,rt = direct.boot(flags.version)
    execute(flags,gpu,rt)
