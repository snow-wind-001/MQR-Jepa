"""Fit equal-width object predictors with matched nominal worlds and paired path effects."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_contact_pairs as data
from experiments import mqr_jepa_state_fit as state
from mqr.jepa import paired_path_loss as model
from mqr.jepa import patch_motion as pm

old,archive,seal = data.baseline,data.archive,data.seal
VARIANTS = {"ring":"local_ring","uniform":"local_ring","span":"local_ring","gru":"local_gru",
            "last":"local_last","plane":"local_plane","sum":"local_sum",
            "path":"path_ring","global":"global_ring"}
STEPS = 1024


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=int,default=0)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--resume",action="store_true")
    a = p.parse_args()
    check(a.pilot>=0,"Positive pilot required")
    return a


def paths(pilot: int) -> tuple[Path,Path]:
    a,b = data.paths(0)
    if pilot:
        p = b/"fit"/f"trial{pilot}"
        return p,p/"arrays"
    return a/"fit",b/"fit"


def panel(pilot: int, gpu: str) -> tuple:
    t = int(bool(pilot))
    root,cache = data.paths(t)
    pairs = data.sources(t)[0]
    packet = signed(root/"submitted.json")
    audit = signed(root/"audit.json")
    windows = old.tape.inventory()
    check(pairs==read(root/"design.json") and packet["design"]==sha(root/"design.json")
          and audit["submitted"]==sha(root/"submitted.json") and windows["gpu"]==gpu,
          "Unverified pair inputs")
    files = (Path(__file__),Path(model.__file__),Path(state.__file__),Path(state.sr.__file__),
             Path(old.__file__),Path(old.tape.__file__),Path(pm.__file__),Path(old.od.__file__),
             ROOT/"mqr/jepa/zero_fusion.py",Path(archive.__file__),old.OUT/"windows.json",
             old.motion.rgb.OUT/"measurements.json",ROOT/"analysis/mqr_jepa_tangent_fit.py",
             ROOT/"analysis/mqr_jepa_tangent_fit_protocol.md",ROOT/"test_mqr_jepa_tangent_fit.py",
             ROOT/"analysis/mqr_jepa_state_reference.py",ROOT/"analysis/mqr_jepa_object_reference.py")
    spec = dict(pilot=pilot,device=gpu,paired=sha(root/"audit.json"),variants=VARIANTS,
                weights=[0] if pilot else list(TRAIN),steps=4 if pilot else STEPS,
                files={str(p.relative_to(ROOT)):sha(p) for p in files})
    return spec,pairs,windows,packet,cache


def palette(support: list[int], colors: list) -> list:
    """Recompute camera colors after removing the outer paired recordings."""
    rgb = old.motion.rgb.rgb
    plan, samples = rgb.sources()
    indices = np.array([j for j in support if j<64])
    check(len(indices)==47,"Wrong calibration split")
    z = samples["fit-000"]
    x = rgb.image_block("fit-000",z["pixels"])[indices][:,[0,5,10]].copy()
    u = rgb.data.clips.load(rgb.data.CACHE/"command/fit-000.npy",z["command"])[indices]
    mean,std = (np.asarray(plan["normalization"][k]) for k in ("mean","std"))
    motion = (u.reshape(len(x),2,25,2).astype(float)*std+mean).sum(2)
    bins = rgb.region.centers(x)
    features = rgb.region.Segmenter(bins).sequence(x)
    result = rgb.region.assign(bins,features,motion)
    chosen = bins[list(result.order)].tolist()
    check(chosen==colors[:2],"Refit changed color extraction")
    return chosen


def ordinary(w: int, bundle: tuple, part: str="fit") -> tuple:
    spec,pairs,windows,_,_ = bundle
    pilot = bool(spec["pilot"])
    traces = old.episode_arrays(w,part,windows,pilot)
    if part=="fit":
        idx = np.array(pairs["support"])
        if pilot:
            idx = idx[idx<len(traces[0])]
        traces = tuple(x[idx] for x in traces)
    else:
        check(not pilot and part=="evaluation" and len(traces[0])==371,"Unexpected evaluation data")
    return traces


def movement(observations: np.ndarray, actions: np.ndarray) -> pm.Motion:
    """One support-only, physical-unit two-term visual motion calibration."""
    x = torch.from_numpy(observations[:,:,0]).double().cuda()
    u = torch.from_numpy(actions).double().cuda()
    examples = pm.examples(u,x[:,:,:2],x[:,:,7]>0.)
    coefficients = pm.fit(examples,"boundary")
    return pm.Motion(*coefficients.tolist())


def paired(w: int, bundle: tuple, part: str) -> dict:
    spec,pairs,_,packet,cache = bundle
    rows = []
    for k,v in pairs["partition"].items():
        if v["weight"]==w and k.startswith(part+"-"):
            rows.append(archive.retrieve(cache/(k+".npz"),packet["records"][k]))
    check(bool(rows) and len(rows)==(1 if spec["pilot"] else
          {"fit":20,"validation":4,"diagnostic":16}[part]),"Wrong assigned contact count")
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def convert(data: model.Samples) -> model.Samples:
    return model.Samples(data.path.float(),data.world.float(),data.pose.float(),data.valid)


def training(w: int, bundle: tuple) -> tuple:
    raw = ordinary(w,bundle)
    motion = movement(*raw[:2])
    actual = old.windows(*(torch.from_numpy(x).cuda() for x in raw),motion)
    ok = actual.initial&actual.valid.any(1)
    x = model.Samples(actual.path[ok,None],actual.dz[ok],actual.target[ok,None],actual.valid[ok,None])
    branches = paired(w,bundle,"fit")
    y = model.observed_pairs(**{k:torch.from_numpy(v).cuda() for k,v in branches.items()},response=motion)
    rms = float(x.world.double().square().mean().sqrt())
    summary = dict(weight=w,scale=rms,motion=[motion.slope,motion.boundary],windows=len(x.path),
                   labels=(y.valid[:,1]&y.valid[:,2]).sum(0).tolist(),ordinary=digest(ok.cpu().numpy()),
                   recordings=len(raw[0]),pairs=len(y.path))
    return x,convert(y),summary


def schedule(weight: int, ordinary: int, pairs: int, steps: int) -> tuple:
    if min(ordinary,pairs)<1 or steps<4 or weight not in TRAIN:
        raise ValueError("Nonempty supports and four or more updates required")
    g = np.random.default_rng(197806+weight)
    return g.integers(ordinary,size=(steps,128)),g.integers(pairs,size=(steps,32))


def config(name: str) -> tuple:
    if name not in VARIANTS:
        raise ValueError("Unknown intervention loss")
    return (1. if name=="span" else 1./16.), (0. if name=="uniform" else 1.)


def optimize(net, samples: tuple, plan: tuple, name: str) -> np.ndarray:
    first,second = samples
    a,b = (torch.from_numpy(x).cuda() for x in plan)
    epsilon,weight = config(name)
    unit,reflect = a.new_tensor([1.,0.],dtype=torch.float32),a.new_tensor([1.,-1.],dtype=torch.float32)
    i,j = a[0].clone(),b[0].clone()
    params = list(net.parameters())
    opt = torch.optim.AdamW(params,lr=.002,weight_decay=.001,capturable=True,fused=True)
    def update():
        opt.zero_grad(set_to_none=True)
        loss,values = model.objective(net,first.select(i),second.select(j),epsilon,weight,unit,reflect)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        return torch.cat((values,loss.detach()[None],norm.detach()[None]))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    log = unit.new_empty(len(a),5)
    with torch.cuda.stream(stream):
        for step in range(len(a)):
            i.copy_(a[step])
            j.copy_(b[step])
            if step<3:
                log[step].copy_(update())
            else:
                if step==3:
                    with torch.cuda.graph(graph,stream=stream):
                        result = update()
                graph.replay()
                log[step].copy_(result)
    torch.cuda.current_stream().wait_stream(stream)
    trace = log.cpu().numpy()
    states = [int(p["step"].item()) for p in opt.state.values()]
    check(len(states)==len(params) and set(states)=={len(a)} and np.isfinite(trace).all(),
          "Incorrect update count or unstable training")
    return trace


def main() -> None:
    args = options()
    gpu = archive.bind()
    root,cache = paths(args.pilot)
    bundle = panel(args.pilot,gpu)
    spec,pairs = bundle[:2]
    seal(root/"design.json",spec,False)
    colors = palette(pairs["support"],pairs["colors"])
    parent = sha(root/"design.json")
    results = {}
    for w in spec["weights"]:
        ordinary,branches,metadata = training(w,bundle)
        plan = schedule(w,len(ordinary.path),len(branches.path),spec["steps"])
        common = dict(parent=parent,info=metadata,samples=[digest(x) for x in plan])
        expected = None
        for name,kind in VARIANTS.items():
            key = f"{w}-{name}"
            net = state.build(w,kind,metadata["scale"],"cuda:0")
            initial = archive.hashes(net)
            if expected is None:
                expected = initial
            state.common(initial,expected)
            file = root/(key+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            if not (args.resume and ready.exists()):
                trace = optimize(net,(ordinary,branches),plan,name)
                final = archive.retain(cache/key/"net.npz",archive.state(net),args.verify)
                logs = archive.retain(cache/key/"logs.npz",dict(trace=trace),args.verify)
                seal(file,dict(**common,name=name,kind=kind,initial=initial,final=final,logs=logs),args.verify)
            record = signed(file) if args.verify else read(file)
            check(all(record[k]==v for k,v in common.items()) and record["initial"]==initial
                  and record["kind"]==kind and record["name"]==name,"Changed training contract")
            results[key] = sha(file)
            del net
            gc.collect()
            print("Fitted contact derivative",key,flush=True)
    check(spec==panel(args.pilot,gpu)[0],"Different source at completion")
    seal(root/"submitted.json",dict(parent=parent,colors=colors,records=results),args.verify)


if __name__=="__main__":
    main()
