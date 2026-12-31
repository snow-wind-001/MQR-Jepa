"""Before-update predictions across four independent recorded PushT histories."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import sha,signed
from analysis import mqr_jepa_video_memory as old
from experiments import mqr_jepa_video_memory as video
from mqr.jepa import video_pairs as pair

vm,archive,seal = video.vm,video.archive,video.seal
SHORT = ("current", "previous")
LINEAR = ("total", "blocks", "full")
MODES = video.MODES + SHORT + ("lewm", "hold") + LINEAR + tuple("smooth_"+k for k in LINEAR)
TIMES = (1,3,5)


def paths(pilot: int) -> tuple:
    if pilot:
        folder = video.source.CACHE/"pairs"/f"trial{pilot}"
        return folder,folder/"arrays"
    return video.source.OUT/"pairs",video.source.CACHE/"pairs"


def source(pilot: int, gpu: str) -> tuple:
    trial = int(bool(pilot))
    spec, table, videos = video.inputs(trial,gpu)
    root,cache = video.paths(trial)
    report = signed(root/"submitted.json")
    check(spec==read(root/"design.json") and report["design"]==sha(root/"design.json")
          and signed(root/"audit.json")["submitted"]==sha(root/"submitted.json"),"Unverified video models")
    rows,order,batch = pair.quartets(table["starts"],4 if trial else 80)
    check(len(rows)==(3 if trial else 59),"Unexpected common offsets")
    files = (Path(__file__), Path(pair.__file__), Path(old.__file__), Path(video.__file__),
             ROOT/"analysis/mqr_jepa_video_pairs.py",ROOT/"analysis/mqr_jepa_video_pairs_protocol.md",
             ROOT/"test_mqr_jepa_video_pairs.py")
    design = dict(gpu=gpu,pilot=pilot,models=sha(root/"audit.json"),names=list(MODES),
                  times=list(TIMES),seeds=spec["seeds"],views=spec["views"],
                  rows=rows.tolist(),order=order.tolist(),batch=batch.tolist(),
                  files={str(p.relative_to(ROOT)):sha(p) for p in files})
    return design,table,videos,(root,cache,report)


def known(video_data: dict, table: dict, cut: int) -> tuple:
    """Shared support scaling, factual training contexts and targets. No query scores."""
    z,prior,roll = [torch.from_numpy(video_data[k]).cuda() for k in ("z","prior","rollout")]
    commands = torch.from_numpy(table["actions"]).cuda()
    past, seen, future = z[:,:6].contiguous(),commands[:,:5].contiguous(),commands[:,5:].contiguous()
    ctx = vm.context(past,seen,prior,future,roll)
    labels = z[:,6:]-z[:,5:6]
    scale = vm.fit_scale(ctx.subset(slice(cut)),labels[:cut])
    return (past,seen,prior,future),vm.prepare(ctx,scale),labels,scale


@torch.no_grad()
def scenarios(model, histories: tuple, layout: tuple, scale) -> tuple:
    """Each invocation of imagine is conditional on one past and one command only."""
    a,b = pair.schedule(*layout)
    ids, opt = (torch.from_numpy(x).cuda() for x in (a,b))
    past, applied, prior, action = histories
    z,u,c = past[ids],applied[ids],action[opt]
    p = torch.cat([video.source.imagine(model,z[j:j+128],u[j:j+128],c[j:j+128])
                   for j in range(0,len(z),128)])
    ctx = vm.prepare(vm.context(z,u,prior[ids],c,p),scale)
    return ctx,p-z[:,5:6]


def controls(applied: torch.Tensor, commands: torch.Tensor, target: torch.Tensor, cut: int, rows: np.ndarray,
             order: np.ndarray) -> dict:
    """Action-only alternatives and the two-dimensional support motion subspace."""
    previous, ids = [torch.from_numpy(x).cuda() for x in pair.schedule(rows,order)]
    gain = pair.smoothness(applied[previous], commands[ids])
    out = {}
    for name in LINEAR:
        predictions, bases = [],[]
        for t in TIMES:
            features = pair.features(commands,t,name)
            prediction,w = pair.fit_motion(features[:cut],target[:cut,t-1],features[ids])
            predictions.append(prediction)
            if name=="total":
                check(int(torch.linalg.matrix_rank(w))==2,"Collapsed motion readout")
                bases.append(w)
        values = torch.stack(predictions,1)
        out[name] = values.cpu().numpy()
        out["smooth_"+name] = (values*gain).cpu().numpy()
        if name=="total":
            out["directions"] = torch.stack(bases).cpu().numpy()
    return out


def restore(src: tuple, key: str, view: str, batch: int):
    base,cache = old.submitted(*src,view,key)
    item = base["batches"][batch]
    w = archive.retrieve(cache/str(batch)/"before.npz",item["weights"])
    net = vm.Predictor(base["arm"]).eval().requires_grad_(False).cuda()
    net.load_state_dict({k:torch.from_numpy(v) for k,v in w.items()})
    return net,item


@torch.no_grad()
def submit_legacy(src: tuple, seed: int, view: str, batch: int, cut: tuple, queries, scale) -> dict:
    results = {}
    for name in vm.ARMS:
        net, record = restore(src,f"{seed}-{name}",view,batch)
        check(cut==(record["first"],record["stop"]),"Stale online version")
        results[name] = net(queries)
        if name=="ring":
            for mode in vm.INTERVENTIONS:
                results[mode] = net(queries,mode)
            frozen,_ = restore(src,f"{seed}-ring",view,0)
            results["fixed"] = frozen(queries)
    return {k:(y[:,::2]*scale.target).cpu().numpy() for k,y in results.items()}


def train_current(seed: int, ids: np.ndarray, pilot: int, x, target, query, scale, layout: np.ndarray,
                  save: Path, verify: bool, *, previous: bool) -> dict:
    """A matched-width predictor trained with no event history or past-dependent rollout."""
    torch.manual_seed(11723+seed)
    net = vm.Predictor("ring").cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,foreach=False)
    spans = video.batches(ids,pilot)
    steps = video.schedule(ids,seed,pilot)
    current = pair.latest(x, previous=previous)
    start = spans[0][0]
    trace = [video.update(net,opt,current.subset(slice(start)),target[:start]/scale.target,steps[0],True)]
    receipts = []
    for batch, (a,b) in enumerate(spans):
        mask = np.flatnonzero(layout==batch)
        part = save/str(batch)
        weights = archive.retain(part/"before.npz",archive.state(net),verify)
        with torch.no_grad():
            idx = torch.from_numpy(mask).cuda()
            pred = net.eval()(pair.latest(query.subset(idx), previous=previous))[:,::2]*scale.target
            out = archive.retain(part/"prior.npz",dict(values=pred.cpu().numpy()),verify)
        check(steps[batch+1].max()<b,"Premature sample")
        trace.append(video.update(net,opt,current.subset(slice(b)),target[:b]/scale.target,steps[batch+1],False))
        receipts.append(dict(weights=weights,predicted=out,first=a,stop=b))
    losses = archive.retain(save/"trace.npz",{str(i):v for i,v in enumerate(trace)},verify)
    return dict(receipts=receipts,indices=[digest(q) for q in steps],updates=losses)


def main() -> None:
    a,gpu = video.options(),video.source.visual.setup()
    root,cache = paths(a.pilot)
    spec,tab,views,src = source(a.pilot,gpu)
    seal(root/"design.json",spec,False)
    rows,order,batch = [np.array(spec[k]) for k in ("rows","order","batch")]
    ids = tab["starts"][:,0]
    groups = video.batches(ids,a.pilot)
    cut = groups[0][0]
    layout = batch.repeat(16)
    base = video.source.model()
    plans = {}
    for view,inputs in views.items():
        history,factual,target,scale = known(inputs,tab,cut)
        q,p = scenarios(base,history,(rows,order),scale)
        raw = controls(history[1],history[-1],target,cut,rows,order)
        raw.update(lewm=p[:,::2].cpu().numpy())
        data = archive.retain(cache/view/"prior.npz",raw,a.verify)
        seeds = {}
        for seed in spec["seeds"]:
            key,folder = str(seed),cache/view/str(seed)
            file = root/view/(key+".json")
            ready = file.with_suffix(".verified.json") if a.verify else file
            if a.resume and ready.exists():
                result = signed(file) if a.verify else read(file)
                check(result["design"]==sha(root/"design.json"),"Different parent")
            else:
                results = []
                for j,interval in enumerate(groups):
                    row = torch.from_numpy(np.flatnonzero(layout==j)).cuda()
                    results.append(submit_legacy(src,seed,view,j,interval,q.subset(row),scale))
                arrays = {k:np.concatenate([r[k] for r in results]) for k in video.MODES}
                sig = archive.retain(folder/"cross.npz",arrays,a.verify)
                fixed = {mode:train_current(seed,ids,a.pilot,factual,target,q,scale,layout,
                                            folder/mode,a.verify,previous=(mode=="previous"))
                         for mode in SHORT}
                seal(file,dict(design=sha(root/"design.json"),view=view,seed=seed,
                               models=sig,short=fixed),a.verify)
            seeds[key] = sha(file)
            print("Submitted four-way controls",view,key,flush=True)
        plans[view] = dict(common=data,seeds=seeds)
    check(spec==source(a.pilot,gpu)[0],"Changed pre-update snapshots")
    seal(root/"submitted.json",dict(design=sha(root/"design.json"),panels=plans),a.verify)


if __name__=="__main__":
    main()
