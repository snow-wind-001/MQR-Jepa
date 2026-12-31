"""Audit one-control exposure and rescore its paired predictions on fixed histories."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from analysis import mqr_jepa_video_pairs as old
from experiments import mqr_jepa_video_last as run

cross, vm = run.cross, run.vm


def differences(u: np.ndarray, scale: float, cut: int) -> dict:
    a = u[:, 4].astype(float) / scale
    bulk = np.sqrt((a*a).mean(1)) > 4.
    one = np.sqrt((a[:,8:]**2).mean(1)) > 4.
    mismatch = (bulk | one) & (np.linalg.norm(a[:,8:],axis=1)>0)
    return {name:[int(z[:cut].sum()),int(z[cut:].sum())]
            for name,z in (("block",bulk),("one",one),("different",mismatch))}


def query(table: dict, data: dict, cut: int, left, right) -> tuple:
    """Use a two-vector divided by its own RMS, without block attenuation."""
    z, u = [torch.from_numpy(v).cuda() for v in (data["z"],table["actions"])]
    x = vm.context(z[:,:6].contiguous(),u[:,:5],torch.from_numpy(data["prior"]).cuda(),
                   u[:,5:],torch.from_numpy(data["rollout"]).cuda())
    scale = vm.fit_scale(x.subset(slice(cut)),z[:cut,6:]-z[:cut,5:6])
    inputs = vm.prepare(x,scale)
    last = u[:,4,8:10].contiguous()/scale.event[8]
    reduced = last/(.25*last.square().mean(-1,keepdim=True).sqrt()).clamp_min(1.)
    events = torch.zeros_like(inputs.events)
    events[:,4,8:10] = reduced
    h, a = [torch.from_numpy(v).cuda() for v in (left,right)]
    context = vm.Context(inputs.current[h],events[h],torch.zeros_like(inputs.world[h]),inputs.controls[a])
    changed = (inputs.events[:,4,8:10]!=events[:,4,8:10]).any(1)
    stats = differences(table["actions"],float(scale.event[8]),cut)
    check(stats["different"]==[int(changed[:cut].sum()),int(changed[cut:].sum())],
          "Unexplained command difference")
    return context,scale,stats


def evaluation(predictions: np.ndarray, codes: np.ndarray, bases: np.ndarray, layout: tuple) -> dict:
    rows, order, groups = layout[:3]
    metrics = {}
    for j,t in enumerate((5,15,25)):
        y = codes[rows,6+2*j].astype(float)-codes[rows,5].astype(float)
        p = np.empty((len(rows),4,4,y.shape[-1]))
        for index,perm in enumerate(order):
            for k,b in enumerate(perm):
                p[index,:,b] = predictions[index*16+k:(index+1)*16:4,j]
        q = np.linalg.qr(bases[j].T)[0]
        for name,forecast,truth in [(str(t),p,y), (f"{t}_residual",p-(p@q)@q.T,y-(y@q)@q.T)]:
            check(np.allclose(old.independent(forecast,truth),cross.pair.contrasts(forecast,truth),
                              atol=1.e-9,rtol=1.e-9),"Broken double difference")
            metrics[name] = cross.pair.score(forecast,truth,groups)
    return metrics


@torch.inference_mode()
def main() -> None:
    a,gpu = run.video.options(),run.video.source.visual.setup()
    root,cache = run.paths(a.pilot)
    spec,cfg,table,views,original,old_cache = run.bind(a.pilot,gpu)
    submitted = signed(root/"submitted.json")
    check(spec==read(root/"design.json") and sha(root/"design.json")==submitted["design"],
          "Different input recordings")
    sources = signed(original/"submitted.json")
    old_rows = signed(original/"rows.json")["scores"]
    ids = table["starts"][:,0]
    cut = run.video.batches(ids,a.pilot)[0][0]
    layout = old.layout(table,cfg)
    _,_,groups,left,right = layout
    corrected,flags = {},{}
    for view,data in views.items():
        c,scale,flags[view] = query(table,data,cut,left,right)
        source = cross.archive.retrieve(old_cache/view/"prior.npz",sources["panels"][view]["common"])
        corrected[view] = {}
        for seed in cfg["seeds"]:
            key = str(seed)
            record = submitted["records"][view][key]
            check(record["seed"]==seed,"Seed mismatch")
            p = old.verify_current(cache/view/key,record,c,scale,ids,a.pilot,groups.repeat(16),"previous")
            new = evaluation(p,data["z"],source["directions"],layout)
            corrected[view][key] = new
            for term,values in new.items():
                old_rows[view][key][term]["previous"] = values
            print("Rechecked one-command exposure",view,key,flush=True)
    summary = {k:v["previous"] for k,v in old.reduce_scores(old_rows,cfg["seeds"]).items()}
    run.seal(root/"rows.json",dict(submitted=sha(root/"submitted.json"),values=corrected),a.verify)
    run.seal(root/"audit.json",dict(submitted=sha(root/"submitted.json"),rows=sha(root/"rows.json"),
             flags=flags,corrected=summary),a.verify)


if __name__=="__main__":
    main()
