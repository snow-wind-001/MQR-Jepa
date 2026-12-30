"""Submit no-search E1 continuations conditioned on a single marker displacement."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest
from experiments import mqr_jepa_content_update as inputs
from mqr.jepa import marker_response as net

sim, src, sha, fit = inputs.sim, inputs.src, inputs.sha, inputs.fit
NAMES = ("direct",*net.MODES)


def roots(args) -> tuple[Path, Path]:
    if args.pilot:
        folder = src.CACHE/f"marker{args.pilot}"/args.task
        return folder, folder/"cache"
    folder,cache = sim.roots(args)
    return folder/"marker",cache/"marker"


def design(args, gpu: str) -> dict:
    source = inputs.design(args,gpu)
    files = (Path(__file__),Path(net.__file__),ROOT/"analysis/mqr_jepa_marker_response.py",
             ROOT/"test_mqr_jepa_marker_response.py",ROOT/"analysis/mqr_jepa_marker_response_protocol.md")
    return dict(source=source,methods=list(NAMES),code={str(f.relative_to(ROOT)):sha(f) for f in files})


def cases(args):
    """Read the original physical history. No alternative-camera decision is used."""
    spec,path,index = sim.inputs(inputs.upstream(args))
    scale = np.asarray(spec["scale"])
    for key,live,views,hashes in inputs.cases(args):
        old = src.load(path,key,index["batches"][key])
        if not views:
            yield key,live,None,None,scale
            continue
        v = views[0]
        check(digest(v.pixels[:,2])==hashes[0] and
              np.array_equal(old["commands"][live,0],src.inverse_transform(v.actions[:,0],scale)),
              "Inconsistent nominal support")
        yield key,live,v,old["history"][live,-1],scale


def propose(v: inputs.Inputs, previous: np.ndarray, scale: np.ndarray, device: str) -> dict:
    """Run the registered alternatives in parallel on shared inputs, never choose among them."""
    tracks = net.detect(v.pixels)
    seen = torch.as_tensor(tracks,device=device)
    u = src.inverse_transform(v.actions,scale)
    plans = [net.Path(*(torch.as_tensor(a[:,j],device=device) for a in
                        (v.start,v.predictions,v.actions))) for j in range(2)]
    physical = (torch.as_tensor(previous,device=device),torch.as_tensor(u[:,0],device=device),
                torch.as_tensor(u[:,1],device=device))
    cap = float(np.sqrt(np.mean(scale[1,:2]**2)))
    results = [net.adjust(*plans,seen,*physical,cap,mode) for mode in net.MODES]
    record = {k:torch.stack(values,1).cpu().numpy()
              for k,values in zip(net.Adjustment._fields,zip(*results,strict=True),strict=True)}
    record.update(tracks=tracks,nominal=u[:,1])
    return record


def run(args) -> None:
    gpu = fit.bind()
    folder,cache = roots(args)
    spec = design(args,gpu)
    sim.save(folder/"design.json",spec,args.verify)
    batches = {}
    for key,live,v,prev,scale in cases(args):
        values = dict(live=live)
        if live.any():
            values.update(propose(v,prev,scale,"cuda:0"))
        batches[key] = fit.retain(cache/(key+".npz"),values,args.verify)
        print("Submitted paired no-search commands",args.task,key,flush=True)
    check(spec==design(args,gpu) and batches.keys()==spec["source"]["sources"].keys(),"Changed inputs")
    sim.write(folder/"requests.json",dict(design=sha(folder/"design.json"),batches=batches),args.verify)
    print("Verified marker commands",args.task,len(batches),flush=True)


if __name__=="__main__":
    run(inputs.options(__doc__))
