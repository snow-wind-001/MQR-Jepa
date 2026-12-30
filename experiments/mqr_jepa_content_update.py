"""Submit one-episode JEPA residual decisions before opening any continuation outcomes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_raw_camera as physical
from experiments import mqr_jepa_return_memory as parent
from mqr.jepa import content_update as net
from mqr.jepa import visual_content as camera

src, sim, finish, plan = physical.src, physical.sim, physical.finish, physical.plan
sha, fit, options = physical.sha, parent.fit, parent.direction.options
VIEWS = ("raw", "local")
NAMES = ("direct", *net.METHODS)
CONTRASTS = (*(f"raw_ring_minus_{k}" for k in NAMES if k != "ring"),
             "local_ring_minus_direct", "local_ring_minus_frozen",
             "local_direct_minus_raw_direct", "interaction")


class Inputs(NamedTuple):
    start: np.ndarray
    goal: np.ndarray
    predictions: np.ndarray
    actions: np.ndarray
    pixels: np.ndarray


def upstream(args):
    return argparse.Namespace(task=args.task, pilot=int(bool(args.pilot)), nvidia=False)


def roots(args) -> tuple[Path, Path]:
    if args.pilot:
        p = src.CACHE/f"content_update{args.pilot}"/args.task
        return p, p/"cache"
    folder, cache = sim.roots(args)
    return folder/"content_update", cache/"content_update"


def design(args, gpu: str) -> dict:
    cfg, _, _, path, _, _ = finish.context(upstream(args))
    files = [Path(__file__), Path(net.__file__), Path(camera.__file__), Path(parent.__file__),
             Path(physical.__file__), Path(fit.__file__), Path(finish.__file__), Path(plan.__file__),
             ROOT/"mqr/jepa/temporal_trust.py", ROOT/"mqr/jepa/orthogonal_innovation.py",
             ROOT/"analysis/mqr_jepa_content_update_protocol.md", ROOT/"analysis/mqr_jepa_content_update.py",
             ROOT/"analysis/mqr_jepa_raw_feedback.py", ROOT/"analysis/mqr_jepa_return_memory.py",
             ROOT/"analysis/mqr_jepa_secant_images.py", Path(plan.visual.__file__),
             ROOT/"experiments/mqr_jepa_predictor_tokens.py", ROOT/"analysis/mqr_jepa_secant_completion.py",
             ROOT/"analysis/mqr_jepa_raw_camera.py", ROOT/"test_mqr_jepa_content_update.py"]
    return dict(gpu=gpu, task=args.task, pilot=args.pilot, torch=str(torch.__version__),
                code={str(k.relative_to(ROOT)):sha(k) for k in files},
                parents={k:sha(path/(k+".json")) for k in ("design", "submitted", "audit")},
                names=list(NAMES), contrasts=list(CONTRASTS), views=list(VIEWS),
                sources={k:[w,cfg["origins"][s]] for k,w,s in physical.batches(args.pilot)})


def cases(args):
    """Cut both inputs at step 25. Never give the policy non-nominal forecasts."""
    import h5py
    import hdf5plugin  # noqa: F401

    opts = upstream(args)
    cfg, earlier, issued = sim.inputs(opts)
    _, images, trace, _, forecast, book = finish.context(opts)
    with h5py.File(src.HOME/"datasets"/(TASKS[args.task]+".h5"), "r", swmr=True) as f:
        for key, w, sl in physical.batches(args.pilot):
            check(w == cfg["weights"][key], "Wrong release model")
            old, new = issued["batches"][key], book["batches"][key]
            first = src.load(earlier, key, old)
            start, target, previous = src.visible(f, cfg["origins"][sl], first["history"].shape[-1])
            check(digest(start)==old["log"]["pixels"] and digest(target)==old["log"]["target"]
                  and np.array_equal(previous,first["history"]), "Changed first proposal")
            prefix = plan.get(images/(key+".npz"), trace["batches"][key]["arrays"],
                              ("sent","frames","present","success"))
            second = plan.get(forecast/(key+".npz"), new["arrays"],
                              ("active","start","target","paths","requests"))
            active = ~prefix["success"][:,0]
            slots = np.flatnonzero(active)
            check(np.array_equal(prefix["sent"][active,0], first["commands"][active,0])
                  and prefix["present"][active,0,-1].all()
                  and np.all(second["active"][:,[0,5]]==active[:,None])
                  and all(new["logs"][a]["slots"]==slots.tolist() for a in (0,5)),
                  "Different executed prefix or revived episode")
            views = []
            if len(slots):
                pixels = np.stack((start[active], target[active], prefix["frames"][active,0,-1]), 1)
                for a in (0,5):
                    log = new["logs"][a]
                    check(log["history"]==digest(prefix["sent"][active,0,-5:]),
                          "Changed actual command history")
                    views.append(Inputs(
                        np.stack((first["start"][active],second["start"][active,a]),1),
                        np.stack((first["goal"][active],second["target"][active,a]),1),
                        np.stack((first["paths"][active,0],second["paths"][active,a]),1),
                        np.stack((first["requests"][active,0],second["requests"][active,a]),1),
                        pixels))
            yield key, active, views, [new["logs"][a].get("observed") for a in (0,5)]


def arrays(v: Inputs, local: bool, observed: str) -> tuple[np.ndarray, np.ndarray]:
    pixels = v.pixels.copy()
    if local:
        pixels[:,2], _ = plan.sensor.local_frame(pixels[:,0],pixels[:,2])
    check(digest(pixels[:,2])==observed,"Image differs from the nominal solver")
    return camera.image_code(pixels), plan.variants(v.actions[:,1])


def record(v: Inputs, codes: np.ndarray, candidates: np.ndarray, device: str) -> dict:
    tensors = [torch.as_tensor(z,device=device) for z in
               (v.start,v.predictions,v.actions,v.goal,codes,candidates)]
    paths = [net.Path(*(k[:,i] for k in tensors[:3])) for i in range(2)]
    entries = [net.evaluate(*paths,*tensors[3:],mode) for mode in net.METHODS]
    return {k:torch.stack(cols,dim=1).cpu().numpy() for k,cols in
            zip(net.Review._fields,zip(*entries,strict=True),strict=True)}


def run(args) -> None:
    gpu = fit.bind()
    folder, cache = roots(args)
    spec = design(args,gpu)
    sim.save(folder/"design.json", spec, args.verify)
    results = {}
    for key, active, views, seen in cases(args):
        values = {"active":active}
        for j,v in enumerate(views):
            codes, candidates = arrays(v,bool(j),seen[j])
            output = record(v,codes,candidates,"cuda:0")
            output.update(codes=codes,requests=candidates)
            values.update({VIEWS[j]+"_"+k:t for k,t in output.items()})
        results[key] = fit.retain(cache/(key+".npz"),values,args.verify)
        print("Submitted image-weighted innovation",args.task,key,flush=True)
    check(spec==design(args,gpu) and results.keys()==spec["sources"].keys(),"Changed sources")
    sim.write(folder/"choices.json",dict(design=sha(folder/"design.json"),batches=results),args.verify)
    print("Verified image-weighted policies",args.task,len(results),flush=True)


if __name__=="__main__":
    run(options(__doc__))
