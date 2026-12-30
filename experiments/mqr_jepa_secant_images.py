"""Encode only observed native frames with the exact E1 model that issued each plan."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_secant_physics as physics
from mqr.jepa import spatial_training as spatial

initial, sha = physics.initial, physics.sha
WIDTH = 16
CHANNELS = ("cls","z","spatial")


def roots(args) -> tuple[Path,Path]:
    folder,cache = physics.roots(args)
    if args.pilot:
        location = initial.CACHE/f"images{args.pilot}"/args.task/("nvidia" if args.nvidia else "mesa")
        return location,location/"cache"
    return folder/"images",cache/"images"


def context(args):
    from argparse import Namespace

    opts = Namespace(**vars(args))
    opts.pilot = 1 if args.pilot else 0
    cfg, cache, upstream = physics.inputs(opts)
    folder, raw = physics.roots(opts)
    spec, source = read(folder/"design.json"), read(folder/"submitted.json")
    audit = read(folder/"audit.json")
    check(spec["input"]["submitted"] == sha(initial.roots(args.task,opts.pilot)[0]/"submitted.json")
          and spec["pilot"] == opts.pilot and spec["task"] == args.task and spec["nvidia"] == args.nvidia
          and spec["arms"] == list(physics.ARMS) and spec["times"] == list(physics.HORIZONS)
          and sha(folder/"design.json") == source["design"] and sha(folder/"submitted.json")==audit["submitted"]
          and source["batches"].keys() == cfg["weights"].keys() == audit["batches"].keys()
          and all(sha(ROOT/k)==s for k,s in spec["code"].items()), "Unverified camera provenance")
    if not args.pilot:
        for name in ("submitted","audit"):
            check(read(folder/(name+".verified.json")) == dict(record=sha(folder/(name+".json"))),
                  "Require complete physical validation")
    return cfg, cache, upstream, folder, raw, source


def design(args) -> dict:
    cfg,_,book,folder,_,_ = context(args)
    files = (Path(__file__), Path(initial.__file__), Path(physics.__file__), Path(spatial.__file__),
             ROOT/"analysis/mqr_jepa_secant_images.py", ROOT/"analysis/mqr_jepa_spatial_training.py",
             ROOT/"test_mqr_jepa_secant_images.py", ROOT/"analysis/mqr_jepa_secant_images_protocol.md")
    return dict(device="cpu", task=args.task, pilot=args.pilot, nvidia=args.nvidia, weights=cfg["weights"],
                inputs=book["design"], physics={k:sha(folder/(k+".json")) for k in ("design","submitted","audit")},
                code={str(f.relative_to(ROOT)):sha(f) for f in files}, torch=str(torch.__version__),
                channels=list(CHANNELS), width=WIDTH)


def frame_list(restored: np.ndarray, images: np.ndarray, valid: np.ndarray) -> tuple:
    """Index actual [row,branch,horizon] observations, never including padding as a negative."""
    check(restored.ndim==4 and restored.shape[1:]==(224,224,3) and images.shape==(*valid.shape,224,224,3)
          and restored.dtype==images.dtype==np.uint8 and valid.dtype==np.bool_
          and valid.shape==(len(restored),5,4) and len(restored)>0 and not images[~valid].any()
          and np.all(valid[..., :-1]|~valid[..., 1:]), "Wrong visual mask")
    unique, keys, table = [], [], {}
    for frame in [*restored, *images[valid]]:
        key = digest(frame)
        if key not in table:
            table[key] = len(unique)
            unique.append(frame)
        keys.append(table[key])
    return np.stack(unique), np.asarray(keys,dtype=np.int64)


def expand(x: np.ndarray, index: np.ndarray, valid: np.ndarray) -> tuple:
    check(x.shape==(len(np.unique(index)),192) and x.dtype==np.float32 and np.isfinite(x).all()
          and index.shape==(len(valid)+valid.sum(),) and np.all(index>=0) and np.all(index<len(x)),
          "Invalid frame association")
    output = np.zeros((*valid.shape,192),np.float32)
    output[valid] = x[index[len(valid):]]
    return x[index[:len(valid)]], output


@torch.inference_mode()
def encode(model, processor, frames: np.ndarray) -> dict:
    """Original inference graph Z. Read CLS and spatial summaries from its last-layer output."""
    check(frames.shape[1:]==(224,224,3) and frames.dtype==np.uint8 and len(frames)>0, "Missing input")
    values = {k:[] for k in CHANNELS}
    pool = spatial.Pool(True).eval()
    for i in range(0,len(frames),WIDTH):
        raw = frames[i:i+WIDTH]
        k = len(raw)
        if k<WIDTH:
            raw = np.concatenate((raw,raw[[-1]*(WIDTH-k)]))
        info = processor._prepare_info(dict(pixels=raw[:,None]))
        captured = []
        hook = model.encoder.register_forward_hook(lambda m,a,y:captured.append(y.last_hidden_state))
        try:
            z = model.encode(info)["emb"][:,0]
        finally:
            hook.remove()
        check(len(captured)==1 and captured[0].shape==(WIDTH,257,192), "Missing last tokens")
        for name, t in (("z",z), ("cls",captured[0][:,0]), ("spatial",pool(captured[0]))):
            values[name].append(t[:k].contiguous().numpy().copy())
    return {k:np.concatenate(v) for k,v in values.items()}


def photos(raw: Path, key: str, record: dict) -> tuple:
    with np.load(raw/(key+".npz"),allow_pickle=False) as f:
        rows = [(k,f[k]) for k in ("origin","frames","present")]
    check(all(digest(x)==record["arrays"][k] for k,x in rows), "Altered sensor data")
    return tuple(x for k,x in rows)


def extract(network, processor, archive, starts: list, source: dict, submitted: dict, sensors: tuple) -> dict:
    restored, pictures, valid = sensors
    x,goal,past = initial.visible(archive,starts,source["history"].shape[-1])
    check(digest(x)==submitted["log"]["pixels"] and digest(goal)==submitted["log"]["target"]
          and np.array_equal(past,source["history"]), "Wrong origin")
    photos, lookup = frame_list(restored,pictures,valid)
    data = dict(mapping=lookup, present=valid)
    values = encode(network,processor,np.concatenate((x,goal,photos)))
    for k,vec in values.items():
        left, target, sensor = np.split(vec,[len(x),2*len(x)])
        first, after = expand(sensor,lookup,valid)
        for tag,v in (("start",left),("target",target),("restored",first),("observed",after)):
            data[tag+"_"+k] = v
    check(np.array_equal(data["start_z"],source["start"]) and np.array_equal(data["target_z"],source["goal"]),
          "Changed initial Direct coordinates")
    return data


def visit(item: tuple, callback) -> dict:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context
    from experiments.mqr_jepa_predictor_tokens import preprocess

    args, worker = item
    cfg,cache,book,_,raw,native = context(args)
    pre = preprocess()
    results = {}
    with sdpa_kernel_context("math"), \
            h5py.File(initial.HOME/"datasets"/(TASKS[args.task]+".h5"),"r",swmr=True,rdcc_nbytes=64*2**20) as f:
        for w in sorted(set(cfg["weights"].values())):
            with initial.network(args.task,w) as model:
                for i,(key,weight,sl) in enumerate(initial.batches(bool(args.pilot))):
                    if i%args.workers!=worker or weight!=w:
                        continue
                    record = book["batches"][key]
                    source = initial.load(cache,key,record)
                    images = photos(raw,key,native["batches"][key])
                    results[key] = callback(key,model,pre,f,cfg["origins"][sl],source,record,images)
    return results


def collect_worker(item: tuple) -> dict:
    args,_ = item
    _,cache = roots(args)

    def submit(key,model,pre,*values):
        data = extract(model,pre[1],*values)
        receipt = physics.store(cache/(key+".npz"),data,args.verify)
        print("Submitted visual responses",args.task,key,flush=True)
        return receipt

    return visit(item,submit)


def collect(args) -> None:
    folder,_ = roots(args)
    spec = design(args)
    physics.save(folder/"design.json",spec,args.verify)
    data = physics.parallel(args,collect_worker)
    check(set(data)==set(spec["weights"]) and spec==design(args),"Unverified image record")
    physics.write(folder/"submitted.json",dict(design=sha(folder/"design.json"),batches=data),args.verify)
    print("Verified visual responses",args.task,len(data),flush=True)


if __name__=="__main__":
    collect(physics.options(__doc__))
