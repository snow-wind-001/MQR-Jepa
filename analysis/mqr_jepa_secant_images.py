"""Independently re-encode every observed response using raw ViT tokens and a double precision DCT."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_temporal_replan as source
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_spatial_training import pooled
from experiments import mqr_jepa_secant_images as run

sha = run.sha


def restore(frames: tuple, mapping: np.ndarray) -> np.ndarray:
    """Check every repeated frame against its first representative before deduplication."""
    initial, x, valid = frames
    keys = {}
    values = []
    items = list(initial)
    for i,a,t in np.ndindex(valid.shape):
        if valid[i,a,t]:
            items.append(x[i,a,t])
        else:
            check(not x[i,a,t].any(),"Post-terminal picture")
    check(len(mapping)==len(items) and mapping.dtype==np.int64, "Frame count")
    for image,k in zip(items,mapping,strict=True):
        sig = digest(image)
        if sig not in keys:
            keys[sig] = len(values)
            values.append(image)
        check(keys[sig]==k and np.array_equal(image,values[k]),"Crossed actual frames")
    return np.stack(values)


@torch.inference_mode()
def encode(model, pre, x: np.ndarray) -> dict:
    values = dict(cls=[], z=[], spatial=[])
    for i in range(0,len(x),16):
        idx = np.minimum(np.arange(i,i+16),len(x)-1)
        frames = torch.from_numpy(x[idx]).permute(0,3,1,2)
        pixels = pre({"pixels":frames})["pixels"].contiguous()
        tokens = model.encoder(pixels, interpolate_pos_encoding=True).last_hidden_state
        values["cls"].append(tokens[:,0].numpy().copy())
        values["z"].append(model.projector(tokens[:,0]).numpy().copy())
        values["spatial"].append(pooled(tokens.numpy(),True))
    return {k:np.concatenate(v)[:len(x)] for k,v in values.items()}


def audit_worker(item: tuple) -> dict:
    args,_ = item
    folder,cache = run.roots(args)
    book = read(folder/"submitted.json")

    def inspect(key,model,pre,f,starts,inputs,record,images):
        with np.load(cache/(key+".npz"),allow_pickle=False) as saved:
            rows = {k:saved[k] for k in saved.files}
        check(book["batches"][key]=={k:digest(v) for k,v in rows.items()}
              and digest(rows["present"])==digest(images[-1]),"Unsigned image evidence")
        x, goal = (source.images(f, starts, t) for t in (0,25))
        check(digest(x)==record["log"]["pixels"] and digest(goal)==record["log"]["target"],
              "Different initial sensor")
        mapping = rows["mapping"]
        unique = restore(images,mapping)
        codes = encode(model,pre[0],np.concatenate([x,goal,unique]))
        n,valid = len(starts),images[-1]
        largest = 0.
        for channel,vec in codes.items():
            predicted = np.concatenate([vec[:2*n], vec[2*n+mapping]])
            observed = rows["observed_"+channel]
            check(observed.shape==(*valid.shape,192) and not observed[~valid].any(),"Wrong exposure")
            actual = np.concatenate([rows[k+"_"+channel] for k in ("start","target","restored")]+[observed[valid]])
            error = float(np.max(np.abs(predicted-actual)))
            check(error < 1.e-4 if channel=="spatial" else error==0., "Changed "+channel+" observation")
            largest = max(largest,error)
        check(np.array_equal(codes["z"][:n],inputs["start"]) and np.array_equal(codes["z"][n:2*n],inputs["goal"]),
              "Wrong original inference")
        print("Rebuilt visual responses",args.task,key,flush=True)
        return dict(error=largest,actual=int(valid.sum()), encoded=int(2*n+len(unique)))

    return run.visit(item,inspect)


def verify(args) -> None:
    folder,_ = run.roots(args)
    spec = run.design(args)
    src = folder/"submitted.json"
    signature,book = sha(src),read(src)
    check(read(folder/"design.json")==spec and book["design"]==sha(folder/"design.json")
          and (args.pilot or read(src.with_suffix(".verified.json"))==dict(record=signature)),
          "Different visual inputs")
    result = run.physics.parallel(args,audit_worker)
    check(run.design(args)==spec and signature==sha(src) and set(result)==set(spec["weights"])==set(book["batches"]),
          "Partial visual audit")
    run.physics.write(folder/"audit.json", dict(submitted=signature,batches=result),args.verify)
    print("Verified independent visual responses",args.task,len(result),flush=True)


if __name__=="__main__":
    verify(run.physics.options(__doc__))
