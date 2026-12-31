"""Independently verify public LeWM encodings, timestamp alignment and visual erasure."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import sha,signed
from experiments import mqr_jepa_erasure_data as data


def check_episodes(spec: dict, lengths: np.ndarray, offsets: np.ndarray, arrays: dict) -> np.ndarray:
    pairs=np.array(spec["origins"])
    check(len(pairs)==len(np.unique(pairs[:,0])) and set(arrays)=={"z","actions","lengths","hidden"}
          and pairs[:,0].min()>=0 and pairs[:,0].max()<len(lengths),"Wrong evaluation sources")
    clips=[]
    for e,i in pairs:
        if spec["split"]=="fit":
            check(i==0 and lengths[e]>50,"Bad training video")
            clips.append(np.arange(offsets[e],offsets[e]+lengths[e],dtype=np.int64))
        else:
            check(55<=i and i+25<lengths[e],"Future or history out of bounds")
            clips.append(offsets[e]+i+np.arange(-55,26,dtype=np.int64))
    ids=np.concatenate(clips)
    check(np.array_equal(arrays["lengths"],list(map(len,clips))) and
          digest(ids)==spec["indices"] and np.unique(ids).size==len(ids)
          and arrays["z"].shape==(len(ids),192) and arrays["actions"].shape==(len(ids),2)
          and arrays["hidden"].shape==(1,192) and all(np.isfinite(a).all() for a in arrays.values()),
          "Overlapping or invalid cached examples")
    return ids


def hidden_image(env) -> np.ndarray:
    with patch.object(env,"_alpha_blend",side_effect=lambda img,*a:img) as calls:
        image=env.render().copy()
    check(calls.call_count==1,"Unexpected foreground layers")
    return image


def scenes(f, spec, saved: dict) -> tuple:
    checks=0
    distinct=set()
    changed=[]
    peak=0
    with data.room.native.simulator("tworoom") as env:
        env.reset(seed=56172)
        blank=hidden_image(env)
        check(digest(blank)==saved["hidden"],"Renderer does not remove the dot")
        for j,(e,t) in enumerate(spec["origins"]):
            if spec["split"]=="fit" and j%100:
                continue
            i=int(f["ep_offset"][e])+t
            p=f["proprio"][i]
            env._set_state(p)
            delta=np.abs(env.render().astype(np.int16)-f["pixels"][i])
            changed.append(int(np.count_nonzero(delta)))
            peak=max(peak,int(delta.max()))
            check(peak<=1,"Archive and live camera differ beyond a single intensity level")
            for q in (p,[44.,63.],[179.,48.],[73.,185.],[141.,129.]):
                env._set_state(np.asarray(q,dtype=np.float32))
                before=env.agent_position.clone()
                a=env.render()
                distinct.add(digest(a))
                check(np.array_equal(blank,hidden_image(env)) and
                      torch.equal(before,env.agent_position) and not np.array_equal(a,blank),
                      "Hidden pixels depend on agent pose")
                checks+=1
            if spec["split"]!="fit":
                env._set_state(f["proprio"][i-55])
                for k,u in enumerate(f["action"][i-55:i],i-54):
                    env.step(u.copy())
                    check(np.array_equal(env.agent_position.numpy(),f["proprio"][k]),
                          "Unreplayable hidden history")
    check(len(distinct)>=5, "Degenerate camera")
    return blank,checks,len(distinct),dict(images=len(changed),peak=peak,
         changed=sum(x>0 for x in changed),values=sum(changed),max_values=max(changed))


@torch.inference_mode()
def independent(model, images: np.ndarray) -> np.ndarray:
    import stable_pretraining as spt
    from torchvision.transforms import v2
    slots=torch.zeros((data.BATCH,3,224,224),dtype=torch.uint8)
    slots[:len(images)] = torch.from_numpy(images).permute(0,3,1,2)
    x=v2.Compose([v2.ToDtype(torch.float32,scale=True),
                  v2.Normalize(**spt.data.dataset_stats.ImageNet),v2.Resize(224)])(slots)
    y=model.encoder(x.to("cuda:0"),interpolate_pos_encoding=True)
    return model.projector(y.last_hidden_state[:,0])[:len(images)].cpu().numpy()


def verify(args) -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    gpu=data.setup()
    data.release()
    model=load_pretrained(str(data.WEIGHTS/"weights.pt")).eval().requires_grad_(False).to("cuda:0")
    folder,cache=data.folders(args.split,args.pilot)
    item=signed(folder/"submitted.json")
    spec=read(folder/"design.json")
    check(item["design"]==sha(folder/"design.json") and spec["split"]==args.split,"Stale upstream encoder")
    arrays=data.room.archive.retrieve(cache/"inputs.npz",item["arrays"])
    with h5py.File(data.DB,"r",swmr=True,rdcc_nbytes=64<<20) as f:
        check(data.design(f,args,gpu)[0]==spec,"Different design")
        idx=check_episodes(spec,f["ep_len"][:],f["ep_offset"][:],arrays)
        actions=f["action"][:]
        valid=actions[np.isfinite(actions).all(1)].astype(np.float64)
        stats=np.stack((valid.mean(0),valid.std(0)))
        check(abs(stats-spec["scale"]).max()<1.e-9,"Different standardization")
        a=actions[idx].copy()
        a-=np.asarray(spec["scale"][0])
        a/=np.asarray(spec["scale"][1])
        a[arrays["lengths"].cumsum()-1]=0.
        check(np.array_equal(a,arrays["actions"]),"Commands off by one")
        blank,n,unique,visible=scenes(f,spec,item)
        check(np.array_equal(independent(model,blank[None]),arrays["hidden"]),"Hidden code mismatch")
        z=arrays["z"]
        check(len(item["batches"])==(len(idx)+data.BATCH-1)//data.BATCH,"Missing batches")
        pairs=[]
        pixels=f["pixels"]
        for j,(raw,key) in enumerate(item["batches"]):
            s=slice(j*data.BATCH,(j+1)*data.BATCH)
            check(digest(z[s])==key,"Latent bank changed")
            if args.split=="fit" and j%53 and j<len(item["batches"])-1:
                continue
            images=np.stack([pixels[int(i)] for i in idx[s]])
            check(digest(images)==raw and np.array_equal(independent(model,images),z[s]),"Different input or CLS")
            pairs.append(j)
    data.seal(folder/"audit.json",dict(inputs=sha(folder/"submitted.json"),poses=n,distinct=unique,
             batches=pairs,frames=len(idx),hidden=digest(blank),visible=visible),args.verify)
    print("Verified LeWM independent",args.split,len(idx),len(pairs))


if __name__=="__main__":
    verify(data.options())
