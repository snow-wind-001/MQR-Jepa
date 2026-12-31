"""Cache signed, disjoint image observations from the frozen public LeWM encoder."""
from __future__ import annotations

import argparse
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
import sys
from unittest.mock import patch

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import BASE, sha, signed
from experiments import mqr_jepa_room_plans as room

HOME, DB = room.src.HOME, room.DB
CACHE = HOME/"cache/erasure/tworoom"
OUT = BASE/"lewm_erasure/tworoom"
WEIGHTS = HOME/"lewm/tworooms"
REV = "77adaae0bc31deab21c93740d1f8bb947cd0bdec"
CHECKPOINT = "566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd"
CONFIG = "2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09"
SEED, BATCH = 734260, 128
SPANS = (2,6,10)
SIZES = dict(pilot=32,dev=200,confirm=200)
seal = room.seal


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("pilot","fit","dev","confirm"),required=True)
    p.add_argument("--pilot",type=int,default=0)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    if args.pilot<0 or (args.split=="pilot")!=(args.pilot>0):
        p.error("Separate the wiring trial number from the other parts")
    return args


def folders(split: str, pilot: int = 0) -> tuple[Path,Path]:
    if split=="pilot":
        check(pilot>0,"Trial number required")
        p=CACHE/f"pilot{pilot}"
        return p,p/"arrays"
    check(split in ("fit","dev","confirm") and not pilot,"Unknown partition")
    return OUT/"data"/split,CACHE/split


def separate(lengths: np.ndarray, ignore: set[int], previous: set[int]) -> dict:
    """Choose one paired decision per evaluation video, never split an episode."""
    eligible = np.array([j for j,n in enumerate(lengths)
                         if j not in previous and j not in ignore and n>=81],np.int64)
    n = sum(SIZES.values())
    check(len(eligible)>=n and lengths.ndim==1 and (lengths>0).all(),"Too few eligible videos")
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(eligible)[:n]
    trials = np.column_stack((ids,rng.integers(55,lengths[ids]-25)))
    first,groups = 0,{}
    for k,size in SIZES.items():
        groups[k] = trials[first:first+size]
        first+=size
    held = set(ids)|ignore
    groups["fit"] = np.asarray([(e,0) for e,v in enumerate(lengths) if e not in held and v>=51],np.int64)
    check(len(groups["fit"])>0,"Empty training bank")
    return groups


def split(f) -> tuple[dict,dict]:
    lengths = f["ep_len"][:].astype(np.int64)
    offsets = f["ep_offset"][:].astype(np.int64)
    check(np.array_equal(offsets,np.r_[0,lengths.cumsum()[:-1]]) and sum(lengths)==len(f["action"]),
          "Broken video boundaries")
    design,splits = room.allocation()
    check(read(room.OUT/"allocation.json")==design, "Changed registered control split")
    previous = set(room.inputs.pool(room.TASK,lengths)[:,0])
    ignore = set(splits["confirm"][:,0])
    for name in ("e1_temporal","e5_causal"):
        public = signed(BASE/name/"mesa/audit-tworoom.json")
        ignore.update(e for cell in public["cells"].values() for e,t in cell["starts"])
    groups = separate(lengths,ignore,previous)
    info = dict(cases={name:digest(x) for name,x in groups.items()},sizes={k:len(x) for k,x in groups.items()},
                excluded=digest(np.asarray(sorted(ignore),np.int64)),lengths=digest(lengths),offsets=digest(offsets),
                seed=SEED,spans=list(SPANS),protocol=sha(ROOT/"analysis/mqr_jepa_erasure_data_protocol.md"))
    return info,groups


def setup() -> str:
    gpu=room.paper.device()
    check(version("transformers")=="4.57.3" and version("huggingface-hub")=="0.36.0","Use isolated HF4")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return gpu


def release() -> dict:
    receipt=read(WEIGHTS/"receipt.json")
    check(receipt["revision"]==REV and receipt["repo"]=="quentinll/lewm-tworooms"
          and sha(WEIGHTS/"weights.pt")==CHECKPOINT and sha(WEIGHTS/"config.json")==CONFIG
          and all(sha(WEIGHTS/k)==v["sha256"] for k,v in receipt["files"].items()),"Unverified HF release")
    return receipt


def model():
    from hydra.utils import instantiate
    release()
    m=instantiate(read(WEIGHTS/"config.json"))
    params=torch.load(WEIGHTS/"weights.pt",map_location="cpu",weights_only=True)
    check(len(params)==303 and sum(p.numel() for p in m.parameters())==18034478,"Wrong model")
    m.load_state_dict(params,strict=True)
    return m.eval().requires_grad_(False).to("cuda:0")


def erased(env) -> np.ndarray:
    """Suppress the agent at draw time only. No masking of a rendered frame."""
    before=env.agent_position.clone()
    with patch.object(env,"_gaussian_dot",return_value=torch.zeros_like(env.grid_x)) as draw:
        image=env.render().copy()
    check(draw.call_count==1 and torch.equal(before,env.agent_position),"Changed world while hiding entity")
    return image


def pixels(images: np.ndarray) -> torch.Tensor:
    import stable_pretraining as spt
    check(images.shape==(BATCH,224,224,3) and images.dtype==np.uint8, "Bad RGB")
    x=torch.from_numpy(images).permute(0,3,1,2).contiguous().to("cuda:0",dtype=torch.float32)*(1./255.)
    stats=spt.data.dataset_stats.ImageNet
    mean,std=[x.new_tensor(stats[k])[None,:,None,None] for k in ("mean","std")]
    return (x-mean)/std


@torch.inference_mode()
def encode(m, x: np.ndarray) -> np.ndarray:
    """Always use the same batch layout, including for a single frame of a live replan."""
    y=np.zeros((BATCH,224,224,3),np.uint8)
    check(1<=len(x)<=BATCH,"Empty or oversized input")
    y[:len(x)]=x
    info=m.encode({"pixels":pixels(y)[:,None]})
    z=info["emb"][:len(x),0].cpu().numpy().copy()
    check(z.shape==(len(x),192) and z.dtype==np.float32 and np.isfinite(z).all(),"Invalid encoding")
    return z


def units(f) -> np.ndarray:
    from sklearn.preprocessing import StandardScaler
    original=f["action"][:]
    bad=np.any(np.isnan(original),axis=1)
    check(np.array_equal(np.flatnonzero(bad),f["ep_offset"][:]+f["ep_len"][:]-1),
          "Missing intermediate requests")
    normal=StandardScaler().fit(original[~bad])
    return np.stack((normal.mean_,normal.scale_))


def mapping(f, group: np.ndarray, train: bool) -> tuple[np.ndarray,np.ndarray]:
    """Frame indices for training videos, or [i-55,i+25] for each assessment."""
    lengths=f["ep_len"][:][group[:,0]] if train else np.full(len(group),81)
    begin=f["ep_offset"][:][group[:,0]]+(0 if train else group[:,1]-55)
    table=np.concatenate([np.arange(i,i+n,dtype=np.int64) for i,n in zip(begin,lengths,strict=True)])
    return table,lengths.astype(np.int64)


def design(f, args, gpu: str) -> tuple:
    module=import_module("stable_worldmodel.wm.lewm.lewm")
    scene=import_module("stable_worldmodel.envs.two_room.env")
    from transformers.models.vit import modeling_vit
    info,groups=split(f)
    index=groups[args.split]
    ids,lengths=mapping(f,index,args.split=="fit")
    files=[Path(__file__),ROOT/"analysis/mqr_jepa_erasure_data.py",ROOT/"test_mqr_jepa_erasure_data.py",
           ROOT/"UsedCode/JEPA/le-wm/eval.py",ROOT/"UsedCode/JEPA/papers/MemJEPA.pdf",
           ROOT/"UsedCode/JEPA/le-wm/config/eval/tworoom.yaml",ROOT/"UsedCode/JEPA/le-wm/config/eval/solver/cem.yaml"]
    refs={str(p.relative_to(ROOT)):sha(p) for p in files}
    libs={m.__name__:sha(Path(m.__file__)) for m in (module,scene,modeling_vit)}
    packages={k:version(k) for k in ("torch","stable-worldmodel","stable-pretraining","transformers","huggingface-hub")}
    if args.split=="confirm":
        signed(OUT/"planning.json")
    return dict(split=args.split,pilot=args.pilot,gpu=gpu,versions=packages,source=info,release=release(),
                indices=digest(ids),origins=index.tolist(),lengths=digest(lengths),batch=BATCH,
                scale=units(f).tolist(),code=refs,libraries=libs),ids,lengths


def frames(f,ids):
    """Read disjoint archive spans once, yielding fixed batches in original group order."""
    bounds=np.r_[0,np.flatnonzero(np.diff(ids)!=1)+1,len(ids)]
    buffer=np.empty((BATCH,224,224,3),np.uint8)
    source=f["pixels"]
    size=0
    for start,end in zip(bounds[:-1],bounds[1:],strict=True):
        while start<end:
            stop=min(end,start+BATCH-size)
            source.read_direct(buffer,np.s_[ids[start]:ids[stop-1]+1],np.s_[size:size+stop-start])
            size+=stop-start
            start=stop
            if size==BATCH:
                yield buffer
                size=0
    if size:
        yield buffer[:size]


def commands(f, ids: np.ndarray, lengths: np.ndarray, stats: np.ndarray) -> np.ndarray:
    u=f["action"][:][ids].astype(np.float32)
    u[lengths.cumsum()-1]=stats[0]
    u-=stats[0]
    u/=stats[1]
    u[lengths.cumsum()-1]=0.
    check(np.isfinite(u).all(), "Nonfinite command")
    return u


def main() -> None:
    args=options()
    gpu=setup()
    m=model()
    folder,cache=folders(args.split,args.pilot)
    with h5py.File(DB,"r",swmr=True,rdcc_nbytes=64<<20) as f:
        spec,ids,lengths=design(f,args,gpu)
        seal(folder/"design.json",spec,False)
        with room.native.simulator(room.TASK) as env:
            env.reset(seed=56172)
            hidden=erased(env)
        blank=encode(m,hidden[None])
        enc=np.empty((len(ids),192),np.float32)
        batches=[]
        count=0
        for j,img in enumerate(frames(f,ids)):
            z=encode(m,img)
            enc[count:count+len(z)]=z
            batches.append([digest(img),digest(z)])
            count+=len(z)
            if j%250==0:
                print("Encoded",args.split,count,len(ids),flush=True)
        check(count==len(ids),"Missing training images")
        rows=dict(z=enc,lengths=lengths,actions=commands(f,ids,lengths,np.asarray(spec["scale"])),hidden=blank)
        sig=room.archive.retain(cache/"inputs.npz",rows,args.verify)
        check(design(f,args,gpu)[0]==spec,"Metadata changed")
        seal(folder/"submitted.json",dict(design=sha(folder/"design.json"),arrays=sig,
             hidden=digest(hidden),batches=batches),args.verify)
    print("Verified frozen LeWM encodings",args.split,len(ids),flush=True)


if __name__=="__main__":
    main()
