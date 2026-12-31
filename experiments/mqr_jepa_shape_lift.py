"""Fit a visual chart without labels and submit readouts before evaluating PushT state errors."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_predictor_forecasts import target
from experiments import mqr_jepa_rgb_content as rgb
from mqr.jepa import shape_lift as shape
from mqr.jepa import visual_content as visual

sha, inputs, clips, storage = rgb.sha,rgb.inputs,rgb.clips,rgb.storage
OUT,CACHE = inputs.OUT/"shape_lift", inputs.CACHE/"shape_lift"
DEVICE = torch.device("cuda:0")
PARTS = ("fit","probe","evaluation")


def paths(pilot: int) -> tuple[Path, Path]:
    return (CACHE/f"pilot{pilot}",)*2 if pilot else (OUT,CACHE/"native")


def design(gpu: str, pilot: int) -> dict:
    files = [Path(__file__),Path(shape.__file__),Path(visual.__file__),Path(rgb.__file__),
             ROOT/"analysis/mqr_jepa_shape_lift.py",ROOT/"analysis/mqr_jepa_shape_lift_protocol.md",
             ROOT/"analysis/mqr_jepa_predictor_content.py",ROOT/"analysis/mqr_jepa_predictor_forecasts.py",
             ROOT/"test_mqr_jepa_shape_lift.py",inputs.OUT/"references.json",clips.OUT/"raw.json",
             clips.OUT/"clips.json"]
    return dict(gpu=gpu,pilot=pilot,code={str(p.relative_to(ROOT)):sha(p) for p in files},
                features=list(shape.OUTPUTS),selection="low_full",ridge=.01,channels=4,batch=64,
                tolerance=1.e-8,source=inputs.sources(),bootstrap=420713)


def batches(part: str, raw: dict, pilot: int):
    check(part in PARTS,"Unknown partition")
    for key,_ in clips.batches():
        if (pilot and key!=f"fit-{PARTS.index(part):03d}") or (not pilot and not key.startswith(part+"-")):
            continue
        x = clips.load(clips.CACHE/"pixels"/(key+".npy"),raw["samples"][key]["pixels"])
        check(x.shape[1:]==(8,224,224,3) and x.dtype==np.uint8,"Bad RGB window")
        yield key,x


def images(part: str, raw: dict, pilot: int, reference: dict) -> tuple:
    """Read only byte images. Equality of references prevents changing the low-pass baseline."""
    codes,small,signatures = [],[],{}
    scale = visual.ImageScale(reference["center"],reference["denominator"])
    for key,pixels in batches(part,raw,pilot):
        z = scale.transform(visual.image_code(pixels))
        if part=="fit":
            offset = sum(map(len,codes))
            check(np.array_equal(z,reference["target"][offset:offset+len(z)]),"Changed low-pass input")
        block = torch.from_numpy(pixels.copy()).to(DEVICE)
        grid = shape.shrink(block).cpu().numpy()
        signatures[key] = dict(grid=digest(grid),code=digest(z))
        codes.append(z)
        small.append(grid)
        del block
    total = 64 if pilot else clips.PARTS[part]
    check(sum(map(len,codes))==total,"Partial image input")
    return np.concatenate(codes),np.concatenate(small),signatures


def statistics(code: np.ndarray, frames: np.ndarray, center: torch.Tensor,
               scale: torch.Tensor) -> tuple[shape.ShapeCode,dict]:
    """Fit only image statistics on physical GPU 0."""
    counts = shape.Counts.empty(DEVICE)
    chart = shape.Charts.build(DEVICE)
    for lo in range(0,len(code),16):
        counts.add(torch.tensor(frames[lo:lo+16],device=DEVICE))
    appearance = counts.appearance()
    raw,low,complete = [],[],[]
    for lo in range(0,len(code),8):
        x = torch.tensor(code[lo:lo+8],device=DEVICE,dtype=torch.float64).flatten(0,1)
        small = torch.tensor(frames[lo:lo+8],device=DEVICE).flatten(0,1)
        image = chart.reconstruct(chart.rotate(x)[:,:128],center,scale)
        low.append(chart.moments(appearance.weights(image)))
        complete.append(chart.moments(appearance.weights(chart.render(x,center,scale))))
        raw.append(chart.moments(appearance.weights(small)))
    model = shape.ShapeCode(chart,appearance,center,scale,shape.Normalization.fit(torch.cat(low)),
                            shape.Normalization.fit(torch.cat(raw)))
    full = shape.Normalization.fit(torch.cat(complete))
    return model,dict(frequency=counts.frequency,changing=counts.changing,active=counts.active,
                      complete_mean=full.mean,complete_scale=full.scale,
                      centers=appearance.centers,low_mean=model.low.mean,low_scale=model.low.scale,
                      raw_mean=model.raw.mean,raw_scale=model.raw.scale,center=center,scale=scale)


def maps(model: shape.ShapeCode, code: np.ndarray, frames: np.ndarray, complete: shape.Normalization,
         train: bool = False) -> dict:
    """Publish all predeclared controls. Only store the two possible full codes on the fit split."""
    outputs = {}
    for lo in range(0,len(code),8):
        x = torch.tensor(code[lo:lo+8],device=DEVICE,dtype=torch.float64).flatten(0,1)
        image = torch.tensor(frames[lo:lo+8],device=DEVICE).flatten(0,1)
        rotated = model.chart.rotate(x)
        table = {} if train else dict(code=x,rotated=rotated)
        if not train:
            pixels = model.chart.render(x,model.center,model.scale)
            f = complete.apply(model.chart.moments(model.appearance.weights(pixels)))
            for mode in shape.MODES:
                table["complete_"+mode] = shape.lift(rotated,f,mode)
        for branch,source in (("low",None),("raw",image)):
            f = model.features(rotated[:,:128],source)
            for mode in (("full",) if train else shape.MODES):
                table[branch+"_"+mode] = shape.lift(rotated,f,mode)
        if not train:
            table["restored"] = model.decode_low(table["low_full"])
            table["roundtrip32"] = model.decode_low(table["low_full"].float().double())
        for name,v in table.items():
            check(torch.isfinite(v).all(),"Invalid feature row")
            outputs.setdefault(name,[]).append(v.reshape(-1,8,192).cpu().numpy())
    return {k:np.concatenate(v) for k,v in outputs.items()}


def ridge(x: torch.Tensor, y: torch.Tensor, query: torch.Tensor) -> tuple:
    """Fit the existing standardized state probe using only 384 designated clips."""
    check(x.ndim==3 and y.shape==(*x.shape[:2],8) and query.shape[1:]==x.shape[1:]
          and x.dtype==query.dtype==y.dtype==torch.float64 and x.device==query.device==y.device
          and all(v.numel() and torch.isfinite(v).all() for v in (x,y,query)),"Invalid state probe")
    a,b = x.flatten(0,1),y.flatten(0,1)
    u,s = a.mean(0),a.std(0,correction=0).clamp_min(1.e-10)
    v,t = b.mean(0),b.std(0,correction=0).clamp_min(1.e-10)
    ax,by = (a-u)/s,(b-v)/t
    g = ax.T@ax
    rate = (.01*g.trace()/len(g)).clamp_min(1.e-10)
    w = torch.linalg.solve(g+rate*torch.eye(len(g),device=x.device,dtype=x.dtype),ax.T@by)
    return ((query-u)/s)@w, v,t


def variants(x: torch.Tensor) -> dict:
    return dict(single=x, aligned=x[:,1:], history=torch.cat((x[:,1:],x.diff(dim=1)),dim=-1))


def synthetic(n: int) -> np.ndarray:
    return np.random.default_rng(45191).normal(size=(n,8,8))


@torch.inference_mode()
def submit(args) -> None:
    gpu = rgb.fit.bind()
    torch.backends.cuda.matmul.allow_tf32 = False
    design0 = design(gpu,args.pilot)
    root,cache = paths(args.pilot)
    _,raw = rgb.registered(gpu)
    file = root/"design.json"
    rgb.clips.save(file,design0,args.verify or args.phase=="probe")
    config = dict(design=sha(file))
    if args.phase=="encode":
        ref = storage.retrieve(inputs.CACHE/"references.npz",read(inputs.OUT/"references.json")["arrays"])
        hashes,files = {},{}
        for part in PARTS:
            code,grid,hashes[part] = images(part,raw,args.pilot,ref)
            if part=="fit":
                model,calibration = statistics(code,grid,*(torch.tensor(ref[k],device=DEVICE)
                                                        for k in ("center","denominator")))
                stats = {k:v.cpu().numpy() for k,v in calibration.items()}
                config["parameters"] = storage.retain(cache/"calibration.npz",stats,args.verify)
            full = shape.Normalization(calibration["complete_mean"],calibration["complete_scale"])
            outputs = maps(model,code,grid,full,part=="fit")
            files[part] = storage.retain(cache/(part+".npz"),outputs,args.verify)
            print("Submitted shape features",part,len(code),flush=True)
        config.update(files=files,hashes=hashes)
        path = root/"encoded.json"
    else:
        path = root/"readouts.json"
        parent = rgb.verified(root/"encoded.json")
        check(parent["design"]==sha(file),"Changed image protocol")
        probe,test = [storage.retrieve(cache/(key+".npz"),parent["files"][key]) for key in rgb.PARTS]
        labels = synthetic(64) if args.pilot else target("probe",raw)
        y = torch.tensor(labels,device=DEVICE)
        guesses = {}
        for name in shape.OUTPUTS:
            x,q = [variants(torch.tensor(d[name],device=DEVICE)) for d in (probe,test)]
            for variant,term in x.items():
                pred,mean,std = ridge(term,y[:,-term.size(1):],q[variant])
                key = name+"_"+variant
                guesses[key] = pred.cpu().numpy()
                guesses[key+"_stats"] = torch.stack((mean,std)).cpu().numpy()
        config.update(parent=sha(root/"encoded.json"),labels=digest(labels),
                      submitted=storage.retain(cache/"readouts.npz",guesses,args.verify))
    check(design(gpu,args.pilot)==design0 and read(file)==design0,"Design changed during submission")
    rgb.seal(path,config,args.verify)
    print("Verified shape submission",args.phase,flush=True)


def options(production: bool = True) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    if production:
        parser.add_argument("phase",choices=("encode","probe"))
    parser.add_argument("--pilot",type=int,default=0)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.pilot<0:
        parser.error("Use a nonnegative pilot version")
    return args


if __name__=="__main__":
    submit(options())
