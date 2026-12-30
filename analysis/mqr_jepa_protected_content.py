"""Audit distance and covariance guarantees on the registered PushT training references."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_rgb_content as rgb
from mqr.jepa import protected_content as theory

sha = rgb.sha
OUT = rgb.inputs.OUT/"protected"
RHO = .25
SEEDS = (77237,91943,122777)


def design() -> dict:
    files = [Path(__file__),Path(theory.__file__),Path(rgb.inputs.__file__),
             ROOT/"mqr/jepa/zero_fusion.py",ROOT/"analysis/mqr_jepa_protected_content_protocol.md",
             ROOT/"test_mqr_jepa_protected_content.py",rgb.inputs.OUT/"references.json",
             rgb.clips.OUT/"clips.json",rgb.clips.OUT/"raw.json"]
    return dict(files={str(p.relative_to(ROOT)):sha(p) for p in files},rho=RHO,seeds=list(SEEDS))


def training_codes() -> tuple[np.ndarray,dict]:
    """Recompute only assigned training frames via integer block sums and SciPy DCT."""
    clips = rgb.clips
    raw = read(clips.OUT/"raw.json")
    reference = read(rgb.inputs.OUT/"references.json")
    plan = read(clips.OUT/"clips.json")
    check(reference["code"]==rgb.inputs.sources() and plan["collector"]==sha(Path(clips.__file__))
          and plan["protocol"]==sha(clips.PROTOCOL) and raw["design"]==sha(clips.OUT/"clips.json")
          and reference["training"]==plan["windows"][:4096]
          and len({k for k,_ in reference["training"]})==4096,"Inconsistent sample IDs")
    registered = rgb.storage.retrieve(rgb.inputs.CACHE/"references.npz",reference["arrays"])
    batches = []
    for key,s in clips.batches():
        if key.startswith("fit-"):
            samples = clips.load(clips.CACHE/"pixels"/(key+".npy"),raw["samples"][key]["pixels"])
            check(samples.shape==(s.stop-s.start,8,224,224,3) and samples.dtype==np.uint8,
                  "Expected a complete raw image batch")
            batches.append(rgb.inputs.reference(samples))
    images = np.concatenate(batches)
    check(images.shape==(4096,8,192),"Changed number of fit observations")
    mean = images.mean((0,1))
    delta = images-mean
    variance = (delta**2).mean((0,1))
    scale = np.sqrt(variance+.01*variance.mean())
    scale *= np.sqrt(np.mean(variance/scale**2))
    c = registered["target"].astype(float)
    gaps = dict(center=float(np.max(abs(registered["center"]-mean))),
                scale=float(np.max(abs(registered["denominator"]-scale))),
                fp32=float(np.max(abs(c-delta/scale))))
    check(max(gaps["center"],gaps["scale"])<1.e-10 and gaps["fp32"]<2.e-6,
          "Pixel coefficients or scale changed")
    return c,dict(target=digest(registered["target"]),rows=int(np.prod(c.shape[:2])),gaps=gaps)


def matrix(angles: np.ndarray) -> np.ndarray:
    """Explicit product acting on column vectors, independent of the paired implementation."""
    d = len(angles)
    q = np.eye(d)
    for offset,theta in enumerate(np.split(angles,2)):
        u = np.arange(offset,d,2)
        v = (u+1)%d
        block = np.zeros((d,d))
        block[u,u] = block[v,v] = np.cos(theta)
        block[v,u] = np.sin(theta)
        block[u,v] = -np.sin(theta)
        q = block@q
    return q


def reconstruct(x: np.ndarray, weights: dict, bounded: bool, rho: float) -> tuple[np.ndarray,float]:
    width = x.shape[-1]
    perm = np.eye(width)[np.ravel(np.column_stack((np.arange(width//2),np.arange(width//2,width))))]
    u = matrix(weights["angle"][0])@perm
    v = perm.T@matrix(weights["angle"][1])
    err = max(np.max(abs(q.T@q-np.eye(width))) for q in (u,v))
    b = weights["bias"]
    s = np.tanh(weights["gain"]) if bounded else weights["gain"]
    r = (np.tanh(x.reshape(-1,width)@u.T+b)-np.tanh(b))*s
    return x+rho*(r@v.T).reshape(x.shape),float(err)


def views(c: np.ndarray) -> dict:
    n,t,d = c.shape
    raw = c.reshape(n*t,d)
    return dict(all=raw-raw.mean(0),first=c[:,0]-c[:,0].mean(0),
                within=(c-c.mean(1,keepdims=True)).reshape(-1,d),
                adjacent=np.diff(c,axis=1).reshape(-1,d),endpoint=c[:,5]-c[:,0])


def bound(x: np.ndarray, rho: float) -> tuple[np.ndarray,dict]:
    values = theory.spectrum(x)
    upper,rank = theory.envelope(values,rho)
    # Independent computation with the principal-angle cosine addition formula.
    singular = np.linalg.svd(x,compute_uv=False)
    s = np.cumsum(singular**2)/(singular@singular)
    alternate = np.ones_like(s)
    use = s<1-rho*rho
    alternate[use] = (np.sqrt((1-rho*rho)*s[use])+rho*np.sqrt(1-s[use]))**2
    check(np.max(abs(alternate-upper))<1.e-10,"Inconsistent angular envelope")
    return upper,dict(n=len(x),input_rank=theory.entropy_rank(values),input_top=float(values[0]),
                      rms=float(np.sqrt(np.mean(x*x))),max_top=float(upper[0]),max_top16=float(upper[15]),
                      min_entropy_rank=rank,min_rank=int(1+np.sum(upper<1.-1.e-10)),
                      cumulative=upper.tolist())


def assess(c: np.ndarray, z: np.ndarray, rho: float, limits: dict | None=None, tol: float=1.e-9) -> dict:
    """Check the predictions of the theorem on a fixed encoder snapshot."""
    check(c.shape==z.shape and c.ndim==3 and c.shape[1]>=6 and c.shape[2]>=16 and
          np.isfinite(c).all() and np.isfinite(z).all(),"Invalid feature collection")
    inputs,outputs = views(c),views(z)
    table = {}
    for key,x in inputs.items():
        y = outputs[key]
        upper,row = bound(x,rho) if limits is None else limits[key]
        v = theory.spectrum(y)
        ratio = np.linalg.norm(y-x)/np.linalg.norm(x)
        energy = np.linalg.norm(y)/np.linalg.norm(x)
        actual = theory.entropy_rank(v)
        slack = np.cumsum(v)-upper
        check(ratio<=rho+tol and abs(energy-1.)<=rho+tol and np.max(slack)<=tol
              and actual>=row["min_entropy_rank"]-tol,"Certificate violated at "+key)
        table[key] = dict(relative=float(ratio),energy_ratio=float(energy),rank=actual,top=float(v[0]),
                          excess=float(np.max(slack)))
    return table


@torch.inference_mode()
def example(c: np.ndarray, seed: int, limits: dict) -> dict:
    generator = torch.Generator().manual_seed(seed)
    model = theory.ProtectedContent(c.shape[-1],rho=RHO).double().eval()
    for name,p in model.named_parameters():
        scale = 3. if name=="angle" else 1.
        if seed==SEEDS[-1] and name=="gain":
            scale = 80.
        p.normal_(generator=generator,std=scale)
    weights = rgb.storage.state(model)
    output = torch.cat([model(t) for t in torch.from_numpy(c).split(128)]).numpy()
    first = torch.from_numpy(output[:32])
    inverted = model.inverse(first,24).numpy()
    reference,orthogonal = reconstruct(c,weights,True,RHO)
    error = float(np.max(abs(output-reference)))
    reverse = float(np.max(abs(inverted-c[:32])))
    check(error<1.e-11 and reverse<1.e-11 and orthogonal<1.e-12,"Independent reconstruction failed")
    return dict(seed=seed,state=rgb.storage.hashes(model),output=digest(output),orthogonal=orthogonal,
                reverse=reverse,reconstruction=error,measures=assess(c,output,RHO,limits))


def run(verify: bool) -> None:
    torch.set_num_threads(1)
    cfg = design()
    c,data = training_codes()
    limits = {k:bound(x,RHO) for k,x in views(c).items()}
    tests = [example(c,seed,limits) for seed in SEEDS]
    check(cfg==design(),"Input changed during certificate calculation")
    result = dict(config=cfg,features=data,bounds={k:v[1] for k,v in limits.items()},examples=tests)
    rgb.seal(OUT/"certificate.json",result,verify)
    print("Verified visual spectral certificate",len(tests),len(limits),data["rows"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args().verify)
