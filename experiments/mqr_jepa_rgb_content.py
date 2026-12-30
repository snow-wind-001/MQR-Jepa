"""Submit trainable RGB representations and causal forecasts before reading physical labels."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_rgb_training as audit
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_rgb_training as fit

sha,inputs,clips,storage = fit.sha,fit.inputs,fit.clips,fit.fit
OUT,CACHE = inputs.OUT/"content",inputs.CACHE/"content"
PARTS = ("probe","evaluation")
ARMS = ("keep","mismatch","neutral")
MEMORY = ("reset","swap","current","off")
MICRO = 16
TRAINING_DESIGN = "f731a0a2d742f256a21d88b0826f1a2fded0a1a399e3fca87e1132a4819e1428"


def seal(path: Path, record: dict, verify: bool) -> None:
    """Issue the receipt marker only after a second full computation matches the first."""
    clips.save(path,record,verify)
    if verify:
        clips.save(path.with_suffix(".verified.json"),dict(record=sha(path)),False)


def verified(path: Path) -> dict:
    """Fail closed on a single pass, a missing marker, or a different submission."""
    marker = path.with_suffix(".verified.json")
    check(marker.is_file() and read(marker)==dict(record=sha(path)),"Missing or changed RGB second pass")
    return read(path)


def registered(gpu: str) -> tuple[dict, dict]:
    """Recheck approved clips against the completed training manifest without opening the archive."""
    path = fit.OUT/"design.json"
    check(sha(path)==TRAINING_DESIGN and read(path)==fit.design(gpu),"Changed RGB training manifest")
    plan = read(clips.OUT/"clips.json")
    raw = read(clips.OUT/"raw.json")
    reference = read(inputs.OUT/"references.json")
    windows = plan["windows"]
    check(plan["collector"]==sha(Path(clips.__file__)) and plan["protocol"]==sha(clips.PROTOCOL)
          and raw["design"]==sha(clips.OUT/"clips.json")
          and set(raw["samples"])=={key for key,_ in clips.batches()}
          and plan["splits"]==dict(fit=4096,probe=384,evaluation=372)
          and len(windows)==len({e for e,_ in windows})==4852 and min(t for _,t in windows)>=0
          and reference["code"]==inputs.sources() and reference["training"]==windows[:4096],
          "Different RGB sources or windows")
    return plan,raw


def design(gpu: str) -> dict:
    paths = [Path(__file__),audit.OUT,fit.OUT/"training.json",
             ROOT/"analysis/mqr_jepa_rgb_content_protocol.md",ROOT/"analysis/mqr_jepa_rgb_content.py",
             ROOT/"analysis/mqr_jepa_predictor_content.py",ROOT/"analysis/mqr_jepa_predictor_forecasts.py",
             ROOT/"test_mqr_jepa_rgb_content.py"]
    return dict(gpu=gpu,code={**fit.design(gpu)["code"],**{str(p.relative_to(ROOT)):sha(p) for p in paths}},
                parts=list(PARTS),primary=fit.PRIMARY,methods=list(fit.RECIPES),snapshots=list(fit.SNAPSHOTS),
                arms=list(ARMS),interventions=list(MEMORY),micro=MICRO)


def trained(gpu: str) -> dict:
    book = audit.read_book(gpu)
    checkup = read(audit.OUT)
    check(checkup["training"]==sha(fit.OUT/"training.json") and
          set(checkup["panels"])==set(map(str,TRAIN)) and
          all(set(r["results"])==set(fit.RECIPES) for r in checkup["panels"].values()),
          "Require all independently checked training records")
    return book


def image_features(model, x: np.ndarray, device: str) -> dict:
    """Only image content crosses the encoder interface. Models have no batch statistics in use."""
    check(not model.training and not model.projector.training and not model.encoder.training
          and x.dtype==np.uint8 and x.shape[1:]==(8,224,224,3) and len(x)>0,"Unexpected RGB clip")
    h,z = [],[]
    for i in range(0,len(x),MICRO):
        imgs = inputs.normalize(x[i:i+MICRO]).to(device)
        raw = torch.cat([fit.visual.extract(model.encoder,block) for block in imgs.flatten(0,1).split(MICRO)])
        h.append(raw.reshape(len(imgs),8,192).cpu().numpy())
        z.append(model.projector(raw).reshape(len(imgs),8,192).cpu().numpy())
    return dict(h=np.concatenate(h),z=np.concatenate(z))


def commands(action: np.ndarray, scale: dict) -> dict:
    """Start at the matched origin and displace by exactly one row across the entire evaluation set."""
    check(action.ndim==3 and action.shape[1:]==(8,10) and len(action)>1 and action.dtype==np.float32
          and np.isfinite(action).all(),"Invalid action sequence")
    u = np.ascontiguousarray(action[:,:7])
    neutral = -np.array(scale["mean"],np.float32)/np.array(scale["std"],np.float32)
    check(neutral.shape==(2,) and np.isfinite(neutral).all(),"Invalid physical zero")
    return dict(keep=u,mismatch=np.roll(u,1,axis=0),neutral=np.tile(neutral,(len(u),7,5)))


def reference(model, start: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
    """Invoke the independent public rollout without adapter hooks."""
    history = torch.zeros_like(blocks[:,:1])
    path = start[:,None]
    for u in blocks.unbind(1):
        path,history = model.rollout_one_step(path,u,history,3)
    check(torch.equal(history[:,:-1],blocks),"Wrong outgoing commands")
    return path[:,1:]

def behavior(result: dict, n: int, primary: bool) -> None:
    check(set(result)==set(ARMS+(MEMORY if primary else ())) and
          all(v.shape==(n,7,192) and np.isfinite(v).all() and v.dtype==np.float32
              for v in result.values()),"Missing causal forecast")
    if primary:
        for key,t in (("reset",1),("swap",2)):
            check(np.array_equal(result[key][:,:t],result["keep"][:,:t]),"Changed an earlier block")


def predict(model, net, start: np.ndarray, plans: dict, primary: bool, device: str) -> dict:
    """Forecast each row from its [192] start and only its own command prefixes."""
    check(start.shape==(len(plans["keep"]),192) and tuple(plans)==ARMS,"Bad forecast inputs")
    result = {k:[] for k in ARMS+(MEMORY if primary else ())}
    for i in range(0,len(start),MICRO):
        rows = slice(i,i+MICRO)
        x = torch.from_numpy(np.ascontiguousarray(start[rows])).to(device)
        u = torch.from_numpy(plans["keep"][rows]).to(device)
        for k,v in result.items():
            a = torch.from_numpy(plans[k][rows]).to(device) if k in plans else u
            y = net.imagine(model,x,a,k if k in MEMORY else "keep")
            v.append(y.cpu().numpy())
        if not i:
            nominal = net.imagine(model,x,u,"off")
            check(torch.equal(nominal,reference(model,x,u)),"Mismatch with public autoregression")
            for t in (1,3,5):
                change = u.clone()
                change[:,t:] += 1.
                counter = net.imagine(model,x,change)
                check(np.array_equal(counter[:,:t].cpu().numpy(),result["keep"][0][:,:t]),
                      "Future command reached the forecast")
    result = {k:np.concatenate(v) for k,v in result.items()}
    behavior(result,len(start),primary)
    return result

def path(w: int, name: str, index: int) -> Path:
    return CACHE/f"s{w}-{name}-{index:03}.npz"


def code(pixels: np.ndarray, target: dict) -> np.ndarray:
    scale = fit.visual.ImageScale(target["center"],target["denominator"])
    return np.concatenate([scale.transform(fit.visual.image_code(pixels[i:i+MICRO]))
                           for i in range(0,len(pixels),MICRO)])


def causal_images(model, net, pictures: np.ndarray, u: np.ndarray, rows: dict, device: str) -> None:
    """Intervene on all later frames before encoding. Even the last prediction must remain fixed."""
    altered = pictures[:MICRO].copy()
    altered[:,1:] = 255-altered[:,1:]
    z = image_features(model,altered,device)["z"]
    start = torch.from_numpy(np.ascontiguousarray(z[:,0])).to(device)
    changed = net.imagine(model,start,torch.from_numpy(u[:MICRO]).to(device))
    check(np.array_equal(z[:,0],rows["evaluation_z"][:MICRO,0]) and
          np.array_equal(changed.cpu().numpy(),rows["keep"][:MICRO]),"Future frame reached the predictor")

def collect(model, net, samples: dict, normalization: dict, primary: bool, device: str) -> dict:
    """Do not expose any subsequent observed image or physical label to the rollout."""
    before = [storage.hashes(m) for m in (model,net)]
    output = {}
    for part in PARTS:
        values = image_features(model,samples[part]["pixels"],device)
        output.update({part+"_"+k:v for k,v in values.items()})
    plans = commands(samples["evaluation"]["command"],normalization)
    output.update(predict(model,net,output["evaluation_z"][:,0],plans,primary,device))
    causal_images(model,net,samples["evaluation"]["pixels"],plans["keep"],output,device)
    check(before==[storage.hashes(m) for m in (model,net)] and all(np.isfinite(v).all() for v in output.values()),
          "Evaluation changed a model or produced a nonfinite value")
    return output


def probe_inputs(raw: dict, pilot: bool) -> dict:
    if not pilot:
        return {part:inputs.raw_part(raw,part) for part in PARTS}
    data = inputs.raw_part(raw,"fit",True)
    return {part:{k:v[i*MICRO:(i+1)*MICRO] for k,v in data.items()} for i,part in enumerate(PARTS)}


@torch.inference_mode()
def submit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    plan,raw = registered(gpu)
    if not args.pilot:
        book = trained(gpu)
        config = design(gpu)
        clips.save(OUT/"design.json",config,args.verify)
        print("Locked RGB content",sha(OUT/"design.json"),flush=True)
    samples = probe_inputs(raw,args.pilot)
    references = read(inputs.OUT/"references.json")
    scale = storage.retrieve(inputs.CACHE/"references.npz",references["arrays"])
    codes = {k:code(v["pixels"],scale) for k,v in samples.items()}
    receipt = dict(inputs={k:{f:digest(t) for f,t in d.items()} for k,d in samples.items()},models={})
    if not args.pilot:
        receipt.update(design=sha(OUT/"design.json"),origins=plan["windows"][4096:],
                       codes=storage.retain(CACHE/"codes.npz",codes,args.verify))
    with sdpa_kernel_context("math"):
        for w in (TRAIN[:1] if args.pilot else TRAIN):
            inventory = receipt["models"][str(w)] = {}
            initial = None
            for idx in (fit.SNAPSHOTS[:1] if args.pilot else fit.SNAPSHOTS):
                cells = inventory[str(idx)] = {}
                for name in fit.RECIPES:
                    if args.pilot:
                        model,net,_ = fit.build(w,name,fit.DEVICE)
                        model.eval().requires_grad_(False)
                        net.eval().requires_grad_(False)
                    else:
                        model,net,_ = fit.restore(w,name,idx,book,fit.DEVICE)
                    values = collect(model,net,samples,plan["normalization"],name==fit.PRIMARY,fit.DEVICE)
                    if idx==0:
                        if initial is None:
                            initial = values
                        check(all(np.array_equal(values[k],v) for k,v in initial.items()) and
                              all(k not in values or np.array_equal(values[k],initial["keep"]) for k in MEMORY),
                              "Initial model did not match upstream outputs")
                    if not args.pilot:
                        cells[name] = storage.retain(path(w,name,idx),values,args.verify)
                    print("Submitted RGB content",w,idx,name,flush=True)
                    del values,net,model
                gc.collect()
                torch.cuda.empty_cache()
    if not args.pilot:
        check(config==design(gpu) and trained(gpu)==book,"Changed training input")
        seal(OUT/"receipts.json",receipt,args.verify)
    print("Verified RGB content",len(receipt["models"]),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    submit(cli.parse_args())
