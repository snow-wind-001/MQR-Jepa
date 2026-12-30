"""Check raw training grids, initialized weights, objective values and official loss gradients."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_rgb_training as run

fit,sha = run.fit,run.sha
OUT = run.OUT/"checked.json"


def verify_trace(entry: dict, name: str, w: int) -> dict:
    check(entry["name"]==name and entry["seed"]==w and entry["base"]==20947778 and
          entry["memory"]==(0 if run.RECIPES[name]=="frozen" else 31264) and
          set(entry["snapshots"])==set(map(str,run.SNAPSHOTS)),"Wrong training architecture")
    order = torch.randperm(4096,generator=torch.Generator().manual_seed(w+117043)).reshape(128,32)
    check(len(entry["trace"])==len(order),"Missing RGB updates")
    worst,enabled,positive = 0.,0,0
    gradient = {}
    for i,(idx,item) in enumerate(zip(order,entry["trace"],strict=True)):
        x = item["values"]
        check(item["index"]==digest(idx.numpy()) and item["seed"]==93001+1024*w+i and
              set(item["submitted"])=={"z","p","cls","grad"} and
              all(len(v)==64 for v in item["submitted"].values()),"Invalid sample manifest")
        extra = x["extra"]
        if name.startswith("content"):
            check(abs(extra-.05*(x["encoder"]+x["projector"]+x["motion"]))<2.e-6*(1.+abs(extra)),
                  "Different content target")
        elif name=="sadl":
            check(x["active"] in (0.,1.) and extra>=0. and (x["active"]!=0. or extra==0.),
                  "Unexpected SADL bridge")
        else:
            check(extra==0. and x["active"]==0. and x["extra_gradient"]==0.,"Extra loss on an ablation")
        enabled += int(x["active"])
        positive += int(x["extra_gradient"]>0.)
        base = x["pred"]+(.0 if name=="no_sigreg" else .02)*x["demand"]+x["intent"]
        gap = abs(base+extra-x["loss"])/(1.+abs(base)+abs(extra))
        nll = abs(x["intent"]-.1*x["local"]-.05*x["goal"])/(1.+abs(x["intent"]))
        check(gap<.012 and nll<.012 and np.isfinite(list(x.values())).all(),"Invalid BF16 training loss")
        worst = max(worst,gap,nll)
        check(np.isfinite(item["norm"]) and item["norm"]>0. and
              set(item["gradients"])=={"encoder","projection","predictor","output","action","actor","memory"},
              "Missing component gradients")
        for k,v in item["gradients"].items():
            check(np.isfinite(v) and v>=0.,"Invalid gradient")
            gradient[k] = max(gradient.get(k,0.),v)
    check(all((v>0.)==(k!="memory" or run.RECIPES[name]!="frozen") for k,v in gradient.items()),
          "Required module received no gradient")
    return dict(bridge_steps=enabled,auxiliary_steps=positive,peak_gradient=gradient,relative_error=worst)


class CachedInput(nn.Module):
    """Replace the ViT only for checking the loss against upstream on identical CLS values."""
    def __init__(self, features):
        super().__init__()
        self.features = features

    def forward(self, images, interpolate_pos_encoding=True):
        check(len(images)==self.features.size(0)*self.features.size(1),"Wrong number of images")
        return SimpleNamespace(last_hidden_state=self.features.reshape(len(images),1,-1))


def functional_reference(model, net, cfg, bridge, cls: torch.Tensor, u: torch.Tensor,
                         prev: torch.Tensor, target: torch.Tensor, seed: int) -> dict:
    """Check the untouched INTACT step, every head gradient and the upstream visual gradient."""
    import train
    check(net.kind=="frozen","Expected the released architecture")
    start = {k:v.clone() for k,v in model.named_buffers()}
    parameters = [v for k,v in model.named_parameters() if not k.startswith("encoder.")]
    def restore():
        with torch.no_grad():
            for key,value in model.named_buffers():
                value.copy_(start[key])
        torch.manual_seed(seed)
    leaf = cls.detach().requires_grad_(True)
    dummy = u.new_zeros((*u.shape[:2],1))
    harness = SimpleNamespace(model=model,sigreg=bridge.output_regularizer,
                              log_dict=lambda *args,**kwargs:None)
    restore()
    with patch.object(model,"encoder",CachedInput(leaf)),torch.autocast(
            "cuda",dtype=torch.bfloat16,enabled=leaf.is_cuda):
        metrics = train.intact_forward(harness,dict(pixels=dummy,action=u,previous_action=prev),"train",cfg)
    original = torch.autograd.grad(metrics["loss"],[leaf,*parameters])
    running = {k:v.clone() for k,v in model.named_buffers()}
    restore()
    loss,z,p,v = run.heads(model,net,bridge,cfg,"intact",leaf,u,prev,target)
    submitted = torch.autograd.grad(loss,[leaf,*parameters])
    check(torch.equal(loss,metrics["loss"]) and torch.equal(metrics["pred_loss"],v["pred"]) and
          torch.equal(metrics["sigreg_loss"],v["demand"]) and
          all(torch.equal(a,b) for a,b in zip(submitted,original,strict=True)) and
          all(torch.equal(value,running[k]) for k,value in model.named_buffers()),
          "Different reference loss, gradients or batch statistics")
    # Adding a zero readout must preserve the policy, objective and every existing gradient.
    for name in ("ring","content","content_ring","content_gru","content_instant"):
        candidate = run.visual.MotionMemory(run.RECIPES[name]).to(cls.device)
        restore()
        value,_,pred,_ = run.heads(model,candidate,bridge,cfg,name,leaf,u,prev,target)
        gradients = torch.autograd.grad(value,[leaf,*parameters])
        if name=="content":
            content_loss,content_grads = value,gradients
        expected,ref = (content_loss,content_grads) if name.startswith("content") else (loss,original)
        check(p.dtype==pred.dtype and torch.equal(p,pred) and torch.equal(value,expected)
              and all(torch.equal(a,b) for a,b in zip(gradients,ref,strict=True))
              and all(torch.equal(v,running[k]) for k,v in model.named_buffers()),
              "Non-neutral precision or gradient at initialization "+name)
    restore()
    def signature(tensor):
        return digest(tensor.detach().float().cpu().numpy())
    return dict(submitted={k:signature(t) for k,t in
                (("z",z),("p",p),("grad",original[0]),("cls",leaf))},
                loss=float(loss.detach()),tensors=len(original))


def verify_encoder(model, x: torch.Tensor, gradient: torch.Tensor) -> int:
    """Compare one full image chunk with ordinary end-to-end backprop outside autocast."""
    encoder = model.encoder
    chunk = x[:run.MICRO//8]
    desired = gradient[:len(chunk)]
    encoder.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda,cache_enabled=False):
        direct = run.visual.extract(encoder,chunk.flatten(0,1)).reshape_as(desired)
    direct.backward(desired)
    expected = {k:p.grad.detach().clone() for k,p in encoder.named_parameters() if p.grad is not None}
    encoder.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda,cache_enabled=False):
        leaf = run.visual.encode_detached(encoder,chunk,run.MICRO)
    leaf.backward(desired)
    run.visual.replay_encoder(run.MixedVision(encoder),chunk,leaf,run.MICRO)
    actual = {k:p.grad for k,p in encoder.named_parameters() if p.grad is not None}
    check(expected.keys()==actual.keys() and len(actual)>0 and torch.equal(leaf,direct) and
          all(torch.equal(actual[k],v) for k,v in expected.items()),"Visual gradient replay changed")
    encoder.zero_grad(set_to_none=True)
    return len(actual)


def initial(w: int, data: dict, device: str) -> tuple:
    model,net,cfg = run.build(w,"intact",device)
    hashes = {"0."+k:v for k,v in fit.hashes(model).items()}
    bridge = run.regularizer().to(device)
    sample = run.batch(data,run.order(w)[0] if len(data["pixels"])==4096 else torch.arange(32),device)
    x,u,prev,target = sample
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda,cache_enabled=False):
        h = run.visual.encode_detached(model.encoder,x,run.MICRO)
    result = functional_reference(model,net,cfg,bridge,h,u,prev,target,93001+1024*w)
    torch.manual_seed(93001+1024*w)
    loss,_,_,_ = run.heads(model,net,bridge,cfg,"intact",h,u,prev,target)
    grad = torch.autograd.grad(loss,h)[0]
    check(digest(grad.detach().float().cpu().numpy())==result["submitted"]["grad"],"Different input gradient")
    result["encoder_tensors"] = verify_encoder(model,x,grad)
    return hashes,result


def read_book(gpu: str) -> dict:
    book = read(run.OUT/"training.json")
    check(book["design"]==sha(run.OUT/"design.json") and read(run.OUT/"design.json")==run.design(gpu)
          and set(book["receipts"])==set(map(str,TRAIN)) and
          all(set(bucket)==set(run.RECIPES) for bucket in book["receipts"].values()),
          "Missing or changed raw fits")
    return book


def initial_gradients(first: dict, reference: dict) -> dict:
    """Check gradients before joint clipping and quantify the extra readout's share."""
    def original(item):
        return {k:v for k,v in item["gradients"].items() if k!="memory"}
    check(first["submitted"]==reference["submitted"] and original(first)==original(reference),
          "Non-neutral original gradient at step zero")
    norm = first["norm"]
    return dict(norm=norm,memory_fraction=first["gradients"]["memory"]**2/norm**2,
                clip_factor=min(1.,1./(norm+1.e-6)),
                reference_factor=min(1.,1./(reference["norm"]+1.e-6)))


def check_weight(w: int, data: dict, book: dict) -> dict:
    hashes,official = initial(w,data,run.DEVICE)
    results,starts = {},{}
    for name in run.RECIPES:
        path = run.OUT/f"s{w}-{name}.json"
        check(sha(path)==book["receipts"][str(w)][name],"Changed update log")
        for repeat,folder in enumerate(("original","repeat")):
            marker = read(run.OUT/folder/path.name)
            check(marker==dict(design=book["design"],receipt=sha(path),verify=bool(repeat)),
                  "No complete, independent fit for this pass")
        entry = read(path)
        trace = verify_trace(entry,name,w)
        for index in run.SNAPSHOTS:
            expected = entry["snapshots"][str(index)]
            fit.retrieve(run.location(w,name,index),expected)
            trainable = {k:v for k,v in expected.items() if k.startswith("0.")}
            if not index:
                check(trainable==hashes,"Different initialization")
            else:
                for field in ("encoder","predictor","intent_actor","projector","pred_proj","action_encoder"):
                    check(any(v!=hashes[k] for k,v in trainable.items()
                              if k.startswith("0."+field+".") and k.endswith("weight")),
                          "Missing update "+field)
        first = entry["trace"][0]
        starts[name] = first
        for key in ("cls","z","p"):
            check(first["submitted"][key]==official["submitted"][key],"Non-neutral start "+name+" "+key)
        if name=="intact":
            check(first["values"]["loss"]==official["loss"] and first["submitted"]==official["submitted"],
                  "Original RGB step not reproduced")
        results[name] = trace
        print("Checked raw model",w,name,flush=True)
    for name,first in starts.items():
        origin = "intact" if name=="ring" else "content" if name.startswith("content") else name
        results[name]["initial"] = initial_gradients(first,starts[origin])
    return dict(official=official,results=results)


def audit(args) -> None:
    gpu = run.bind()
    from sdpa_policy import sdpa_kernel_context
    data = run.inputs.load(args.pilot)
    with sdpa_kernel_context("math"):
        if args.pilot:
            initial(0,data,run.DEVICE)
            print("Verified original training gradients",flush=True)
            return
        manifest = read_book(gpu)
        panels = {}
        for w in TRAIN:
            panels[str(w)] = check_weight(w,data,manifest)
            gc.collect()
            torch.cuda.empty_cache()
    check(read_book(gpu)==manifest,"Input changed")
    run.clips.save(OUT,dict(training=sha(run.OUT/"training.json"),panels=panels),args.verify)
    print("Verified image-based training",len(panels),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--pilot",action="store_true")
    audit(cli.parse_args())
