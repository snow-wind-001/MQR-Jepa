"""Matched, small-sample, image-to-action INTACT training with an optional motion memory."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_rgb_inputs as inputs

visual,fit,sha = inputs.visual,inputs.fit,inputs.sha
clips,e1 = inputs.clips,inputs.e1
OUT,CACHE = inputs.OUT/"training",inputs.CACHE/"training"
PROTOCOL = ROOT/"analysis/mqr_jepa_rgb_training_protocol.md"
SADL = ROOT/"UsedCode/JEPA/SADL/src/model/collapse_study/regularizers.py"
N,BATCH,MICRO = 4096,32,16
SNAPSHOTS = (0,32,64,128)
RECIPES = {"intact":"frozen","no_sigreg":"frozen","sadl":"frozen","ring":"ring",
           "content":"frozen","content_ring":"ring","content_gru":"gru","content_instant":"instant"}
PRIMARY = "content_ring"
DEVICE = fit.DEVICE


def design(gpu: str) -> dict:
    files = (Path(__file__),SADL,PROTOCOL,inputs.OUT/"references.json",
             ROOT/"analysis/mqr_jepa_rgb_training.py",ROOT/"test_mqr_jepa_rgb_training.py")
    return dict(gpu=gpu,code={**inputs.sources(),**{str(p.relative_to(ROOT)):sha(p) for p in files}},
                recipes=RECIPES,primary=PRIMARY,weights=list(TRAIN),batch=BATCH,micro_images=MICRO,
                snapshots=list(SNAPSHOTS),clips=N,epochs=1,learning_rate=.0005,decay=.001,clip=1.,
                seed_order=117043,seed_drop=93001,seed_net=87013,precision="bf16 mixed, adapter fp32",
                config="INTACT-JEPA intact_goal + data=pusht, image training")


def regularizer() -> nn.Module:
    """Load the original implementation by file, avoiding module-name collisions with INTACT."""
    import module
    check(Path(module.__file__).resolve()==e1.REFERENCE/"module.py","Mismatched demand loss")
    spec = importlib.util.spec_from_file_location("sadl_original_regularizers",SADL)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    return source.CanonicalCapacityMatching(module.SIGReg(knots=17,num_proj=1024),
        output_weight=.02,bridge_weight=.01,mode="reference_excitation_free_energy",
        demand_alpha=.5,ridge=.001,snr=9.)


def build(w: int, name: str, device: str) -> tuple:
    """Fresh ViT, projector, actor and predictor. No released checkpoint or distilled label."""
    import train
    from hydra import compose,initialize_config_dir

    check(name in RECIPES and w in TRAIN and Path(train.__file__).resolve()==e1.REFERENCE/"train.py",
          "Unexpected training program")
    with initialize_config_dir(version_base=None,config_dir=str(e1.REFERENCE/"config/train")):
        cfg = compose(config_name="intact_goal",overrides=["data=pusht",f"seed={w}"])
    cfg.model.intent_actor.action_dim = cfg.model.action_encoder.input_dim = 10
    check(cfg.init_weights_path is None and cfg.history_size==3 and cfg.num_frames==8 and
          cfg.model.encoder.pretrained is False and cfg.model.intent_mode=="goal_displacement"
          and cfg.loss.forward_weight==1. and cfg.loss.sigreg.weight==.02 and
          cfg.loss.intent.local_weight==.1 and cfg.loss.intent.goal_weight==.05,"Changed training defaults")
    torch.manual_seed(w)
    model = train.build_model(cfg).train().to(device)
    check(sum(p.numel() for p in model.parameters())==20947778 and
          all(p.requires_grad for p in model.parameters()),"Frozen or changed network")
    torch.manual_seed(87013+w)
    net = visual.MotionMemory(RECIPES[name]).train().to(device)
    return model,net,cfg


def order(w: int) -> torch.Tensor:
    """Every support source appears in exactly one optimizer update."""
    check(w in TRAIN,"Unknown initialization")
    return torch.randperm(N,generator=torch.Generator().manual_seed(117043+w)).reshape(-1,BATCH)


def batch(data: dict, ids: torch.Tensor, device: str) -> tuple:
    x = inputs.normalize(data["pixels"][ids.numpy()]).to(device)
    other = [torch.from_numpy(data[k][ids.numpy()]).to(device) for k in ("command","previous","target")]
    return x,*other


def heads(model, net, bridge, cfg, name: str, h: torch.Tensor, u: torch.Tensor,
          prev: torch.Tensor, target: torch.Tensor) -> tuple:
    """Use full-batch public predictor, SIGReg and actor. Never detach the original JEPA targets."""
    import train
    check(name in RECIPES and net.kind==RECIPES[name] and h.shape==(BATCH,8,192)
          and u.shape==prev.shape==(BATCH,8,10) and torch.equal(u[:,:-1],prev[:,1:]),
          "Wrong model or image batch")
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=h.is_cuda):
        z = model.projector(h.flatten(0,1)).reshape_as(h)
        action = model.action_encoder(u)
        original = train.predict_adjacent_latents(model,z,action,3)
        prediction = visual.adjacent(net,z,u,original).to(original.dtype)
        error = (prediction-z[:,1:]).square().mean()
        demand = bridge.output_regularizer(z.transpose(0,1))
        intent = train.paired_intent_action_loss(model,z,prev[:,:-1],u[:,:-1],cfg)
        basic = error+(.0 if name=="no_sigreg" else .02)*demand+intent["intent_loss"]
    zero = h.new_zeros((),dtype=torch.float32)
    bonus,active = zero,zero
    if name=="sadl":
        item = bridge(h,z.transpose(0,1),output_loss=demand)
        bonus,active = item["rvp_loss"],item["bridge_active"]
    additional = visual.image_losses(h,z,prediction,target)
    if name.startswith("content"):
        bonus = .05*sum(additional.values())
    if name=="sadl":
        gh,gz = torch.autograd.grad(bonus,(h,z),retain_graph=True,allow_unused=True)
        check(gz is None and gh is not None,"Supply corrected the projector endpoint directly")
        gradient = gh.norm()
    else:
        gradient = torch.autograd.grad(bonus,h,retain_graph=True)[0].norm() if bonus.requires_grad else zero
    total = basic+bonus
    stats = dict(loss=total,pred=error,demand=demand,intent=intent["intent_loss"],
                 local=intent["local_nll"],goal=intent["goal_nll"],extra=bonus,
                 extra_gradient=gradient,active=active,**additional)
    return total,z,prediction,stats


class MixedVision(nn.Module):
    """Confine autocast to ViT forward. The replay loop must backpropagate outside autocast."""
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, x: torch.Tensor, **kwargs):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda,cache_enabled=False):
            return self.encoder(x,**kwargs)


def step(modules: tuple, bridge: nn.Module, name: str, data: tuple, optimizer, seed: int,
         micro: int=MICRO) -> dict:
    model,net,cfg = modules
    x,u,prev,target = data
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda,cache_enabled=False):
        leaf = visual.encode_detached(model.encoder,x,micro)
    torch.manual_seed(seed)
    loss,z,p,stats = heads(model,net,bridge,cfg,name,leaf,u,prev,target)
    loss.backward()
    def hashed(v):
        return digest(v.detach().float().cpu().numpy())
    submitted = {k:hashed(v) for k,v in (("cls",leaf),("z",z),("p",p),("grad",leaf.grad))}
    values = {k:float(v.detach()) for k,v in stats.items()}
    check(all(np.isfinite(v) for v in values.values()),"Training diverged")
    del z,p,loss,stats
    visual.replay_encoder(MixedVision(model.encoder),x,leaf,micro)
    gradients = {}
    for k,component in (("encoder",model.encoder),("projection",model.projector),
                        ("predictor",model.predictor),("output",model.pred_proj),("action",model.action_encoder),
                        ("actor",model.intent_actor),("memory",net)):
        lengths = [v.grad.detach().float().norm() for v in component.parameters() if v.grad is not None]
        gradients[k] = float(torch.stack(lengths).norm()) if lengths else 0.
    parameters = [*model.parameters(),*net.parameters()]
    norm = float(nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True,foreach=False))
    optimizer.step()
    return dict(values=values,submitted=submitted,gradients=gradients,norm=norm,seed=seed)


def location(w: int, name: str, index: int) -> Path:
    return CACHE/f"s{w}-{name}-{index:03}.npz"


def snapshot(model, net, w: int, name: str, index: int, verify: bool) -> dict:
    state = {str(i)+"."+k:v for i,m in enumerate((model,net)) for k,v in fit.state(m).items()}
    return fit.retain(location(w,name,index),state,verify)


def restore(w: int, name: str, index: int, manifest: dict, device: str) -> tuple:
    check(index in SNAPSHOTS and name in RECIPES and w in TRAIN,"Unknown model snapshot")
    receipt = OUT/f"s{w}-{name}.json"
    check(sha(receipt)==manifest["receipts"][str(w)][name],"Changed raw training receipt")
    metadata = read(receipt)
    state = fit.retrieve(location(w,name,index),metadata["snapshots"][str(index)])
    model,net,cfg = build(w,name,device)
    for i,m in enumerate((model,net)):
        prefix = str(i)+"."
        m.load_state_dict({k[len(prefix):]:torch.from_numpy(v) for k,v in state.items() if k.startswith(prefix)})
        m.eval().requires_grad_(False)
    return model,net,cfg


def adam(model,net):
    return torch.optim.AdamW([*model.parameters(),*net.parameters()],lr=.0005,weight_decay=.001,
                             foreach=False,fused=False)

def train_one(w: int, name: str, data: dict, verify: bool, pilot: bool, micro: int) -> dict:
    modules = build(w,name,DEVICE)
    model,net,cfg = modules
    bridge = regularizer().to(DEVICE)
    optimizer = adam(model,net)
    trace,states = [],{}
    if not pilot:
        states["0"] = snapshot(model,net,w,name,0,verify)
    ids = torch.arange(BATCH)[None].repeat(2,1) if pilot else order(w)
    for i,index in enumerate(ids):
        sample = batch(data,index,DEVICE)
        entry = step(modules,bridge,name,sample,optimizer,93001+1024*w+i,micro)
        trace.append(dict(index=digest(index.numpy()),**entry))
        del sample
        if not pilot and i+1 in SNAPSHOTS:
            states[str(i+1)] = snapshot(model,net,w,name,i+1,verify)
        if not pilot and (i+1)%16==0:
            print("Checked RGB updates",w,name,i+1,flush=True)
    return dict(seed=w,name=name,base=sum(v.numel() for v in model.parameters()),
                memory=sum(v.numel() for v in net.parameters()),trace=trace,snapshots=states)


def bind() -> str:
    gpu = fit.bind()
    for name in ("INTACT_CAPACITY_REUSE_STATS","INTACT_CAPACITY_FAST_LINALG","INTACT_SKIP_SLOGDET_CHECKS"):
        os.environ[name] = "0"
    return gpu


def pass_marker(w: int, name: str, verify: bool, resume: bool) -> bool:
    """Recover at whole-fit boundaries, never sharing work between original and repeat passes."""
    check(w in TRAIN and name in RECIPES,"Unknown model")
    marker = OUT/("repeat" if verify else "original")/f"s{w}-{name}.json"
    if resume and not marker.exists():
        return False
    receipt = OUT/f"s{w}-{name}.json"
    contents = read(receipt)
    check(contents["seed"]==w and contents["name"]==name and len(contents["trace"])==N//BATCH and
          set(contents["snapshots"])==set(map(str,SNAPSHOTS)),"Incomplete training run")
    signature = dict(design=sha(OUT/"design.json"),receipt=sha(receipt),verify=verify)
    if resume:
        check(read(marker)==signature,"Different completed training run")
        for t in SNAPSHOTS:
            fit.retrieve(location(w,name,t),contents["snapshots"][str(t)])
    else:
        clips.save(marker,signature,False)
    return True


def run(args) -> None:
    gpu = bind()
    from sdpa_policy import sdpa_kernel_context

    check(not (args.pilot and args.resume) and
          (args.pilot or (not args.methods and args.micro==MICRO)),"Only a pilot may vary the training run")
    steps = args.methods or tuple(RECIPES)
    if not args.pilot:
        config = design(gpu)
        clips.save(OUT/"design.json",config,args.verify)
        print("Locked RGB training",sha(OUT/"design.json"),flush=True)
    data = inputs.load(args.pilot)
    book = {}
    with sdpa_kernel_context("math"):
        for w in (TRAIN[:1] if args.pilot else TRAIN):
            book[str(w)] = {}
            for name in steps:
                path = OUT/f"s{w}-{name}.json"
                if args.resume and pass_marker(w,name,args.verify,True):
                    book[str(w)][name] = sha(path)
                    print("Rechecked completed fit",w,name,flush=True)
                    continue
                start = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                receipt = train_one(w,name,data,args.verify,args.pilot,args.micro)
                if not args.pilot:
                    clips.save(path,receipt,args.verify)
                    pass_marker(w,name,args.verify,False)
                    book[str(w)][name] = sha(path)
                print("Checked RGB fit",w,name,len(receipt["trace"]),torch.cuda.max_memory_allocated(),
                      torch.cuda.max_memory_reserved(),round(time.monotonic()-start,3),flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if not args.pilot:
        check(design(gpu)==config,"Changed RGB training configuration")
        clips.save(OUT/"training.json",dict(design=sha(OUT/"design.json"),receipts=book),args.verify)
    print("Verified RGB fits",len(book),len(steps),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Recheck completed fits of this pass after interruption")
    parser.add_argument("--micro",type=int,default=MICRO)
    parser.add_argument("--methods",nargs="+",choices=tuple(RECIPES))
    run(parser.parse_args())
