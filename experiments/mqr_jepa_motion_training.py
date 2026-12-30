"""Train the same frozen-coordinate motion predictor with alternative writes and objectives."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_predictor_forecasts as history
from mqr.jepa import predictive_memory as pm

fit,clips,sha = history.fit,history.clips,history.e1.sha256_file
OUT,CACHE = clips.OUT/"motion_content",clips.CACHE/"motion_content"
PROTOCOL = ROOT/"analysis/mqr_jepa_motion_content_protocol.md"
SEED,SHUFFLE,BATCH,EPOCHS = 541907,86513,64,4
RECIPES = {**{k:(k,True) for k in (*pm.CELLS,"linear")},
           **{"plain_"+k:(k,False) for k in ("ring","gru","last")}}
PRIMARY = "ring"


def design() -> dict:
    paths = (Path(__file__),PROTOCOL,Path(pm.__file__),Path(history.__file__),
             ROOT/"analysis/mqr_jepa_motion_training.py", ROOT/"analysis/mqr_jepa_motion_reference.py",
             ROOT/"test_mqr_jepa_predictive_memory.py",ROOT/"test_mqr_jepa_motion_training.py",
             ROOT/"test_mqr_jepa_motion_reference.py",fit.tokens.OUT,clips.OUT/"clips.json",fit.OUT)
    return dict(code={**fit.sources(),**{str(p.relative_to(ROOT)):sha(p) for p in paths}},
                seed=SEED,shuffle=SHUFFLE,batch=BATCH,epochs=EPOCHS,primary=PRIMARY,
                sources=4096,optimizer=dict(name="AdamW",lr=.001,wd=.001,clip=1.),
                methods={k:list(v) for k,v in RECIPES.items()})


def batches(w: int, pilot: bool) -> list:
    check(w in TRAIN,"Unknown upstream weight")
    if pilot:
        return [torch.arange(BATCH)]*2
    rng = torch.Generator().manual_seed(SHUFFLE+w)
    return [x for _ in range(EPOCHS) for x in torch.randperm(4096,generator=rng).split(BATCH)]


def build(w: int, name: str, device: str) -> pm.MotionMemory:
    check(w in TRAIN and name in RECIPES,"Unknown incremental fit")
    torch.manual_seed(SEED+w)
    net = pm.MotionMemory(RECIPES[name][0]).to(device)
    count = sum(x.numel() for x in net.parameters())
    check(count==(31644 if name=="linear" else 31264),"Incorrect model capacity")
    return net


def samples(w: int, part: str, panel: dict, raw: dict, pilot: bool, device: str) -> tuple:
    arrays = fit.features(w,part,panel,raw,pilot)
    return tuple(arrays[k][:(BATCH if pilot else len(arrays[k]))].to(device)
                 for k in ("original","command","previous"))


@torch.no_grad()
def original_roll(model, start: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Run the released implementation without any hooks or adapter."""
    z,history = start[:,None],torch.zeros_like(u[:,:1])
    for command in u.unbind(1):
        z,history = model.rollout_one_step(z,command,history,model.predictor.pos_embedding.size(1))
    check(torch.equal(history[:,:u.size(1)],u),"Upstream command history shifted")
    return z[:,1:]


def history_gradient(model, net, z: torch.Tensor, u: torch.Tensor) -> float | None:
    """Block all paths back to the first write except the recurrent state itself."""
    if net.recurrent is None:
        return None
    fixed = original_roll(model,z[:,0],u[:,:7]).detach()
    prefix = torch.cat((z[:,:1],fixed[:,:-1]),1)
    state = net.initial_state(len(z))
    for j in range(7):
        end,state = net.correct(prefix[:,j],u[:,j],fixed[:,j],state)
        if not j:
            first = state.h
    loss = (end-z[:,7]).square().mean()
    influence = torch.autograd.grad(loss,first,allow_unused=True)[0]
    return 0. if influence is None else float(influence.norm())


@torch.no_grad()
def wiring(model, net, z: torch.Tensor, u: torch.Tensor, expected: torch.Tensor) -> dict:
    """Exercise the actual autoregressive calls before and after fitting."""
    baseline = net.imagine(model,z[:,0],u[:,:7],"off")
    check(torch.equal(baseline,expected),"Disabled branch differs from upstream")
    live = net.imagine(model,z[:,0],u[:,:7])
    altered = u[:,:7].clone()
    altered[:,4:] = 1.-altered[:,4:]
    changed = net.imagine(model,z[:,0],altered)
    check(torch.equal(live[:,:4],changed[:,:4]) and not torch.equal(live[:,4],changed[:,4]),
          "Noncausal rollout or actions ignored")
    return dict(frozen=digest(expected.cpu().numpy()),live=digest(live.cpu().numpy()),
                same=bool(torch.equal(live,expected)))


def update(model, net, z: torch.Tensor, actions: torch.Tensor, compensation: torch.Tensor, auxiliary: bool,
           optimizer: torch.optim.Optimizer) -> dict:
    optimizer.zero_grad(set_to_none=True)
    prediction = net.imagine(model,z[:,0],actions[:,:7])
    loss,terms = pm.objective(model,z,actions,prediction,compensation,auxiliary=auxiliary)
    loss.backward()
    check(all(v.grad is not None for v in net.parameters()),"Disconnected trainable parameter")
    gradients = torch.stack([p.grad.norm() for p in net.parameters()]).tolist()
    by_name = dict(zip(dict(net.named_parameters()),gradients,strict=True))
    if net.kind in ("no_action","no_velocity"):
        start = net.width*2 if net.kind=="no_action" else net.width
        stop = start+(net.action_dim if net.kind=="no_action" else net.width)
        check(not net.recurrent.input.weight.grad[:,start:stop].count_nonzero(),"Masked input changed gradients")
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    values = {k:float(v.detach()) for k,v in dict(terms,loss=loss,norm=norm).items()}
    check(np.isfinite(list(values.values())).all(),"Nonfinite motion objective")
    prediction_hash = digest(prediction.detach().cpu().numpy())
    optimizer.step()
    return dict(submitted=prediction_hash,gradients=by_name,**values)


def train(w: int, name: str, model, z: torch.Tensor, u: torch.Tensor, reference: torch.Tensor, ids: list,
          expected: torch.Tensor, verify: bool, pilot: bool) -> dict:
    kind,use_content = RECIPES[name]
    net = build(w,name,fit.DEVICE)
    start = fit.hashes(net)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001,foreach=False)
    before = wiring(model,net,z[:BATCH],u[:BATCH],expected)
    check(before["same"],"Non-neutral initialization")
    trace = []
    for i,indices in enumerate(ids):
        sample = indices.to(z.device)
        entry = update(model,net,z[sample],u[sample],reference[sample],use_content,optimizer)
        entry["order"] = digest(indices.numpy())
        trace.append(entry)
        if not pilot and (i+1)%64==0:
            print("Checked motion updates",w,name,i+1,flush=True)
    after = wiring(model,net,z[:BATCH],u[:BATCH],expected)
    final = fit.hashes(net)
    check(not after["same"] and all((start[k]==final[k])==k.endswith(".initial") for k in start),
          "Inactive layer or altered initial memory")
    for key in dict(net.named_parameters()):
        present = any(r["gradients"][key]>0. for r in trace[1:])
        check(present!=(kind=="last" and key=="recurrent.cell.weight_hh"),"Unexpected gradient support "+key)
    reached = history_gradient(model,net,z[:BATCH],u[:BATCH])
    check(reached is None or ((reached>0.)==(kind not in ("last","instant")) and np.isfinite(reached)),
          "Incorrect cross-step memory gradient")
    record = dict(weight=w,name=name,kind=kind,auxiliary=use_content,initial=start,final=final,trace=trace,
                  before=before,after=after,parameters=sum(v.numel() for v in net.parameters()),
                  history_gradient=reached)
    if not pilot:
        check(fit.retain(CACHE/f"{w}-{name}.npz",fit.state(net),verify)==final,"Different trained model")
    return record


def training(gpu: str) -> dict:
    book = read(OUT/"training.json")
    check(book["design"]==design() and book["gpu"]==gpu
          and set(book["weights"])==set(map(str,TRAIN)) and
          all(set(v["fits"])==set(RECIPES) for v in book["weights"].values()),"Wrong training manifest")
    return book


def parameters(w: int, name: str, book: dict) -> tuple:
    file = OUT/"fits"/f"{w}-{name}.json"
    check(name in RECIPES and book["weights"][str(w)]["fits"][name]==sha(file),"Changed learning record")
    record = read(file)
    check(record["weight"]==w and record["name"]==name,"Mismatched learning receipt")
    return record,fit.retrieve(CACHE/f"{w}-{name}.npz",record["final"])


def restore(w: int, name: str, book: dict) -> pm.MotionMemory:
    record,values = parameters(w,name,book)
    net = build(w,name,fit.DEVICE)
    net.load_state_dict({k:torch.from_numpy(v) for k,v in values.items()})
    check(fit.hashes(net)==record["final"],"Unexpected loaded parameters")
    return net.eval().requires_grad_(False)


def run(verify: bool, pilot: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    inputs,raw,_ = history.training()
    check(inputs["gpu"]==gpu,"Unexpected upstream device")
    book = dict(gpu=gpu,design={} if pilot else design(),weights={})
    if not pilot:
        clips.save(OUT/"design.json",book["design"],verify)
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            panel = inputs["weights"][str(w)]
            model = fit.checkpoint(w,panel)
            original = fit.hashes(model)
            z,u,_ = samples(w,"fit",panel,raw,pilot,fit.DEVICE)
            ids = batches(w,pilot)
            coeff = pm.action_fit(z,u[:,:7])
            ref = pm.motion(u[:,:7],coeff)
            info = book["weights"][str(w)] = dict(upstream=panel["weights"],fits={},
                     order=digest(torch.cat(ids).numpy()),actions=digest(u.cpu().numpy()),
                     projected=digest(z.cpu().numpy()),reference=digest(ref.cpu().numpy()),
                     coefficients=digest(coeff.cpu().numpy()))
            if not pilot:
                fit.retain(CACHE/f"{w}-reference.npz",dict(coefficients=coeff.cpu().numpy()),verify)
            expected = original_roll(model,z[:BATCH,0],u[:BATCH,:7])
            shared = None
            for name in RECIPES:
                record = train(w,name,model,z,u,ref,ids,expected,verify,pilot)
                if name!="linear":
                    common = {k:v for k,v in record["initial"].items() if not k.endswith(".initial")}
                    shared = shared or common
                    check(shared==common,"Unmatched initialization")
                check(fit.hashes(model)==original and not any(p.grad is not None for p in model.parameters()),
                      "Changed frozen JEPA")
                if not pilot:
                    file = OUT/"fits"/f"{w}-{name}.json"
                    clips.save(file,record,verify)
                    info["fits"][name] = sha(file)
                print("Checked motion reader",w,name,flush=True)
            if pilot:
                print("Verified motion pilot",w,len(RECIPES),torch.cuda.max_memory_reserved(),flush=True)
                return
            del model,z,u,ref,expected
            gc.collect()
            torch.cuda.empty_cache()
    check(book["design"]==design(),"Changed learning protocol")
    clips.save(OUT/"training.json",book,verify)
    print("Verified motion training",len(TRAIN),len(RECIPES),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.verify,args.pilot)
