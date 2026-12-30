"""Validate support-only statistics, submitted training records and motion corrections."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_motion_reference as ref
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_motion_training as run

fit,sha = run.fit,run.sha
OUT = run.OUT/"checked.json"


def array(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


@torch.no_grad()
def nominal(model, current: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Call the unmodified upstream release on the verified prefixes, up to each outgoing u."""
    prev = torch.zeros_like(actions[:,:1])
    predicted = []
    for t,u in enumerate(actions.unbind(1)):
        history,prev = model.rollout_one_step(current[:,:t+1].contiguous(),u,prev,
                                              model.predictor.pos_embedding.size(1))
        predicted.append(history[:,-1])
    check(torch.equal(prev[:,:actions.size(1)],actions),"Action prefix does not match")
    return torch.stack(predicted,1)


@torch.no_grad()
def correction(model, start: torch.Tensor, actions: torch.Tensor, forecast: torch.Tensor,
               parameters: dict, kind: str, method: str) -> dict:
    """Verify the full corrected sequence by induction at the submitted states."""
    current = torch.cat((start[:,None],forecast[:,:-1]),1)
    upstream = nominal(model,current,actions)
    expected,states = ref.rebuild(array(current),array(actions),array(upstream),parameters,kind,method)
    error = ref.deviation(array(forecast),expected,2.e-5,"post-projector correction")
    drift = 0.
    if states is not None and kind not in ("gru","sum"):
        drift = float(abs(np.linalg.norm(states,axis=2)-np.linalg.norm(
            parameters["recurrent.initial"].astype(float))).max(initial=0.))
        check(drift<1.e-10,"Norm loss in double reference")
    return dict(correction=error,double_norm=drift)


@torch.no_grad()
def upstream_loss(model,z: torch.Tensor,actions: torch.Tensor,forecast: torch.Tensor,reference: torch.Tensor,
                  auxiliary: bool) -> dict:
    """The final image is used by the scoring actor only, never by the predictor."""
    actual = z[:,1:-1]
    past = model.action_encoder(actions[:,:-2])
    def actor(x):
        return model.intent_actor.action_mean(x,z[:,None,-1]-x,past)
    return ref.losses(array(z),array(forecast),array(reference),array(actor(forecast[:,:-1])),
                      array(actor(actual)),auxiliary)


def validate_trace(record: dict, ids: list, name: str) -> dict:
    mode,active = run.RECIPES[name]
    check(record["name"]==name and record["kind"]==mode and record["auxiliary"]==active
          and record["before"]["same"] and not record["after"]["same"] and
          record["parameters"]==(31644 if name=="linear" else 31264),"Unexpected model metadata")
    history = record["history_gradient"]
    if mode=="linear":
        check(history is None,"Linear solution contains memory")
    else:
        check(np.isfinite(history) and history>=0. and (history==0.)==(mode in ("instant","last")),
              "Missing or spurious recurrent influence")
    maxima = {}
    check(len(ids)==len(record["trace"])>1,"Missing update")
    for x,row in zip(ids,record["trace"],strict=True):
        expected = row["roll"]+.5*row["motion"]+row["actor"]
        if active:
            expected += .01*(row["spread"]+row["retrieval"])
        norm = np.linalg.norm(list(row["gradients"].values()))
        check(abs(row["loss"]-expected)<2.e-6*(1.+abs(expected)) and
              abs(norm-row["norm"])<1.e-5*(1.+norm) and row["order"]==digest(x.numpy()) and
              len(row["submitted"])==64 and np.isfinite(norm),"Mismatch in update or sampled order")
        check(set(row["gradients"])==set(record["initial"])-{"recurrent.initial"},"Missing gradients")
        for k,v in row["gradients"].items():
            maxima[k] = max(maxima.get(k,0.),v)
    silent = {k for k,v in maxima.items() if v==0.}
    check(silent==({"recurrent.cell.weight_hh"} if mode=="last" else set()),"Hidden dead module")
    return dict(history=history,peak=max(maxima.values()),silent=sorted(silent))


def order(w: int, signature: str) -> list:
    indices = torch.Generator().manual_seed(86513+w)
    samples = torch.stack([torch.randperm(4096,generator=indices) for _ in range(4)])
    check(digest(samples.flatten().numpy())==signature and
          torch.equal(samples.sort(1).values,torch.arange(4096).expand(4,-1)),"Changed source coverage")
    return list(samples.reshape(-1,64))


@torch.no_grad()
def verify_weight(model, data: tuple, w: int, book: dict) -> dict:
    z,u,_ = data
    entry = book["weights"][str(w)]
    ids = order(w,entry["order"])
    check(entry["actions"]==digest(array(u)) and entry["projected"]==digest(array(z)),"Changed samples")
    weights = fit.retrieve(run.CACHE/f"{w}-reference.npz",{"coefficients":entry["coefficients"]})["coefficients"]
    expected = ref.action_fit(array(z),array(u[:,:7]))
    action_error = ref.deviation(weights,expected,2.e-8,"prefix ridge")
    movement = ref.motion(array(u[:,:7]),weights)
    trained = run.pm.motion(u[:,:7],torch.as_tensor(weights,device=z.device))
    check(entry["reference"]==digest(array(trained)),"Changed reference path")
    roundoff = ref.deviation(array(trained),movement,2.e-5,"action reference")
    sample = ids[0].to(z.device)
    first = run.original_roll(model,z[sample,0],u[sample,:7])
    initial = run.original_roll(model,z[:64,0],u[:64,:7])
    reports = {}
    for name,(mode,aux) in run.RECIPES.items():
        receipt,parameters = run.parameters(w,name,book)
        trace = validate_trace(receipt,ids,name)
        check(receipt["initial"]==fit.hashes(run.build(w,name,"cpu")),"Parameter initialization mismatch")
        step = receipt["trace"][0]
        check(step["submitted"]==digest(array(first)) and
              digest(array(initial))==receipt["before"]["live"]==receipt["before"]["frozen"]==
              receipt["after"]["frozen"],"Not the released neutral model")
        losses = upstream_loss(model,z[sample],u[sample],first,trained[sample],aux)
        worst = max(abs(step[k]-v) for k,v in losses.items())
        check(worst<1.e-5,"Reference loss mismatch")
        net = run.restore(w,name,book)
        out = net.imagine(model,z[:64,0],u[:64,:7])
        check(digest(array(out))==receipt["after"]["live"] and
              torch.equal(net.imagine(model,z[:64,0],u[:64,:7],"off"),initial),"Post-fit or off disagreement")
        evidence = correction(model,z[:64,0],u[:64,:7],out,parameters,mode,"keep")
        reports[name] = dict(**trace,**evidence,initial_loss=worst)
        print("Rebuilt fitted motion reader",w,name,flush=True)
    return dict(coefficients=action_error,motion=roundoff,methods=reports)


def audit(verify: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    inputs,raw,_ = run.history.training()
    book = run.training(gpu)
    check(read(run.OUT/"design.json")==book["design"],"Unmatched run")
    result = dict(training=sha(run.OUT/"training.json"),weights={})
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            panel = inputs["weights"][str(w)]
            check(panel["weights"]==book["weights"][str(w)]["upstream"],"Wrong parent")
            model = fit.checkpoint(w,panel)
            frozen = fit.hashes(model)
            data = run.samples(w,"fit",panel,raw,False,fit.DEVICE)
            result["weights"][str(w)] = verify_weight(model,data,w,book)
            check(frozen==fit.hashes(model),"Modified public model")
            del model,data
    check(book==run.training(gpu),"Changed training manifest")
    run.clips.save(OUT,result,verify)
    print("Verified trained motion memories independently",len(TRAIN),len(run.RECIPES),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
