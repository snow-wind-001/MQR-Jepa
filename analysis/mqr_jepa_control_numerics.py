"""Factorial numerical diagnostics on two locked input batches, without scoring."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intervention_control as ic
from analysis import mqr_jepa_response_precision as rp
from analysis.mqr_jepa_intact_audit import check, digest, read

trial, run = rp.trial, ic.run
OUT = trial.OUT/"precision_cases.json"


def report(gradient: torch.Tensor, reference: np.ndarray) -> dict:
    """Original rowwise norm and scalar discrepancies against the native record."""
    a = gradient.detach().cpu().numpy()
    return dict(sha=digest(a), absolute=float(abs(a-reference).max()),
                **rp.discrepancy(a, reference))


def response(tf32: bool, create: bool, model, record: dict) -> dict:
    seen = record["live"]
    traj, proposal = rp.audit.replay.trajectory(seen["seen"],seen["nominal"]), record["ring"]
    z, u = [torch.tensor(x, device="cuda") for x in traj]
    u.requires_grad_()
    path = rp.ref.raw.graph(model,z[:,0],u)
    # Fixed cotangent across cells, including cells with a changed primal.
    error = torch.tensor(proposal["error"],device="cuda")
    objective = .5*((path[:,-1]-path[:,-1].detach())+error).square().sum()
    gradient, = torch.autograd.grad(objective,u,create_graph=create)
    diff = (path-z).detach().abs().max().item()
    if tf32:
        check(diff==0., "Unexpected native endpoint")
    return dict(cudnn=tf32, create_graph=create, trajectory=diff,
                gradient=report(gradient,proposal["gradient"]))


def interaction(tf32: bool, create: bool, model, net, data: dict, plans: dict) -> dict:
    x, y, u = [torch.tensor(data[k],device="cuda") for k in ("start","goal","commands")]
    p = ic.nominal(model,x,u.requires_grad_())
    d = net(x,p,u,"keep").adjustment[:,-1]
    h = p[:,-1]
    def grad(v, e):
        # No higher derivatives are requested here. Drop each graph after recording its VJP.
        return torch.autograd.grad(v,u,e.detach(),retain_graph=True,create_graph=create)[0].detach()
    g = {key:grad(v,v-y) for key,v in (("ring",h+d), ("slope",h+(d-d.detach())),
        ("backward",h),("value",h+d.detach()))}
    term = grad(d,d)
    raw = {k:v.detach().double() for k,v in g.items()}
    mixed = raw["ring"]-raw["slope"]-raw["value"]+raw["backward"]-term.detach().double()
    diff = float(abs(p.detach().cpu().numpy()-data["path"]).max())
    if tf32:
        check(diff==0., "Changed native prefix")
    return dict(cudnn=tf32, create_graph=create, trajectory=diff,
                gradients={k:report(v,plans[k]["gradient"]) for k,v in g.items()},
                mixed=ic.precision.row_errors(mixed.cpu().numpy(),5.e-5*(1.+term.detach().double().abs().cpu().numpy())))


def main(verify: bool) -> None:
    gpu = trial.fork.e1.bind_gpu()
    import eval as evaluator
    from sdpa_policy import sdpa_kernel_context

    config = rp.provenance("planar",0)
    pilot = run.pilot_record()
    root,cache = trial.root("planar",0)
    key = "pusht-s42-e32223"
    stage = read(root/"submitted.json")["batches"][key]["ring"]
    first = rp.audit.replay.read_case(cache/key/"ring",stage)
    code = {p.name:rp.sha(p) for p in (Path(__file__), Path(ic.__file__), Path(ic.precision.__file__),
                                      Path(run.__file__), Path(rp.__file__))}
    index, = pilot["cells"]
    stage = run.CACHE/"pilot"
    file = stage/"cells"/(index+".json")
    check(rp.sha(file)==pilot["cells"][index], "Missing pilot")
    cell = read(file)
    views = ic.fit.retrieve(stage/index/"initial.npz",cell["initial"])
    plans = {n:ic.fit.retrieve(stage/index/("first_"+n+".npz"),cell["prefixes"][n]["first"])
             for n in ("ring","slope","backward","value")}
    original = torch.backends.cudnn.allow_tf32
    check(original and not torch.backends.cuda.matmul.allow_tf32, "Unexpected initial precision")
    table = dict(first=[], second=[], gpu=gpu, code=code, response=config, pilot=pilot)
    with sdpa_kernel_context("math"):
        try:
            with trial.kernel.load_model(evaluator,"pusht",42) as model:
                for tf32 in (False,True):
                    torch.backends.cudnn.allow_tf32 = tf32
                    for create in (False,True):
                        table["first"].append(response(tf32,create,model,first))
            torch.backends.cudnn.allow_tf32 = original
            del model
            torch.cuda.empty_cache()
            model = ic.fit.checkpoint(0,read(ic.fit.tokens.OUT)["weights"]["0"])
            net = run.training.restore(0,"ring",run.training.verified(gpu),ic.fit.DEVICE)
            for tf32 in (False,True):
                torch.backends.cudnn.allow_tf32 = tf32
                for create in (False,True):
                    table["second"].append(interaction(tf32,create,model,net,views,plans))
        finally:
            torch.backends.cudnn.allow_tf32 = original
    check(not torch.backends.cuda.matmul.allow_tf32, "Changed matmul setting")
    rp.save(OUT,table,verify)
    if verify:
        rp.save(OUT.with_suffix(".verified.json"),dict(record=rp.sha(OUT)),False)
    print("Verified precision contrasts",len(table["first"]),len(table["second"]),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    main(cli.parse_args().verify)
