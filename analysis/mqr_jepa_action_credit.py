"""Independently rebuild actor targets, NLL gradients, memory writes and historical controls."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motion_training as baseline
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest
from experiments import mqr_jepa_action_credit as run

fit, old, sha = run.fit, run.old, run.sha
array = baseline.array
FIELDS = ("p","credit","base","mean","log_std")
STEPS = (0,63,127,191,255)


def query(model, p: torch.Tensor, z: torch.Tensor, u: torch.Tensor, mode: str, split: bool) -> tuple:
    """Use direct displacement, explicit upstream history and the Gaussian log score."""
    x = p[:, :4].detach().requires_grad_(True)
    g = z[:,5].detach()
    if mode == "wrong_goal":
        g = torch.cat((g[-1:],g[:-1]))
    commands = u[:,:4].detach()
    if split:
        scores = []
        for t in range(4):
            encoded = model.action_encoder(commands[:,t:t+1])[:,0]
            scores.append(model.intent_actor(x[:,t], g-x[:,t], encoded))
        mu, log = (torch.stack(vals,1) for vals in zip(*scores))
    else:
        mu, log = model.intent_actor(x, g[:,None]-x, model.action_encoder(commands))
    teacher = model.intent_actor.action_mean(z[:,1:5], g[:,None]-z[:,1:5], model.action_encoder(commands))
    residual = mu-u[:,1:5]
    actual_log = log.detach() if mode == "fixed_scale" else log
    # Retain E1's order of the two reductions for the bitwise check.
    nll = (.5*(residual.square()*torch.exp(-2*actual_log)+2*actual_log)).mean(-1).mean()
    mse = residual.square().mean()
    teacher_error = (mu-teacher.detach()).square().mean()
    value = dict(mean_only=mse,teacher_mean=teacher_error).get(mode,nll)*.05
    grad, = torch.autograd.grad(value,x)
    return tuple(map(array,(mu,log,grad))), dict(extra=value.item(),nll=nll.item(),mse=mse.item(),
                                              teacher=teacher_error.item(),log_std=log.mean().item())


def gradient_relative(actual: np.ndarray, saved: np.ndarray) -> float:
    """Check each query row at its own gradient scale, including silent rows."""
    check(actual.shape == saved.shape and actual.ndim == 3, "Unexpected query gradients")
    err = np.linalg.norm(actual.astype(float)-saved,axis=-1)
    bound = 1.e-7+1.e-4*np.linalg.norm(saved.astype(float),axis=-1)
    check((err <= bound).all(), "Independent actor gradient discrepancy")
    return float((err/bound).max())


def proof(model, row: dict, data: dict, mode: str, z: torch.Tensor, u: torch.Tensor,
          movement: torch.Tensor) -> dict:
    p = torch.as_tensor(data["p"],device=z.device)
    check(digest(data["p"]) == row["submitted"], "Swapped forecast")
    with torch.no_grad():
        check_loss = baseline.upstream_loss(model,z,u,p,movement,True)
    check(max(abs(v-row[k]) for k,v in check_loss.items()) < 1.e-5, "Changed original objective")
    p = p.detach().requires_grad_(True)
    loss, _ = run.pm.objective(model,z,u,p,movement,auxiliary=True)
    prev, = torch.autograd.grad(loss,p)
    check(np.array_equal(array(prev[:,:4]),data["base"]), "Wrong old forecast derivative")
    desired, values = query(model,p,z,u,mode,False)
    keys = ("mean","log_std","credit")
    check(all(np.array_equal(x,data[k]) for k,x in zip(keys,desired,strict=True))
          and all(v == row[k] for k,v in values.items()), "Wrong actor, target or credit gradient")
    check(run.credit.alignment(prev[:,:4],torch.as_tensor(data["credit"],device=p.device)) == row["align"],
          "Incorrect direct training gradients")
    actual, separate = query(model,p,z,u,mode,True)
    check(all(np.allclose(x,data[k],rtol=1.e-4,atol=1.e-5) for k,x in zip(keys[:2],actual[:2],strict=True))
          and all(abs(v-row[k]) <= 1.e-5+1.e-4*abs(row[k]) for k,v in separate.items()),
          "Four separate actor calls differ")
    return dict(gradient=gradient_relative(actual[-1],data["credit"]),
                output=max(float(np.abs(data[k]-v).max()) for k,v in zip(keys[:2],actual[:2],strict=True)),
                loss=max(abs(v-row[k]) for k,v in separate.items()))


def trace(record: dict, ids: list) -> dict:
    name, kind, mode = (record[k] for k in ("name","kind","objective"))
    check((kind,mode) == run.RECIPES[name] and len(record["trace"]) == 256, "Wrong objective or budget")
    checked = baseline.validate_trace(dict(record,name=kind), ids, kind)
    for row in record["trace"]:
        term = dict(mean_only="mse",teacher_mean="teacher").get(mode,"nll")
        align = row["align"]
        check(abs(row["extra"]-.05*row[term]) <= 2.e-6*(1.+abs(row["extra"]))
              and abs(row["total"]-(row["loss"]+row["extra"])) <= 2.e-6*(1.+abs(row["total"]))
              and len(align["per_time"]) == 4 and min(align["per_time"]) > 0.
              and abs(align["cosine"]) < 1.000001 and 0 <= row["lower"]+row["upper"] <= 1.000001
              and abs(np.linalg.norm(align["per_time"])-align["added"]) < 1.e-8*(1.+align["added"])
              and abs(align["added"]-align["base"]*align["ratio"]) < 1.e-8*(1.+align["added"]),
              "Bad auxiliary supervision record")
    return checked


def audit(verify: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    book = run.training(gpu)
    inventory, raw, _, base_book = run.inputs(gpu)
    report = dict(training=sha(run.OUT/"training.json"), weights={})
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            original = base_book["weights"][str(w)]
            exercise = book["weights"][str(w)]
            check(all(exercise[k] == v for k,v in original.items() if k != "fits"), "Different source data")
            ids = baseline.order(w,exercise["order"])
            panel = inventory["weights"][str(w)]
            z,u,_ = old.samples(w, "fit", panel, raw, False, fit.DEVICE)
            check(digest(array(z)) == exercise["projected"] and digest(array(u)) == exercise["actions"],
                  "Unmatched sample coordinates")
            coeff = fit.retrieve(old.CACHE / f"{w}-reference.npz",
                                 {"coefficients":exercise["coefficients"]})["coefficients"]
            movement = run.pm.motion(u[:,:7],torch.tensor(coeff, device=z.device))
            check(digest(array(movement)) == exercise["reference"], "Different movement reference")
            model = fit.checkpoint(w,panel)
            neutral = old.original_roll(model,z[:64,0],u[:64,:7])
            first = old.original_roll(model,z[ids[0],0],u[ids[0],:7])
            verified = report["weights"][str(w)] = {}
            for name,(kind,mode) in run.RECIPES.items():
                record, parameters = run.parameters(w,name,book)
                check(record["initial"] == fit.hashes(old.build(w,kind,"cpu"))
                      and record["before"]["frozen"] == digest(array(neutral)) == record["before"]["live"]
                      and record["trace"][0]["submitted"] == digest(array(first)), "Changed initial memory")
                detail = trace(record,ids)
                if mode == "stop":
                    run.blocked(record,old.parameters(w,kind,base_book)[0])
                saved = fit.retrieve(run.CACHE / f"{w}-{name}-audit.npz", record["evidence"])
                check(saved.keys() == {f"{i}_{k}" for i in STEPS for k in FIELDS}, "Missing audit batch")
                proofs = {}
                for i in STEPS:
                    sample = ids[i].to(z.device)
                    proof_data = {k:saved[f"{i}_{k}"] for k in FIELDS}
                    proofs[str(i)] = proof(model,record["trace"][i],proof_data,mode,z[sample],u[sample],
                                           movement[sample])
                net = run.restore(w,name,book)
                with torch.no_grad():
                    out = net.imagine(model,z[:64,0],u[:64,:7])
                    check(digest(array(out)) == record["after"]["live"] and
                          torch.equal(net.imagine(model,z[:64,0],u[:64,:7],"off"),neutral),
                          "Changed deployed forecast")
                    correction = baseline.correction(model,z[:64,0],u[:64,:7],out,parameters,kind,"keep")
                verified[name] = dict(detail, proofs=proofs, **correction)
                print("Rebuilt actor supervision",w,name,flush=True)
            del model,net,movement,z,u
            torch.cuda.empty_cache()
    check(book == run.training(gpu), "Changed models")
    run.verified.seal(run.OUT/"checked.json",report,verify)
    print("Verified independent actor supervision",len(TRAIN),len(run.RECIPES),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    audit(parser.parse_args().verify)
