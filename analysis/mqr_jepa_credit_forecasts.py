"""Score true motion, next-action labels and self-generated plans separately."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motion_content as prior
from analysis import mqr_jepa_motion_training as audit
from analysis import mqr_jepa_predictor_content as metric
from analysis import mqr_jepa_credit_path as path
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_credit_forecasts as run

train, fit, sha = run.train, run.fit, run.sha


def autoregression(training: np.ndarray, given: np.ndarray) -> np.ndarray:
    """Independent ridge for u[t+1] using a constant and only u[1..t]."""
    check(training.ndim == given.ndim == 3 and training.shape[1:] == given.shape[1:]
          and min(len(training),len(given)) > 0 and training.shape[1] >= 5 and
          np.isfinite(training).all() and np.isfinite(given).all(), "Expected aligned command windows")
    output = []
    for j in range(1,5):
        def features(a):
            return np.column_stack((np.ones(len(a)),a[:,:j].reshape(len(a),-1)))
        x = features(training)
        coef = np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@training[:,j])
        output.append(features(given)@coef)
    return np.stack(output,1)


def error(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    check(x.shape == y.shape and x.ndim == 3 and np.isfinite(x).all(), "Different or nonfinite values")
    return ((x.astype(float)-y)**2).mean(-1)


def prediction_metrics(probe, labels: np.ndarray, data: dict, u: np.ndarray) -> dict:
    z = data["projected"]
    rows = {}
    for key,x in (("roll",data["roll"]),("mismatch",data["mismatch"]),
                  ("hold",np.repeat(z[:,:1],7,1))):
        metrics = probe.error(x,labels)
        rows[key+"_geometry"] = .5*(metrics["object"]+metrics["yaw"])
        rows.update({key+"_"+field:value for field,value in metrics.items()})
        rows[key+"_latent"] = error(x,z[:,1:])
    rows.update(actor=error(data["actor"],u[:,1:5]), teacher=error(data["response"],u[:,1:5]),
                plan=error(data["issued"],u[:,:5]), repeat=error(u[:,:4],u[:,1:5]),
                imitation=error(data["actor"],data["response"]))
    return rows


@torch.no_grad()
def validate(model, inputs: dict, data: dict, params: dict, kind: str, method: str) -> tuple:
    """Rebuild histories and goals, including mismatches across the full pool before batching."""
    original, actual, previous = (inputs[k] for k in ("original","command","previous"))
    check(np.array_equal(original.numpy(),data["projected"]), "Different latent frames")
    wrong = torch.cat((actual[-1:],actual[:-1]),0)
    goals = torch.cat((original[-1:,5],original[:-1,5]),0)
    controls, peak = [], {}
    for start in range(0,len(actual),fit.MICRO):
        s = slice(start,start+fit.MICRO)
        def gpu(x):
            return torch.as_tensor(x[s],device=fit.DEVICE)
        z, u = gpu(original), gpu(actual)
        proposal = gpu(data["issued"])
        for key,a in (("roll",u[:,:7]),("plan",proposal),("mismatch",gpu(wrong)[:,:7])):
            values = audit.correction(model,z[:,0],a,gpu(data[key]),params,kind,method)
            for tag,v in values.items():
                peak[tag] = max(peak.get(tag,0.),v)
        past = gpu(previous)[:,0]
        current = z[:,0]
        goal = z[:,5]
        path = gpu(data["plan"])
        for t in range(5):
            h = model.action_encoder(past[:,None])[:,-1]
            command = model.intent_actor.action_mean(current,goal-current,h)
            check(torch.equal(command,proposal[:,t]),"Policy did not consume its own forecast")
            past,current = proposal[:,t].contiguous(),path[:,t]
        embedded = model.action_encoder(u[:,:4])
        def query(state, target):
            return model.intent_actor.action_mean(state,target[:,None]-state,embedded)
        p = gpu(data["roll"])[:,:4]
        check(torch.equal(query(p,goal),gpu(data["actor"])) and
              torch.equal(query(z[:,1:5],goal),gpu(data["response"])), "Wrong response or teacher")
        controls.append(dict(wrong_goal=audit.array(query(p,gpu(goals))),
                             hold_actor=audit.array(query(z[:,:1].expand(-1,4,-1),goal))))
    return peak, {k:np.concatenate([v[k] for v in controls]) for k in controls[0]}


def compare(rows: dict) -> dict:
    """Shared initialization and episode order for every error contrast."""
    def x(name, key, span):
        return np.stack([rows[w][name][key][:,span].mean(1) for w in TRAIN])

    effects = {}
    for field in ("roll_latent","roll_geometry","roll_pusher","roll_speed","actor","plan","imitation"):
        for span in ("first_four","fifth") if field.startswith("roll") else ("next_four",):
            sl = slice(4,5) if span == "fifth" else (slice(1,5) if field == "plan" else slice(4))
            source = x("ring",field,sl)
            values = effects[field+"_"+span] = {}
            for name in run.ARMS:
                if name != "ring":
                    values[name] = metric.contrast(source-x(name,field,sl))
            values["mean_minus_teacher"] = metric.contrast(
                x("mean_only",field,sl)-x("teacher_mean",field,sl))
            if field.startswith("roll"):
                for key in ("hold","mismatch"):
                    values[key] = metric.contrast(source-x("ring",field.replace("roll",key),sl))
            if field == "actor":
                for key in ("teacher","repeat","ridge","hold_actor","wrong_goal"):
                    values["vs_"+key] = metric.contrast(source-x("ring",key,sl))
            for k in ("gru","instant"):
                values["interaction_"+k] = metric.contrast((source-x("stop_ring",field,sl))-
                                                        (x(k,field,sl)-x("stop_"+k,field,sl)))
    return effects


def evaluate(verify: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    record = train.verified.verified(run.OUT / "submitted.json")
    layout = run.design(gpu)
    check(record["design"] == sha(run.OUT / "design.json") and layout == read(run.OUT / "design.json"),
          "Changed study")
    book = run.trained(gpu)
    inventory, raw, plan, _ = train.inputs(gpu)
    check(record["origins"] == plan["windows"][4480:] and set(record["weights"]) == set(map(str,TRAIN)),
          "Wrong scoring origins")
    checked, extras, paths = {}, {}, {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            panel = inventory["weights"][str(w)]
            model = fit.checkpoint(w,panel)
            inputs = fit.features(w,"evaluation",panel,raw)
            support = fit.features(w,"fit",panel,raw)
            z, u = (support[k][:64].to(fit.DEVICE) for k in ("original","command"))
            paths[str(w)] = {}
            for name in train.RECIPES:
                net = train.restore(w,name,book)
                paths[str(w)][name] = path.response(model,net,z,u)
                if name == "ring":
                    paths[str(w)]["ring_reset"] = path.response(model,net,z,u,reset=True)
            del net,z,u,support
            entries = record["weights"][str(w)]
            outputs = {k:fit.retrieve(run.CACHE/f"{w}-{k}.npz",v) for k,v in entries.items()}
            run.behavior(outputs)
            details, additions = {},{}
            for name,spec in run.VARIANTS.items():
                kind, params = "frozen", {}
                if spec.trained != "frozen":
                    item,params = train.parameters(w,spec.trained,book)
                    kind = item["kind"]
                details[name],additions[name] = validate(model,inputs,outputs[name],params,kind,spec.intervention)
                print("Rebuilt actor credit forecast",w,name,flush=True)
            checked[str(w)],extras[w] = details,additions
            del model,inputs,outputs
            torch.cuda.empty_cache()
    # Decode physical labels only after all forecast and actor checks.
    results, rows = {}, {}
    for w in TRAIN:
        panel = inventory["weights"][str(w)]
        probe, labels = prior.fixed_probe(w,panel,raw)
        u = fit.features(w,"evaluation",panel,raw)["command"].numpy()
        support = fit.features(w,"fit",panel,raw)["command"].numpy()
        simple = autoregression(support,u)
        report, raw_rows = {}, {}
        for name,sign in record["weights"][str(w)].items():
            data = fit.retrieve(run.CACHE/f"{w}-{name}.npz",sign)
            sample = prediction_metrics(probe,labels,data,u)
            for key,value in dict(extras[w][name],ridge=simple).items():
                sample[key] = error(value,u[:,1:5])
            check(all(len(v)==372 and np.isfinite(v).all() for v in sample.values()),"Missing rows")
            signatures = fit.retain(run.CACHE/f"{w}-{name}-scores.npz",sample,verify)
            raw_rows[name] = sample
            report[name] = dict(times={k:x.mean(0).tolist() for k,x in sample.items()},
                                rows=signatures, rank=metric.spectrum(data["roll"][:,4])["rank"])
        results[str(w)] = dict(arms=report, probe=digest(probe.coefficients))
        rows[w] = raw_rows
    check(record == train.verified.verified(run.OUT/"submitted.json") and layout == run.design(gpu),
          "Inputs changed while scoring")
    result = dict(submitted=sha(run.OUT/"submitted.json"), checks=checked, paths=paths,
                  weights=results, comparisons=compare(rows))
    train.verified.seal(run.OUT/"scores.json",result,verify)
    print("Verified actor credit forecast scores",len(TRAIN),len(run.ARMS),flush=True)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--verify",action="store_true")
    evaluate(cmd.parse_args().verify)
