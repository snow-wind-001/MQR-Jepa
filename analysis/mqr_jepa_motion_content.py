"""Inspect causal movement and anti-collapse controls independently of the trained module."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_motion_scores as scores
from analysis import mqr_jepa_predictor_forecasts as prior
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_motion_content as run

train,fit,sha = run.train,run.fit,run.sha
checkup = run.checked
OUT = train.OUT/"content.json"
CACHE = train.CACHE/"rows"


def command(u: np.ndarray, spec: str, scale: dict) -> np.ndarray:
    out = u[:,:7].copy()
    if spec=="neutral":
        mean,std = (np.array(scale[k],dtype=u.dtype) for k in ("mean","std"))
        out[:] = np.tile(-mean/std,5)
    elif spec=="mismatch":
        out = np.concatenate((out[-1:],out[:-1]),axis=0)
    elif spec=="reverse":
        out[:,:5] = u[:,4::-1]
    else:
        check(spec=="actual","Unexpected intervention")
    return out


def get(w: int, label: str, record: dict) -> dict:
    return fit.retrieve(run.CACHE/f"{w}-{label}.npz",record[label])


@torch.no_grad()
def verify(model, manifest: dict, w: int, name: str, tensors: dict, views: dict, scale: dict) -> dict:
    """Rebuild the predictor on its own prefix, and the actor from the verified earlier result."""
    spec = run.VARIANTS[name]
    kind = train.RECIPES[spec.trained][0] if spec.trained!="frozen" else "frozen"
    weights = {} if kind=="frozen" else train.parameters(w,spec.trained,manifest)[1]
    u = command(tensors["command"].numpy(),spec.stimulation,scale)
    actual = spec.stimulation=="actual"
    check(actual==(name in run.MATCHED),"Intervention mismatch")
    if actual:
        check(np.array_equal(views["projected"],tensors["original"].numpy()),"Projected labels changed")
    extrema = {}
    for start in range(0,len(u),fit.MICRO):
        s = slice(start,start+fit.MICRO)
        def gpu(x):
            return torch.as_tensor(x[s],device=fit.DEVICE)
        z = gpu(tensors["original"])
        commands,trajectory = gpu(u),gpu(views["roll"])
        def inspect(actions,path):
            r = checkup.correction(model,z[:,0],actions,path,weights,kind,spec.intervention)
            for k,x in r.items():
                extrema[k] = max(extrema.get(k,0.),x)
        inspect(commands,trajectory)
        if not actual:
            continue
        chosen,generated = gpu(views["issued"]),gpu(views["plan"])
        inspect(chosen,generated)
        previous = gpu(tensors["previous"])[:,0]
        current,goal = z[:,0],z[:,5]
        for j in range(5):
            innovation = model.goal_intent(current,goal,5-j)
            predicted = model.intent_actor.action_mean(current,innovation,
                                                       model.action_encoder(previous[:,None])[:,-1])
            check(torch.equal(predicted,chosen[:,j]),"Actor did not consume corrected prefix")
            current,previous = generated[:,j],chosen[:,j].contiguous()
        prior_commands = model.action_encoder(commands[:,:4])
        for k,t in (("actor",trajectory[:,:4]),("response",z[:,1:5])):
            expected = model.intent_actor.action_mean(t,goal[:,None]-t,prior_commands)
            check(torch.equal(expected,gpu(views[k])),"Wrong actor score")
    return extrema


def fixed_probe(w: int, panel: dict, raw: dict) -> tuple:
    inputs = fit.features(w,"probe",panel,raw)
    labels = prior.target("probe",raw)
    probe = scores.prior.StateProbe.fit(inputs["original"].numpy(),labels)
    return probe,prior.target("evaluation",raw)[:,1:]


def compare_arms(raw: dict) -> dict:
    check(set(raw)==set(map(str,TRAIN)),"Missing independent training weights")
    groups = {k:{v:np.stack([raw[str(w)][k][v] for w in TRAIN]) for v in raw["0"][k]}
              for k in (*run.MATCHED,*scores.NULLS)}
    effects = {k:scores.comparison(groups,"ring",k) for k in groups if k!="ring"}
    for k in ("gru","last"):
        effects["content_"+k] = scores.comparison(groups,k,"plain_"+k)
    terms = {}
    for label in ("mse","residual","paired","actor"):
        def benefit(k):
            return groups[k][label].astype(float)-groups["plain_"+k][label].astype(float)
        d = benefit("ring")-benefit("gru")
        terms[label] = scores.prior.contrast(d[:,:,4] if label!="actor" else d.mean(2))
    return dict(primary_minus=effects,ring_minus_gru_content_change=terms)


def changed(first: dict, second: dict) -> dict:
    check(np.array_equal(first["issued"][:,0],second["issued"][:,0]),"First command changed")
    distance = np.linalg.norm(first["issued"].astype(float)-second["issued"],axis=2)
    return dict(count=(distance>0.).sum(0).tolist(),mean=distance.mean(0).tolist(),
                peak=distance.max(0).tolist())


@torch.no_grad()
def evaluate(verify_only: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    training = run.trained(gpu)
    inventory,raw,plan = run.old.training()
    report = read(run.OUT)
    check(report["design"]==run.design() and report["origins"]==plan["windows"][4480:]
          and len({e for e,t in report["origins"]})==372 and report["gpu"]==gpu and
          set(report["weights"])==set(map(str,TRAIN)),"Changed forecast experiment")
    outcome = dict(source=sha(run.OUT),summary={},checks={},rows={},reference={})
    all_rows = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            tag = str(w)
            panel,entries = inventory["weights"][tag],report["weights"][tag]
            check(set(entries)==set(run.VARIANTS),"Incomplete panel")
            model = fit.checkpoint(w,panel)
            frozen = fit.hashes(model)
            evaluation = fit.features(w,"evaluation",panel,raw)
            support = fit.features(w,"fit",panel,raw)
            check(digest(support["original"].numpy())==training["weights"][tag]["projected"],
                  "Changed support mean")
            mean = support["original"][:,1:].numpy().astype(float).mean(0)
            labels = prior.target("evaluation",raw)
            probe,truth = fixed_probe(w,panel,raw)
            check(np.array_equal(truth,labels[:,1:]),"Probe target mismatch")
            z = evaluation["original"].numpy().astype(float)
            u = evaluation["command"][:,:7].numpy()
            ref = fit.retrieve(train.CACHE/f"{w}-reference.npz",
                               {"coefficients":training["weights"][tag]["coefficients"]})
            movement = checkup.ref.motion(u,ref["coefficients"])
            neighbors,ties = scores.match_commands(u)
            ceiling = scores.content(z[:,1:],z,movement,neighbors)
            meta = dict(closest_ties=ties.sum(0).tolist(),neighbors=digest(neighbors),
                        probe=digest(probe.coefficients),self_retrieval=scores.compact(ceiling),
                        true_probe=scores.compact(probe.error(z[:,1:],truth)))
            if outcome["reference"]:
                check(meta["neighbors"]==outcome["reference"]["0"]["neighbors"],"Unpaired commands")
            outcome["reference"][tag] = meta
            controls = {k:get(w,k,entries) for k in ("ring","frozen")}
            nulls = scores.controls(z,mean,movement,controls["ring"]["roll"],controls["frozen"]["roll"])
            rows = all_rows[tag] = {}
            summary = outcome["summary"][tag] = {}
            logs = outcome["checks"][tag] = {}
            evidence = outcome["rows"][tag] = {}
            for k in (*run.VARIANTS,*nulls):
                if k in nulls:
                    forecast,exposed = nulls[k],None
                else:
                    views = get(w,k,entries)
                    logs[k] = verify(model,training,w,k,evaluation,views,plan["normalization"])
                    forecast,exposed = views["roll"],views if k in run.MATCHED else None
                pred = forecast.astype(float)
                if k not in nulls and k not in run.MATCHED:
                    # Wrong action controls have no observed physical outcomes of their own.
                    summary[k] = dict(unpaired_mse=np.square(pred-z[:,1:]).mean((0,2)).tolist())
                else:
                    values,metrics = scores.panel(z,movement,neighbors,pred,probe,truth,exposed)
                    if exposed is not None:
                        metrics["plan_differences"] = {j:changed(exposed,c) for j,c in controls.items()}
                    rows[k],summary[k] = values,metrics
                    evidence[k] = fit.retain(CACHE/f"{w}-{k}.npz",values,verify_only)
                print("Rebuilt motion forecast",w,k,flush=True)
            check(frozen==fit.hashes(model),"Changed JEPA parameters")
            del model,support
            torch.cuda.empty_cache()
    outcome.update(compare_arms(all_rows))
    check(outcome["source"]==sha(run.OUT) and report["design"]==run.design(),"Changed submissions")
    train.clips.save(OUT,outcome,verify_only)
    print("Verified motion forecasts independently",len(TRAIN),len(run.VARIANTS),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    evaluate(parser.parse_args().verify)
