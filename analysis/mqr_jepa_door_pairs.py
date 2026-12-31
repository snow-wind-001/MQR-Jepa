"""Audit a paired, order-dependent TwoRoom decision with actual five-step probes."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_erasure_data as check_camera
from analysis import mqr_jepa_erasure_forecast as audit
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import signed,sha
from experiments import mqr_jepa_door_pairs as task

fit,data=task.fit,task.data


def verify_pairs(row: task.Scenario) -> None:
    a,b=row.motors
    check(a.shape==b.shape==(55,2) and np.array_equal(a[:5],b[:5]) and np.array_equal(a[-20:],b[-20:])
          and not np.array_equal(a,b) and Counter(map(tuple,a))==Counter(map(tuple,b))
          and np.array_equal(a.astype(float).sum(0),b.astype(float).sum(0)),"Different prefix statistics")
    check(row.probes.shape==(2,5,2) and np.all(row.probes[0,:,0]==-1.) and
          np.all(row.probes[1,:,0]==1.) and np.array_equal(row.probes[0,:,1],row.probes[1,:,1]),
          "Changed motor options")


def execute(env, cases: list, logs: list) -> tuple:
    """Bind each prefix to its actual outcomes without using those outcomes for inference."""
    images={k:[] for k in ("before","anchor","goal","current","choices","actions")}
    hit,states=[],[]
    blank=None
    for i,(spec,log) in enumerate(zip(cases,logs,strict=True)):
        verify_pairs(spec)
        pos=[]
        for j,u in enumerate(spec.motors):
            env.reset(seed=11+2*i+j)
            env._set_goal_state(spec.goal.copy())
            env._set_state(spec.start.copy())
            start=env.render().copy()
            refs=[digest(start)]
            for t,action in enumerate(u,1):
                _,_,success,timeout,_=env.step(action.copy())
                check(not success and not timeout,"History cannot be credited as evaluation success")
                if t==5:
                    anchor=env.render().copy()
                    refs.append(digest(anchor))
                elif t%5==0:
                    blank=check_camera.hidden_image(env)
                    refs.append(digest(blank))
            check(log["images"]==refs and len(refs)==12 and refs[0]!=refs[1], "Different hidden video")
            position=env.agent_position.numpy().copy()
            pos.append(position)
            states.append(position)
            images["before"].append(start)
            images["anchor"].append(anchor)
            images["actions"].append(u)
            images["choices"].append(spec.probes)
            images["current"].append(env.render().copy())
            env._set_state(spec.goal.copy())
            images["goal"].append(env.render().copy())
            success=[]
            for probe in spec.probes:
                env._set_state(position.copy())
                reached=0
                for k,a in enumerate(probe,1):
                    _,_,ok,timeout,_=env.step(a.copy())
                    check(not timeout,"Budget truncated")
                    if ok:
                        reached=k
                        break
                success.append(reached)
            hit.append(success)
        check(digest(np.asarray(pos))==log["positions"] and abs(pos[1][0]-pos[0][0])>70.,
              "Unverified separation")
    outcome=np.asarray(hit).reshape(len(cases),2,2)
    check(np.isin(outcome,[0,5]).all() and (outcome.sum(1)==5).all() and (outcome.sum(2)==5).all(),
          "Ambiguous order probe")
    return ({**{k:np.stack(x) for k,x in images.items()},"empty":blank},
            outcome.reshape(-1,2)>0, np.asarray(states))


def manual_costs(model,x: torch.Tensor,goal: torch.Tensor,u: torch.Tensor) -> torch.Tensor:
    """Use LeWM's one-step predictor directly, outside the cost and rollout APIs."""
    n=len(x)
    obs=x.repeat_interleave(2,0).unsqueeze(1)
    commands=u.reshape(2*n,1,10)
    pred=model.predict(obs,model.action_encoder(commands))[:,0].view(n,2,192)
    return ((pred-goal[:,None]).square()).sum(-1)


def evaluate(x: np.ndarray, costs: np.ndarray, truth: np.ndarray, hit: np.ndarray) -> dict:
    """Do not break a state tie using the pair index. The control tie rule always picks left."""
    check(x.shape==truth.shape and len(x)%2==0 and costs.shape==hit.shape==(len(x),2)
          and np.isfinite(x).all() and np.isfinite(costs).all(),"Invalid diagnostic result")
    choice=costs.argmin(1)
    success=hit[np.arange(len(x)),choice].reshape(-1,2)
    error=np.square(x.astype(float)-truth).mean(1)
    other=np.square(x.astype(float)-truth[np.arange(len(truth))^1]).mean(1)
    match=(error<other)+.5*(error==other)
    pairs=choice.reshape(-1,2)
    return dict(n=len(x),success=int(success.sum()),both=int(success.all(1).sum()),
                neither=int((~success.any(1)).sum()),different=int((pairs[:,0]!=pairs[:,1]).sum()),
                ties=int((costs[:,0]==costs[:,1]).sum()),decision=choice.tolist(),
                mse=float(error.mean()),identify=float(match.mean()),
                gap=float(np.abs(costs[:,0]-costs[:,1]).mean()))


@torch.inference_mode()
def main() -> None:
    args=task.options()
    gpu=data.setup()
    trial=int(bool(args.pilot))
    folder,cache=task.paths(args.pilot)
    cases=task.scenarios(2 if trial else 64)
    cfg=task.design(gpu,args.pilot,cases)
    record=signed(folder/"submitted.json")
    check(cfg==read(folder/"design.json") and record["design"]==sha(folder/"design.json"),
          "Altered door specification")
    with data.room.native.simulator("tworoom") as env:
        obs,hit,positions=execute(env,cases,record["frames"])
    check(record["raw"]=={k:digest(x) for k,x in obs.items()},"Different physical history")
    src,a=fit.source("pilot",gpu)
    empty=torch.from_numpy(a["hidden"]).to("cuda:0")
    units=np.asarray(src["scale"])
    scores={}
    for s in cfg["models"]:
        models=task.er.observers(int(s),trial,empty.new_tensor(units),empty)
        codes={}
        for k in ("before","anchor","current","goal"):
            codes[k]=np.concatenate([check_camera.independent(models.frozen,obs[k][i:i+128])
                                     for i in range(0,len(hit),128)])
        truth=codes.pop("current")
        view=task.camera_view(codes,obs["actions"],obs["choices"],units,empty)
        check(np.array_equal(view.prefix.blocks.cpu().numpy().reshape(len(hit),55,2),
                             task.standardized(obs["actions"],units)),"Altered action history")
        saved=fit.archive.retrieve(cache/(s+".npz"),record["arrays"][s])
        scores[s]={}
        gain=task.infer.calibrate(models.chart,view.prefix,models.stats).gain
        for k in task.SENSORS:
            x=(torch.from_numpy(truth).to(empty.device) if k=="clean" else
               audit.manual(models,view.prefix,k,gain))
            check(np.array_equal(x.cpu().numpy(),saved[k]),"Different paired belief "+k)
            for own in ([False,True] if k.startswith("window_") else [False]):
                model=models.window if own else models.frozen
                c=manual_costs(model,x,view.goal,view.candidates).cpu().numpy()
                key=k+("_own" if own else "")
                check(np.array_equal(c,saved[k+("_own" if own else "_cost")]),"Different costs "+key)
                scores[s][key]=evaluate(saved[k],c,truth,hit)
        q=scores[s]["sum"]
        check(q["success"]==len(cases) and q["both"]==q["different"]==0
              and q["identify"]==.5,"Invariant baseline exceeded its exact ceiling")
        del models
    fit.seal(folder/"audit.json",dict(submission=sha(folder/"submitted.json"),
             probe_success=hit.tolist(),positions=positions.tolist(),scores=scores),args.verify)
    print("Verified paired door decisions",len(cases),len(scores),flush=True)


if __name__=="__main__":
    main()
