"""A controlled diagnostic of order information at an actual TwoRoom doorway."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import signed,sha
from experiments import mqr_jepa_erasure_forecast as er
from mqr.jepa import erasure_inference as infer
from mqr.jepa.erasure_memory import Prefix

data,fit = er.data,er.fit
OUT,CACHE = data.OUT/"door",data.CACHE/"door"
SEED = 291851
SENSORS = tuple(k for k in infer.NAMES if k!="mismatch") + ("clean",)


class Scenario(NamedTuple):
    start: np.ndarray
    goal: np.ndarray
    motors: np.ndarray
    probes: np.ndarray


class Blind(NamedTuple):
    prefix: Prefix
    goal: torch.Tensor
    candidates: torch.Tensor


def options() -> argparse.Namespace:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=int,default=0)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    check(args.pilot>=0,"Bad trial")
    return args


def paths(pilot: int) -> tuple[Path,Path]:
    if pilot:
        root=CACHE/f"pilot{pilot}"
        return root,root/"arrays"
    return OUT,CACHE


def scenarios(size: int) -> list[Scenario]:
    """Each pair shares all frames and an action multiset. Pair order is randomized."""
    check(1<=size<=64,"One to 64 originals with horizontal reflections")
    rng=np.random.default_rng(SEED)
    cases=[]
    probes = np.repeat(np.array([[[-1.,.6]],[[1.,.6]]],np.float32),5,axis=1)
    for _ in range(size):
        dx,dy=rng.uniform(-1.,1.,2)
        u=np.array([rng.uniform(.16,.24),-rng.uniform(.16,.24)])
        drift, height=rng.uniform(.995,1.,2)
        mag=rng.uniform(.04,.12)
        anchor=np.array([74.5+dx,99.+dy])
        target=np.array([137.+rng.uniform(-.25,.25),69.+dy])
        motions=[np.tile([0.,-height],(10,1)),np.tile([drift,0.],(20,1))]
        history=np.tile(u,(5,1))
        tail=np.tile([[0.,mag],[0.,-mag]],(10,1))
        for mirror in (False,True):
            start=(anchor-u*25.).copy()
            goal=target.copy()
            path=np.stack([np.vstack([history,motions[k],motions[1-k],tail])
                           for k in rng.permutation(2)])
            if mirror:
                start[0]=224.-start[0]
                goal[0]=224.-goal[0]
                path[:,:,0]*=-1.
            cases.append(Scenario(start.astype(np.float32),goal.astype(np.float32),
                                  path.astype(np.float32),probes.copy()))
    return cases


def simulate(env, cases: list[Scenario]) -> tuple:
    """The native replay side has access to positions. It exports only camera observations."""
    before,second,current,goal,actions,choices=[],[],[],[],[],[]
    log=[]
    raw_blank=None
    for j,c in enumerate(cases):
        frame=[]
        positions=[]
        for side,u in enumerate(c.motors):
            env.reset(seed=11+2*j+side)
            env._set_state(c.start.copy())
            env._set_goal_state(c.goal.copy())
            seen=[env.render().copy()]
            for k,a in enumerate(u,1):
                _,_,hit,truncated,_=env.step(a.copy())
                check(not hit and not truncated,"Premature hit before decision")
                if k%5==0:
                    seen.append(env.render().copy() if k==5 else data.erased(env))
            if raw_blank is None:
                raw_blank=seen[-1]
            check(len(seen)==12 and not np.array_equal(seen[0],seen[1]) and
                  all(np.array_equal(x,raw_blank) for x in seen[2:]), "Inconsistent erasure")
            frame.append([digest(x) for x in seen])
            before.append(seen[0])
            second.append(seen[1])
            current.append(env.render().copy())
            positions.append(env.agent_position.numpy().copy())
            env._set_state(c.goal.copy())
            goal.append(env.render().copy())
            actions.append(u)
            choices.append(c.probes)
        check(frame[0]==frame[1] and not np.array_equal(current[-2],current[-1])
              and np.array_equal(goal[-2],goal[-1]), "A paired visible trajectory changed")
        log.append(dict(images=frame[0],positions=digest(np.array(positions))))
    return dict(before=np.stack(before),anchor=np.stack(second),current=np.stack(current),
                goal=np.stack(goal),actions=np.stack(actions),choices=np.stack(choices),empty=raw_blank),log


def images(model, a: np.ndarray) -> np.ndarray:
    return np.concatenate([data.encode(model,a[i:i+128]) for i in range(0,len(a),128)])


def standardized(x: np.ndarray, units: np.ndarray) -> np.ndarray:
    u=x.copy()
    u-=units[0]
    u/=units[1]
    return u


def camera_view(codes: dict, controls: np.ndarray, choices: np.ndarray, stats: np.ndarray,
                empty: torch.Tensor) -> Blind:
    n=len(controls)
    check(set(codes)=={"before","anchor","goal"} and controls.shape==(n,55,2)
          and choices.shape==(n,2,5,2),"Only camera anchors, goals, and actions allowed")
    initial=torch.from_numpy(np.stack([codes["before"],codes["anchor"]],1)).to(empty.device)
    commands=torch.from_numpy(standardized(controls,stats)).to(empty.device).view(n,11,5,2)
    action=torch.from_numpy(standardized(choices,stats)).to(empty.device).view(n,2,1,10)
    return Blind(Prefix(torch.cat((initial,empty.expand(n,10,192)),1),commands),
                 torch.from_numpy(codes["goal"]).to(empty.device),action)


def costs(model, x: torch.Tensor, g: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """One five-action block, no CEM, under identical LeWM cost and candidate order."""
    n=len(x)
    dummy=g.new_zeros((n,2,1,1))
    info=dict(pixels=dummy,goal=dummy,emb=x[:,None,None].expand(-1,2,1,-1),goal_emb=g[:,None,None])
    return model.get_cost(info,a)


def submit(models: infer.Observers, view: Blind) -> dict:
    """Evaluate all deployable rules before the clean-camera diagnostic is supplied."""
    record={}
    for name in SENSORS:
        if name=="clean":
            continue
        x=models(name,view.prefix)
        record[name]=x.cpu().numpy()
        record[name+"_cost"]=costs(models.frozen,x,view.goal,view.candidates).cpu().numpy()
        if name.startswith("window_"):
            record[name+"_own"]=costs(models.window,x,view.goal,view.candidates).cpu().numpy()
    return record


def design(gpu: str, pilot: int, cases: list) -> dict:
    trial=int(bool(pilot))
    plan=er.manifest(trial,gpu)
    paths_=[Path(__file__),ROOT/"analysis/mqr_jepa_door_pairs.py",
            ROOT/"analysis/mqr_jepa_door_pairs_protocol.md",ROOT/"test_mqr_jepa_door_pairs.py"]
    return dict(pilot=pilot,models=plan["models"],source=plan["sources"],gpu=gpu,
                cases=[[digest(v) for v in row] for row in cases], seed=SEED, names=list(SENSORS),
                code={str(f.relative_to(ROOT)):sha(f) for f in paths_})


@torch.inference_mode()
def main() -> None:
    args=options()
    gpu=data.setup()
    trial=int(bool(args.pilot))
    folder,cache=paths(args.pilot)
    cases=scenarios(2 if trial else 64)
    cfg=design(gpu,args.pilot,cases)
    fit.seal(folder/"design.json",cfg,False)
    with data.room.native.simulator("tworoom") as env:
        obs,logs=simulate(env,cases)
    src,bank=fit.source("pilot",gpu)
    empty=torch.from_numpy(bank["hidden"]).to("cuda:0")
    units=np.array(src["scale"])
    refs={}
    for seed in cfg["models"]:
        models=er.observers(int(seed),trial,empty.new_tensor(units),empty)
        check(np.array_equal(data.encode(models.frozen,obs["empty"][None]),bank["hidden"]),
              "New blank code")
        anchors={k:images(models.frozen,obs[k]) for k in ("before","anchor","goal")}
        view=camera_view(anchors,obs["actions"],obs["choices"],units,empty)
        item=submit(models,view)
        check(np.array_equal(item["sum"][::2],item["sum"][1::2]), "Order leaked through sum")
        x=images(models.frozen,obs["current"])
        item["clean"]=x
        item["clean_cost"]=costs(models.frozen,torch.from_numpy(x).to(empty.device),
                                 view.goal,view.candidates).cpu().numpy()
        check(all(np.isfinite(v).all() for v in item.values()),"Invalid estimate")
        refs[seed]=fit.archive.retain(cache/(seed+".npz"),item,args.verify)
        del models
    check(cfg==design(gpu,args.pilot,cases),"Changed door protocol")
    fit.seal(folder/"submitted.json",dict(design=sha(folder/"design.json"),
             frames=logs,arrays=refs,raw={k:digest(v) for k,v in obs.items()}),args.verify)
    print("Submitted door choices",len(cases),len(refs),flush=True)


if __name__=="__main__":
    main()
