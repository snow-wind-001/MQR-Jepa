"""Match the graph replay planner to the upstream CEMSolver, bit for bit."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha,signed
from experiments import mqr_jepa_erasure_forecast as er
from mqr.jepa import erasure_memory as mem
from mqr.jepa import lewm_cem as plan


def libs() -> dict:
    names = ("stable_worldmodel.wm.lewm.lewm","stable_worldmodel.wm.lewm.module",
             "stable_worldmodel.solver.utils","stable_worldmodel.solver.cem")
    return {name:sha(Path(import_module(name).__file__)) for name in names}


def official(model, z: torch.Tensor, goal: torch.Tensor, seed: int) -> plan.Plan:
    from gymnasium.spaces import Box
    from stable_worldmodel.solver.cem import CEMSolver
    solver = CEMSolver(model=model, batch_size=1, num_samples=300, var_scale=1., n_steps=30,
                       topk=30,device="cuda:0",seed=seed)
    solver.configure(action_space=Box(-1.,1.,shape=(1,2),dtype=np.float32),n_envs=1,
                     config=SimpleNamespace(horizon=5,action_block=5))
    original = {"emb":z[None,None],"goal_emb":goal[None,None],
                "pixels":z.new_zeros((1,1,1)),"goal":z.new_zeros((1,1,1))}
    res = solver.solve(original)
    check(torch.equal(res["actions"],res["mean"][-1]), "Not the mean action")
    return plan.Plan(res["actions"][0],res["var"][-1][0],torch.tensor(res["costs"][0]))


def compare(planner: plan.Planner, z: torch.Tensor, goal: torch.Tensor, seed: int) -> dict:
    original = official(planner.model,z,goal,seed)
    torch.cuda.synchronize()
    started = perf_counter()
    actual = planner.solve(z,goal,seed)
    arrays = [r.cpu() for r in actual]
    elapsed = perf_counter()-started
    print("Seconds per graph solve",round(elapsed,4),flush=True)
    for x,y in zip(original,arrays,strict=True):
        check(torch.isfinite(y).all() and torch.equal(x,y),
              "Different CEM output "+str(float((x-y).abs().max())))
    return {k:digest(x.numpy()) for k,x in zip(actual._fields,arrays,strict=True)}


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial",type=int,required=True)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    check(args.trial>=1,"Positive trial required")
    gpu = er.data.setup()
    folder = er.data.CACHE/f"planner{args.trial}"
    demo = er.folders(1)[0]
    audit = signed(demo/"audit.json")
    check(audit["submission"]==sha(demo/"submitted.json") and
          signed(demo/"submitted.json")["design"]==sha(demo/"design.json") and
          er.manifest(1,gpu)==read(demo/"design.json"), "Wiring observers have changed")
    files = [Path(__file__),ROOT/"analysis/mqr_jepa_lewm_cem_protocol.md",ROOT/"mqr/jepa/lewm_cem.py",
             ROOT/"test_mqr_jepa_lewm_cem.py"]
    design = dict(gpu=gpu, releases=libs(), inputs=sha(demo/"audit.json"),trial=args.trial,
                  src={str(path.relative_to(ROOT)):sha(path) for path in files})
    er.fit.seal(folder/"design.json",design,False)
    spec,a = er.fit.source("pilot",gpu)
    z,u,empty,stats = er.inputs(a,spec)
    sensors = er.observers(0,1,stats,empty)
    planner = plan.Planner(sensors.frozen)
    items = {}
    for j,span in enumerate((2,6,10)):
        view = mem.planner_view(z,u,empty,span)
        visible = mem.planner_view(z,u,empty,span,visible=True)
        y = z.clone()
        y[:,55-(span-1)*5:80] = -42.
        m = u.clone()
        m[:,55:]=torch.nan
        changed = mem.planner_view(y,m,empty,span)
        for i,name in enumerate(("visible","blank","frozen_roll","ring")):
            row = j*4+i
            seed = 755240 + row
            obs = (visible.past.images[:,-1] if name=="visible" else sensors(name,view.past))
            key = f"{name}-{span}"
            items[key] = compare(planner,obs[row],view.goal[row],seed)
            if name!="visible":
                repeat = planner.solve(sensors(name,changed.past)[row],changed.goal[row],seed)
                check(items[key]=={k:digest(x.cpu().numpy()) for k,x in repeat._asdict().items()},
                      "Counterfactual leakage or planner contamination")
    check(libs()==design["releases"],"Changed solver source")
    er.fit.seal(folder/"audit.json",dict(design=sha(folder/"design.json"),items=items),args.verify)
    print("Audited LeWM solver",len(items),flush=True)


if __name__=="__main__":
    main()
