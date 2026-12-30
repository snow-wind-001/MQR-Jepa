"""Recompute E5 causal plans and legacy action contexts without calling get_action or rollout_one_step."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import mqr_jepa_e5_runtime as e5

if __name__=="__main__":
    gpu = e5.device()
    runtime = e5.start()

from analysis import mqr_jepa_temporal_world as checked
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_e5_study as experiment

replay = checked.replay
ref = replay.ref
control, previous = experiment.control,experiment.previous
sha, clips = e5.sha,experiment.clips

# Each row indexes [previous, u1, u2, u3, u4, u5]. Explicitly preserve the
# published E5 replacement of the most recent context action at every step.
CONTEXT = ((1,), (0,2), (0,1,3), (1,2,4), (2,3,5))


def predict(model, states: list, blocks: list) -> torch.Tensor:
    """One E5 latent step, explicit action gather and temporal window."""
    i = len(states)-1
    check(0<=i<5 and len(blocks)==i+2, "Bad paper history length")
    previous = torch.stack(states[-3:],dim=1)
    command = torch.stack([blocks[j] for j in CONTEXT[i]],dim=1)
    return model.predict(previous,model.action_encoder(command))[:,-1]


@torch.inference_mode()
def forward(model, inputs: dict) -> tuple:
    device = next(model.parameters()).device

    def image(k):
        image_tensor = inputs[k][:,0].to(device)
        cls = model.encoder(image_tensor,interpolate_pos_encoding=True).last_hidden_state[:,0]
        return model.projector(cls)

    states, goal = [image("pixels")], image("goal")
    commands = [inputs["action"][:,0].to(device)]
    for _ in range(5):
        last = model.action_encoder(commands[-1][:,None])[:,-1]
        actor_mean,_ = model.inverse_actor(states[-1],goal,last)
        commands.append(actor_mean)
        states.append(predict(model,states,commands))
    return (torch.stack([states[0],goal,*states[1:]],1).cpu().numpy(),
            torch.stack(commands[1:],1).cpu().numpy())


@torch.enable_grad()
def adjoint(model, z: np.ndarray, u: np.ndarray, goal: np.ndarray, prior: torch.Tensor,
            delta: np.ndarray) -> tuple:
    """Each action is independent. Only the E5 predictor connects different time steps."""
    device = next(model.parameters()).device
    states = [torch.as_tensor(z[:,0].copy(),device=device)]
    actions = torch.as_tensor(u.copy(),device=device).requires_grad_(True)
    blocks = [prior[:,0].to(device)]
    for leaf in actions.unbind(1):
        blocks.append(leaf)
        states.append(predict(model,states,blocks))
    check(np.array_equal(torch.stack(states,1).detach().cpu().numpy(),z), "Prediction trace mismatch")
    e = states[-1]-torch.as_tensor(goal,device=device)
    e = e+torch.as_tensor(delta,device=device,dtype=e.dtype)
    value = .5*(e*e).sum(1)
    gradient, = torch.autograd.grad(value.sum(),actions)
    return gradient.detach().cpu().numpy(),value.detach().cpu().numpy()


def independent(model, pre, images: np.ndarray, targets: np.ndarray, prior: np.ndarray, scale: np.ndarray,
                log: dict, data: dict) -> tuple:
    inputs = replay.reconstruct(pre,images,targets,prior,scale,log["inputs"])
    z,u = forward(model,inputs)
    check(np.array_equal(z,data["seen"]) and np.array_equal(u,data["nominal"])
          and log["calls"]==control.expected(len(prior),5*prior.shape[-1]),
          "Inconsistent E5 action law or budget")
    return replay.trajectory(z,u), z[:,1], inputs["action"]


def audit_cell(model, pre, env, archive, origin: dict, scale: np.ndarray, cache: Path,
               world: dict, left: dict, right: dict) -> dict:
    task,starts = origin["task"],origin["starts"]
    archive = experiment.fork.view(task,archive,starts)
    check(set(left)==set(right)=={"origin",*control.FIRST},"Missing first plan")
    first_log, prefixes = checked.load_group(cache,"origin",left,right,task)
    data = prefixes.pop("live")
    rgb,target = [replay.images(archive,starts,i) for i in (0,25)]
    history = replay.history(archive,starts,scale.shape[1])
    check(digest(history)==origin["trace"]["initial_history_sha256"] and set(prefixes)==set(control.FIRST)
          and first_log["slots"]==list(range(len(starts))),"Changed initial history")
    old,g,h = independent(model,pre,rgb,target,history,scale,first_log,data)
    slope = adjoint(model,*old,g,h,np.zeros_like(g))
    rows,checks = {},{}
    for first,v in prefixes.items():
        if first=="direct":
            check(np.array_equal(old[1],v["actions"]),"Changed Direct first proposal")
            audit = {}
        else:
            check(not v["beta"].any() and np.all(v["factor"]==1.),"Feedback at t0")
            audit = ref.verify_step(v,*old,first,slope)
        log,plans = checked.load_group(cache,first,left,right,task)
        report = replay.physical(env,archive,origin,v,log,plans,scale)
        if first in experiment.live.WORLD:
            experiment.compare(world[first],v,first_log,data,plans,log)
        expected = {m for m,k in control.ARMS.items() if k.first==first}
        check(set(plans)==expected|{"live"}, "Unregistered suffix")
        live = plans["live"]
        if log["slots"]:
            now,goal,prior = independent(model,pre,live["rgb"],live["target"],live["history"],scale,log,live)
            for m in sorted(expected):
                rule,values = control.ARMS[m],plans[m]
                if rule.second=="direct":
                    check(np.array_equal(now[1],values["actions"]),"Altered Direct suffix")
                    continue
                delta = replay.coefficients(old,now,goal,log["slots"],first,rule.feedback,values)
                derivative = adjoint(model,*now,goal,prior,delta)
                report[m] = ref.verify_step(values,*now,rule.second,derivative)
        checks[first] = dict(prefix=audit,replan=report)
        rows.update({m:plans[m] for m in expected})
    return dict(starts=starts,summary=replay.summarize(task,rows,control.ARMS),checks=checks)


def validate(args, rt, uuid: str) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    cv2.setNumThreads(1)
    folder,cache,config = experiment.specification(args)
    task = args.task
    check(task in config["tasks"],"Undeclared audit")
    proof = checked.sources(folder,task,args.selection)
    pre = rt.utils.get_img_preprocessor("pixels","pixels",224)
    cells = {}
    with h5py.File(e5.HOME/"datasets"/(TASKS[task]+".h5"),"r",swmr=True) as archive, \
            experiment.prior.simulator(task) as env:
        for w in config["weights"]:
            with experiment.frozen(rt,task,w) as model:
                for d in config["draws"]:
                    key = experiment.kernel.name(task,w,d)
                    origin,scale = experiment.source(config,task,w,d,archive,bool(args.pilot))
                    a,b = [experiment.record(folder,args,"world",j,key) for j in (1,2)]
                    for item in (a,b):
                        experiment.paired(item["rows"],origin)
                    for m in experiment.live.WORLD:
                        check(experiment.kernel.matched(a["rows"][m],b["rows"][m])==b["match"][m],
                              "World rematch failed")
                    x,y = [experiment.record(folder,args,"branch",j,key)["stages"] for j in (1,2)]
                    cells[key] = audit_cell(model,pre,env,archive,origin,scale,cache/key,a["rows"],x,y)
                    print("Rebuilt E5",key,flush=True)
            del model
            torch.cuda.empty_cache()
    check(checked.sources(folder,task,args.selection)==proof and config==experiment.specification(args)[2],
          "Changed E5 submissions")
    if not args.pilot:
        path = folder/f"audit-{task}.json"
        clips.save(path,dict(selection=args.selection,sources=proof,cells=cells,gpu=uuid),args.verify)
        if args.verify:
            clips.save(path.with_suffix(".verified.json"),dict(record=sha(path)),False)
    print("Verified E5 task",task,len(cells),len(control.ARMS),flush=True)


def aggregate(args) -> None:
    check(not args.pilot,"Pilot totals are not reported")
    folder,_,config = experiment.specification(args)
    cells,sources = {},{}
    for task in config["tasks"]:
        path = folder/f"audit-{task}.json"
        entry = read(path)
        check(read(path.with_suffix(".verified.json"))==dict(record=sha(path))
              and entry["selection"]==args.selection and entry["sources"]==checked.sources(folder,task,args.selection),
              "Unverified E5 task")
        sources[task] = sha(path)
        cells.update(entry["cells"])
    result = checked.stats.table(cells,config["tasks"],config["weights"],config["draws"],list(control.ARMS))
    path = folder/"outcomes.json"
    clips.save(path,dict(inputs=sources,selection=args.selection,**result),args.verify)
    if args.verify:
        clips.save(path.with_suffix(".verified.json"),dict(record=sha(path)),False)
    print("Verified E5 aggregate",args.backend,len(cells),len(control.ARMS),flush=True)


if __name__=="__main__":
    args = previous.options(analysis=True)
    if args.task=="all":
        aggregate(args)
    else:
        validate(args,runtime,gpu)
