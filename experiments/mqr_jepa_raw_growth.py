"""Run the existing online orthogonal bank with unmodified E1 observations, in chronological batches."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_frame_controller as replay
from analysis import mqr_jepa_raw_feedback as camera
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from mqr.jepa import frame_controller as live

trial, run, sha = replay.trial, replay.run, replay.sha
sim, fit, modes = trial.sim, run.fit, trial.memory.KINDS


def roots(args) -> tuple[Path, Path]:
    if args.pilot:
        root = run.src.CACHE/f"raw_growth{args.pilot}"/args.task
        return root, root/"cache"
    root, cache = camera.native.roots(args)
    return root/"growth", cache/"growth"


def parents(args) -> tuple:
    prior = camera.trial.options(args)
    local, _, selected = replay.audit.binding(prior)
    original = camera.trial.options(args)
    if original.pilot:
        original.pilot = 2
    raw, cache, _, trajectories, receipt, sign = camera.choices(original)
    for path in (local/"audit.json", raw/"outcomes.json"):
        check(path.is_file() and (args.pilot or read(path.with_suffix(".verified.json")) ==
              dict(record=sha(path))), "Unverified reference")
    check(read(local/"audit.json")["submitted"] == sha(local/"submitted.json")
          and selected["design"] == sha(local/"design.json")
          and read(raw/"outcomes.json")["raw"] == sign, "Unbound online or raw control")
    return local, raw, cache, trajectories, receipt, sign


def design(args, gpu: str) -> dict:
    local, raw, _, _, _, sign = parents(args)
    files = (Path(__file__), Path(live.__file__), Path(trial.__file__), Path(camera.__file__),
             Path(replay.__file__), Path(replay.audit.__file__), Path(camera.physical.__file__),
             ROOT/"analysis/mqr_jepa_raw_growth.py", ROOT/"analysis/mqr_jepa_raw_growth_protocol.md",
             ROOT/"test_mqr_jepa_raw_growth.py")
    return dict(task=args.task, pilot=args.pilot, gpu=gpu, modes=list(modes),
                code={str(p.relative_to(ROOT)):sha(p) for p in files},
                raw=sha(raw/"outcomes.json"), local=sha(local/"audit.json"), physical=sign,
                source=sha(local/"design.json"), raw_inputs=sha(raw/"design.json"))


def nominal(arrays: dict, rows: np.ndarray, history: np.ndarray, first: bool) -> live.DirectPlan:
    """Copy only Direct's plan. Do not pass the backing storage of any unused trial to the policy."""
    target = "goal" if first else "target"
    def take(k: str) -> np.ndarray:
        return (arrays[k][rows] if first and k in ("start",target) else arrays[k][rows,0]).copy()
    return live.DirectPlan(take("start"), take(target), take("paths"), take("requests"), history.copy())


def feedback(truth: dict, slots: np.ndarray, decision: live.Decision) -> tuple[np.ndarray,int]:
    """Only the environment-side harness sees the whole menu, after commitment."""
    steps = truth["stop"]
    check(steps.ndim == 2 and steps.shape[1] == 5 and np.array_equal(
          np.flatnonzero(steps[:,0] > 25),slots) and np.all((steps>25)==(steps[:,:1]>25)),
          "Revived or missing raw slot")
    action = run.array(decision.plans.action)
    check(action.shape==slots.shape and action.dtype==np.int64
          and np.all((action>=0)&(action<5)), "Bad selection")
    ix = slots, action
    hits = truth["success"][ix].copy()
    check(hits.dtype == bool and np.all(hits | (steps[ix] == 50)), "Premature stop")
    count = replay.check_requests(decision.commands,truth["sent"][ix],steps[ix]-25)
    return hits, count


def single(models: list, first: live.DirectPlan, second: live.DirectPlan | None, slots: np.ndarray,
           scale: np.ndarray) -> torch.Tensor:
    """One-episode and current-batch shadow controls, without cross-episode learning."""
    if not len(slots):
        return torch.empty(3,0,5,dtype=torch.double)
    support = first.features(scale,first.blocks[:,None]).base[slots]
    query = second.features(scale,live.alternatives(second.blocks))
    evidence = run.net.evidence(run.cpu(first.path[slots,-1]),run.cpu(second.start),
                                run.cpu(second.goal),run.cpu(second.path))
    return torch.stack([m(query,run.net.Support(support,evidence)).probability for m in models])


@torch.no_grad()
def advance(controllers: dict, models: list, data, prefix: tuple, suffix: tuple,
            key: str, folder: Path, verify: bool, fallback: bool) -> dict:
    old = run.src.load(data.inputs,key,data.first["batches"][key])
    first = nominal(old,np.arange(len(old["history"])),old["history"],True)
    issued, records, late = {},{},{}
    for name, controller in controllers.items():
        prior = controller.state_dict()
        pack = issued[name] = controller.issue(controller.batch,first)
        check(digest(pack.commands)==digest(old["commands"][:,0]), "Modified nominal prefix")
        forecast = pack.prediction
        out = dict(support=run.array(forecast.support), estimate=run.array(forecast.innovation))
        records[name] = dict(rule=prior["rule"], state=replay.signatures(prior), bytes=forecast.nbytes,
                             first=fit.retain(folder/key/(name+"-first.npz"),out,verify))
    path, receipt = prefix
    seen = run.plan.get(path/(key+".npz"),receipt["batches"][key]["arrays"],("success","stop","sent"))
    slots = replay.eligible(seen["success"][:,0],seen["stop"][:,0])
    first_count = replay.check_requests(issued["grow"].commands,seen["sent"][:,0],seen["stop"][:,0])
    submitted = data.last["batches"][key]
    check(submitted["logs"][0]["slots"]==slots.tolist(), "Wrong raw-camera support")
    second = None
    if len(slots):
        current = run.plan.get(data.proposals/(key+".npz"),submitted["arrays"],
                               ("start","target","paths","requests"))
        second = nominal(current,slots,seen["sent"][slots,0,-5:],False)
    for name, controller in controllers.items():
        answer = late[name] = controller.replan(controller.batch,slots,second,receipt=issued[name].receipt)
        plans = answer.plans
        out = {k:run.array(v) for k,v in plans._asdict().items()}
        if name == "grow":
            prior = single(models,first,second,slots,np.asarray(data.cfg["scale"]))
            out.update(trial.masked(prior.to(plans.action.device),plans,controller.capacity[0],fallback))
            out.update(single=run.array(trial.decision(prior,fallback)),prior=run.array(prior))
        records[name].update(second=fit.retain(folder/key/(name+"-second.npz"),out,verify),
                             first_count=first_count,command=digest(answer.commands),
                             pending_bytes=controller.storage["pending"]-slots.nbytes-192*8*len(slots))
    path, receipt = suffix
    truth = run.plan.get(path/(key+".npz"),receipt["batches"][key]["arrays"],("success","stop","sent"))
    for name, controller in controllers.items():
        y, steps = feedback(truth,slots,late[name])
        event = controller.feedback(controller.batch,slots,y,receipt=late[name].receipt)
        records[name].update(label=digest(y), event=event, issued=steps,
                             next=replay.signatures(controller.state_dict()))
    return records


def submit(args) -> None:
    gpu = fit.bind()
    folder, cache = roots(args)
    config = design(args,gpu)
    sim.save(folder/"design.json",config,args.verify)
    _, _, _, raw, receipt, _ = parents(args)
    opts = camera.trial.options(args)
    _, trained, report, _, data = trial.parents(opts)
    _, _, _, _, native, early = run.plan.context(opts)
    scale = np.asarray(data.cfg["scale"])
    actors = trial.actors(report,trained,scale.shape[1])
    logs = {}
    for weight in TRAIN:
        keys = trial.paths(data,args.pilot,weight)
        if not keys:
            continue
        group = logs[str(weight)] = {}
        identity = f"{config['raw_inputs']}/{weight}/original"
        controllers = {k:live.FrameController(actors,scale,identity,mode=k,fallback=report["fallback"])
                       for k in modes}
        for key in keys:
            group[key] = advance(controllers,actors,data,(native,early),(raw,receipt),key,cache,
                                 args.verify,report["fallback"])
            print("Submitted raw online queues",args.task,weight,key,flush=True)
    check(design(args,gpu)==config and sum(map(len,logs.values()))==(1 if args.pilot else 48),
          "Missing observation or changed inputs")
    sim.write(folder/"submitted.json",dict(design=sha(folder/"design.json"),logs=logs),args.verify)
    print("Verified raw growth submissions",args.task,flush=True)


if __name__ == "__main__":
    submit(run.direction.options(__doc__))
