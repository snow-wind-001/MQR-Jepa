"""Run episode-local inverse control through the released INTACT PushT evaluator."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import EVAL, TRAIN, check, check_cell, digest, executed, read, source_facts
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_reset as reset
from experiments import mqr_jepa_local_sources as sources
from mqr.jepa import intact_ring, local_live as live
from mqr.jepa.intact_ring import RingConfig
from mqr.jepa.signed_live import encode_tail, physical_commands

HOME = e1.DEFAULT_HOME
PROTOCOL = ROOT/"analysis/mqr_jepa_local_live_protocol.md"
COMMON = ("direct","identity")
ARMS = (*COMMON,*live.CONTROLS)
GROUPS = ("pilot","published","episode")


def versions() -> dict:
    files = [PROTOCOL,Path(__file__),Path(sources.__file__),sources.PROTOCOL,Path(sources.old.__file__),
             ROOT/"test_mqr_jepa_local_live.py"]
    files += [ROOT/f"mqr/jepa/{m}.py" for m in ("local_live","local_response","local_inverse","temporal_planes",
              "signed_live","signed_control","arrival_memory","signed_motion")]
    files += [ROOT/f"analysis/mqr_jepa_{m}.py" for m in ("local_live","local_response","local_inverse",
              "temporal_planes","signed_live","intact_guarded","arrival_live","visual_failures","published_pairing")]
    files += [ROOT/f"experiments/mqr_jepa_{m}.py" for m in ("pusht_latents","signed_live","pusht_arrivals")]
    return {str(p.resolve().relative_to(ROOT)):e1.sha256_file(p) for p in files}


def directory(group: str, pilot: Path | None) -> Path:
    if group=="pilot":
        check(pilot is not None and HOME/"cache" in pilot.resolve().parents, "Separate pilot directory required")
        return pilot.resolve()
    check(group in GROUPS and pilot is None,"Unknown group")
    return sources.old.DEV/f"pusht-local-{group}"


def setup(group: str) -> tuple[dict,dict]:
    check(group in GROUPS,"Unknown group")
    n,weights = (12,(3072,)) if group=="pilot" else (100,TRAIN)
    split = "official" if group=="published" else "dev"
    assignment = None
    if group=="episode":
        paths,assignment,facts = sources.prepare()
        draws = sources.GROUPS[group]
        manifests = {d:paths[d] for d in draws}
    else:
        draws = EVAL if group=="published" else (32171,)
        manifests = {d:None if split=="official" else HOME/"cache/dev-v2-pusht-400.json" for d in draws}
        facts = {str(k):v for k,v in source_facts(HOME,"pusht",split,n,list(draws)).items()}
    origins = [e for v in facts.values() for e,t in v["starts"]]
    check(len(origins)==n*len(draws) and (group!="episode" or len(set(origins))==1200),"Wrong allocation")
    design = dict(group=group,split=split,task="pusht",arms=list(ARMS),weights=list(weights),draws=list(draws),
                  n=n,primary="local_adaptive",mechanism="local_action_two",inputs=facts,
                  configs={k:asdict(v) for k,v in live.CONTROLS.items()},origins=len(set(origins)),
                  assignment=assignment,parent=panel.sources(),code=versions(),runtime=panel.environment())
    return design,manifests


def filename(d: dict, w: int, draw: int, mode: str) -> str:
    return f"{d['split']}-pusht-s{w}-e{draw}-{mode}.json"


def wrap_history(instrument):
    """Observe only existing solves, with one private first-plan record per rollout."""
    def history(upstream,config: live.Policy,trace):
        base = instrument(upstream,RingConfig("identity"),trace)

        class EpisodeController(base):
            def __init__(self, policy, initial_history):
                super().__init__(policy,initial_history)
                model = policy.solver.model
                get_action = model.get_action
                scaler = policy.process["action"].scaler
                stats = np.stack((scaler.mean_,scaler.scale_))
                trace["primitive_mean_scale"] = stats.tolist()
                scale = float(np.sqrt(np.square(stats[1]).mean()))
                memory = None

                @torch.inference_mode()
                def step(*args,**kwargs):
                    nonlocal memory
                    nominal = get_action(*args,**kwargs)
                    frames, = trace.pop("_latents")
                    log = model.ring_log[-1]
                    slots = log["slots"]
                    log.update(nominal_sha256=e1.array_digest(nominal),parameter_updates=0,
                               visual_sha256=e1.array_digest(torch.stack(frames,1)))
                    raw = nominal.cpu().numpy()
                    physical = torch.as_tensor(physical_commands(raw,stats),device=nominal.device)
                    path = live.Solve(frames[0],torch.stack(frames[2:],1),physical)
                    begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    begin.record()
                    if len(model.ring_log)==1:
                        check(self.t==0 and slots==list(range(len(raw))),"First solve out of order")
                        memory = live.remember(path,config,scale)
                        end.record()
                        end.synchronize()
                        log.update(extra_bytes=memory.nbytes if memory is not None else 0,
                                   rows=memory.count.tolist() if memory is not None else [],
                                   compute_ms=begin.elapsed_time(end))
                        return nominal
                    check(self.t==25 and len(model.ring_log)==2,"Unexpected replan")
                    proposal,details = live.revise(path,frames[1],config,scale,memory,slots)
                    end.record()
                    end.synchronize()
                    changed,err = encode_tail(raw,proposal.cpu().numpy(),stats,config.tail)
                    active = int((details["requested"].norm(dim=1)>0.).sum())
                    log.update(**{k:v.tolist() for k,v in details.items()},online_updates=len(slots)
                               if config.mode!="local_dampen" else 0,nonzero_updates=active,
                               adjusted=e1.packed_array(changed),nominal=e1.packed_array(raw),
                               compute_ms=begin.elapsed_time(end),max_roundtrip_error=err)
                    memory = None
                    return torch.from_numpy(changed).to(nominal)

                model.get_action = step
        return EpisodeController
    return history


def validate(folder: Path, lock: str, d: dict, w: int, draw: int, mode: str) -> dict:
    name = filename(d,w,draw,mode)
    panel.bind_cell(folder,name,lock)
    row = read(folder/name)
    facts = d["inputs"][str(draw)]
    trace = row["trace"]
    check((row["task"],row["split"],row["mode"],row["train_seed"],row["eval_seed"],row["n_eval"],
           row["actuator"])==("pusht",d["split"],mode,w,draw,d["n"],"nominal")
          and row["local_selection"]==lock and row["starts"]==facts["starts"]
          and row["manifest_sha256"]==facts["manifest_sha256"]
          and d["runtime"]==dict(gpu=row["physical_gpu_uuid"],render=row["render_environment"])
          and all(trace[k]==facts[k] for k in ("initial_history_sha256","action_statistics_sha256")),
          "Mismatched local task, prefix, history or scale")
    raw = HOME/"cache/upstream"/folder.name/name.replace(".json",".txt.json")
    check(row["upstream_sha256"]==e1.sha256_file(raw) and
          row["episode_successes"]==read(raw)["metrics"]["episode_successes"],"Upstream success mismatch")
    reset.validate(row)
    if mode in COMMON:
        check_cell(row)
    if mode!="direct":
        direct = read(folder/filename(d,w,draw,"direct"))
        panel.validate_pair(direct,row)
    if mode in COMMON:
        return row
    check(row["adapter"]==d["configs"][mode] and
          digest(np.array(trace["primitive_mean_scale"]))==trace["action_statistics_sha256"],"Wrong control")
    steps = trace["live_steps"]
    calls = trace["solver_calls"]
    timer = row["solver_timing"]
    check(len(steps)==len(row["episode_successes"])==d["n"] and sum(row["episode_successes"])==row["successes"]
          and all(1<=t<=50 and (hit or t==50) for t,hit in zip(steps,row["episode_successes"],strict=True))
          and max(steps)==trace["primitive_steps"] and timer["num_solves"]==len(calls)==len(trace["plans"])
          ==(max(steps)+24)//25 and timer["forward_calls_sum"]==5*len(calls)
          and all(timer[k+"_sum"]==0 for k in ("get_cost_calls","candidate_action_sequences","candidate_action_steps",
              "configured_candidate_sequences_per_solve","configured_candidate_action_steps_per_solve",
              "candidate_sequences","final_mean_rescored_sequences")), "Budget or stopping error")
    for j,log in enumerate(trace["plans"]):
        base = direct["trace"]["solver_calls"][j]
        work = len(base["slots"]) if j and mode!="local_dampen" else 0
        check(log["nominal_sha256"]==base["plan_sha256"] and log["slots"]==base["slots"]
              and log["online_updates"]==work and log["parameter_updates"]==0
              and log["forward_calls"]==5 and 0.<=log["compute_ms"]<float("inf")
              and (not j or (0.<=log["max_previous_action_error"]<=1.e-4 and
                             0.<=log["max_roundtrip_error"]<=1.e-6)), "Different nominal or previous plan")
    old,new = executed(direct),executed(row)
    for i,t in enumerate(steps):
        end = min(t,direct["trace"]["live_steps"][i],35)
        check(np.array_equal(new[:end,i],old[:end,i]),"Unprotected command prefix")
    return row


def run(folder: Path, lock: str, design: dict, manifests: dict) -> None:
    original = e1.run_cell

    def dispatch(evaluator,args,task,w,draw,mode,policy,fallback,pairs,gpu):
        check(task=="pusht" and args.out==folder and args.split==design["split"] and args.n_dev==design["n"]
              and w in design["weights"] and draw in manifests and mode in ARMS,"Unregistered call")
        name = filename(design,w,draw,mode)
        if (folder/name).exists():
            return validate(folder,lock,design,w,draw,mode)
        panel.bind_cell(folder,name,lock,before=True)
        print("Local live",design["group"],w,draw,mode,flush=True)
        raw = HOME/"cache/upstream"/folder.name/name.replace(".json",".txt.json")
        check(not raw.exists(),"Unexpected upstream result")
        logpath = HOME/"log"/(folder.name+"-"+name+f"-{time.time_ns()}.txt")

        def adapter(**kwargs):
            check(kwargs["mode"]==mode and kwargs["gain"]==1.,"Unexpected solver mode")
            return live.CONTROLS[mode]

        def record(path,row):
            check(path==folder/name and versions()==design["code"],"Source changes")
            row.update(local_selection=lock,upstream_sha256=e1.sha256_file(raw),paired_reset=dict(receipt))
            reset.validate(row)
            panel.create(path,row)

        history = e1.instrumented_history if mode in COMMON else wrap_history(e1.instrumented_history)
        with patch.object(e1,"write_json",record),reset.common_prefix(evaluator.swm.World,draw) as receipt, \
                patch.object(e1,"instrumented_history",history), \
                patch.object(intact_ring,"RingConfig",RingConfig if mode in COMMON else adapter), \
                logpath.open("x") as log,redirect_stdout(log):
            original(evaluator,args,task,w,draw,mode,policy,manifests[draw] or fallback,pairs,gpu)
        return validate(folder,lock,design,w,draw,mode)

    argv = [__file__,"--out",str(folder),"--split",design["split"],"--tasks","pusht","--gain","1",
            "--train-seeds",*map(str,design["weights"]),"--n-dev",str(design["n"]),
            "--eval-seeds",*map(str,design["draws"]),"--modes",*design["arms"]]
    with patch.object(e1,"MODES",(*e1.MODES,*live.CONTROLS)),patch.object(e1,"run_cell",dispatch), \
            patch.object(sys,"argv",argv):
        e1.main()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("pilot","freeze","run"))
    parser.add_argument("group",choices=GROUPS)
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--selection")
    args = parser.parse_args()
    folder = directory(args.group,args.pilot)
    cfg,paths = setup(args.group)
    if args.command in ("pilot","freeze"):
        check(not folder.exists() and (args.command=="pilot")== (args.group=="pilot"),"Preserve earlier outputs")
        panel.create(folder/"design.json",dict(design=cfg,created_ns=time.time_ns()))
        stamp = e1.sha256_file(folder/"design.json")
        print("Selection",stamp,flush=True)
        if args.command=="freeze":
            sys.exit(0)
    else:
        stamp = args.selection or ""
    check(panel.selection(folder,stamp)["design"]==cfg,"Changed precommitment")
    run(folder,stamp,cfg,paths)
    check(setup(args.group)[0]==cfg,"Changed experiment inputs")
    print("Completed local",args.group,flush=True)
