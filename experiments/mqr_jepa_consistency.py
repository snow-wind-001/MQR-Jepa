"""Second, separately frozen four-task contrast on the original Direct evaluator."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack, nullcontext, redirect_stdout
from dataclasses import asdict
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_clear_stopping as stopping
from analysis.mqr_jepa_intact_audit import EVAL, TRAIN, check, check_cell, digest, executed, read, source_facts
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_reset as reset
from mqr.jepa import consistency as method, intact_ring
from mqr.jepa.intact_ring import RingConfig

PARENT = "3e5eece092ae13025c5aa045e6700220e751f450ecf5667db1463a99cb51b182"
ROUTE = ROOT/"analysis/results/mqr_jepa_v4/route_a"
REFERENCE = ROUTE/"e1_official"
OUT = ROUTE/"e1_consistency"
HOME = e1.DEFAULT_HOME
PRIMARY = "consistency_guard"
SHARED = ("direct","identity")
ARMS = tuple(method.POLICIES)


def versions() -> dict:
    files = [Path(__file__), ROOT/"test_mqr_jepa_consistency.py", ROOT/"analysis/mqr_jepa_consistency_protocol.md",
             ROOT/"analysis/mqr_jepa_consistency.py",ROOT/"analysis/mqr_jepa_consistency_pairing.py",
             Path(stopping.__file__)]
    files += [ROOT/f"mqr/jepa/{m}.py" for m in ("consistency","local_live","temporal_planes","local_response",
              "local_inverse","signed_control","signed_motion","arrival_memory")]
    files += [ROOT/f"analysis/mqr_jepa_{m}.py" for m in ("temporal_planes","local_inverse","intact_guarded",
              "arrival_live")]
    return {str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files}


def setup(pilot: bool) -> dict:
    """Freeze official source metadata without opening any rollout record."""
    lock = panel.selection(REFERENCE,PARENT)
    parent = panel.validate_lock(lock)
    check(lock["runtime"] == panel.environment(), "Different device or renderer")
    tasks = ("pusht",) if pilot else tuple(parent["tasks"])
    split, n = ("dev",12) if pilot else ("official",100)
    weights, draws = ((3072,), (32171,)) if pilot else (TRAIN,EVAL)
    inputs = {t:{str(k):v for k,v in source_facts(HOME,t,split,n,list(draws)).items()} for t in tasks}
    return dict(parent=PARENT, primary=PRIMARY, tasks=list(tasks), split=split, n=n, weights=list(weights),
                draws=list(draws), arms=list((*SHARED,*ARMS) if pilot else ("direct",*ARMS)),
                configs={k:asdict(v) for k,v in method.POLICIES.items()}, workers=parent["workers"],
                runtime=lock["runtime"], inputs=inputs, code=versions())


@contextmanager
def observe(world_type, task: str, physical: list):
    """Recorder outside the policy. The base SWM environment alone still terminates each slot."""
    if task == "pusht":
        with stopping.record(world_type,task,"moderate",physical):
            yield
        return
    original = world_type._run

    def attach(env, i, stack):
        step = env.step
        after = []
        record = dict(slot=i, after=after)
        physical.append(record)
        if task == "cube":
            import mujoco
            flag = mujoco.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mujoco.mj_stateSize(env._model,flag), np.float64)
            mujoco.mj_getState(env._model,env._data,state,flag)
            target = env._cube_target_mocap_ids[0]
            record.update(initial=np.r_[env._data.qpos,env._data.qvel].tolist(),integration=digest(state),
                          target=np.r_[env._data.mocap_pos[target],env._data.mocap_quat[target]].tolist())
        elif task == "reacher":
            inner = env.env
            advance = inner.step
            check(env.action_repeat==2 and inner.task.qpos_threshold==.05,"Changed internal stopping contract")
            record.update(target=inner.task.target_qpos.tolist(),internal=[])

            def substep(*args,**kwargs):
                result = advance(*args,**kwargs)
                record["internal"][-1].append(dict(q=inner.physics.data.qpos.tolist(),last=bool(result.last())))
                return result
            stack.enter_context(patch.object(inner,"step",substep))
        else:
            check(task=="tworoom","Unknown physical trace")
            record.update(initial=env.agent_position.tolist(),target=env.target_position.tolist())

        def wrapper(*args,**kwargs):
            if task=="reacher":
                record["internal"].append([])
            result = step(*args,**kwargs)
            if task=="cube":
                after.append(env._data.joint("object_joint_0").qpos.tolist())
            elif task=="reacher":
                after.append(env.env.physics.data.qpos.tolist())
            else:
                after.append(env.agent_position.tolist())
            return result
        return wrapper

    def run(world,*args,**kwargs):
        check(not physical,"Second world in a single rollout")
        with ExitStack() as stack:
            for i, item in enumerate(world.envs.envs):
                stack.enter_context(patch.object(item.unwrapped,"step",attach(item.unwrapped,i,stack)))
            return original(world,*args,**kwargs)
    with patch.object(world_type,"_run",run):
        yield


def wrap_history(instrument):
    """Keep all nominal solver calls intact and intervene before the physical decoder."""
    def history(upstream, config: method.Policy, trace):
        base = instrument(upstream,RingConfig("identity"),trace)

        class ConsistencyPolicy(base):
            def __init__(self, policy, initial_history):
                super().__init__(policy,initial_history)
                model = policy.solver.model
                original = model.get_action
                normalizer = policy.process["action"].scaler
                stats = np.stack((normalizer.mean_,normalizer.scale_))
                trace["primitive_mean_scale"] = stats.tolist()
                scale = float(np.sqrt(np.mean(np.square(stats[1,:3]))))
                memory = None

                @torch.inference_mode()
                def step(*args,**kwargs):
                    nonlocal memory
                    nominal = original(*args,**kwargs)
                    frames, = trace.pop("_latents")
                    log = model.ring_log[-1]
                    slots = log["slots"]
                    first = len(model.ring_log)==1
                    check((first and self.t==0 and slots==list(range(len(nominal)))) or
                          (self.t==25 and len(model.ring_log)==2), "Unexpected solve")
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    raw = nominal.cpu().numpy()
                    physical = torch.as_tensor(method.decode(raw,stats),device=nominal.device)
                    begin.record()
                    plan = method.Plan(frames[0],torch.stack(frames[2:],1),physical)
                    if first:
                        memory, details = method.remember(plan,config,scale)
                    else:
                        revised, details = method.revise(plan,frames[1],memory,slots,config,scale)
                        memory = None
                    end.record()
                    if first:
                        output = nominal
                    else:
                        new, error = method.encode(raw,revised.cpu().numpy(),stats)
                        output = torch.from_numpy(new).to(nominal)
                    torch.cuda.synchronize()
                    wall_ms = (time.perf_counter()-start)*1000.
                    log.update(nominal_sha256=e1.array_digest(raw),parameter_updates=0,
                               visual_sha256=e1.array_digest(torch.stack(frames,1)),
                               compute_ms=begin.elapsed_time(end),wall_ms=wall_ms,
                               **{k:v.tolist() for k,v in details.items()})
                    if first:
                        log.update(extra_bytes=memory.nbytes if memory is not None else 0, readout_fits=0)
                    else:
                        # online_updates follows the evaluator's processed-slot convention.
                        # Count actual regression fits and command changes separately.
                        log.update(online_updates=len(slots),readout_fits=len(slots) if config.basis!="none" else 0,
                                   nonzero_updates=int((new!=raw).any((1,2)).sum()),
                                   nominal=e1.packed_array(raw),adjusted=e1.packed_array(new),
                                   max_roundtrip_error=error)
                    return output

                model.get_action = step
        return ConsistencyPolicy
    return history


def name(d: dict, task: str, weight: int, draw: int, mode: str) -> str:
    return f"{d['split']}-{task}-s{weight}-e{draw}-{mode}.json"


def shared(folder: Path, d: dict, task: str, weight: int, draw: int, mode: str) -> dict:
    check(mode in SHARED, "Missing shared control")
    src = REFERENCE if d["split"]=="official" else folder
    path = src/name(d,task,weight,draw,mode)
    if src == REFERENCE:
        panel.bind_cell(src,path.name,PARENT)
    row = read(path)
    check_cell(row)
    reset.validate(row)
    return row


def validate(folder: Path, d: dict, sha: str, task: str, w: int, draw: int, mode: str) -> dict:
    filename = name(d,task,w,draw,mode)
    panel.bind_cell(folder,filename,sha)
    r = read(folder/filename)
    tr, facts = r["trace"], d["inputs"][task][str(draw)]
    check((r["task"],r["split"],r["mode"],r["train_seed"],r["eval_seed"],r["n_eval"],r["actuator"]) ==
          (task,d["split"],mode,w,draw,d["n"],"nominal") and r["selection"]==sha and r["starts"]==facts["starts"]
          and r["manifest_sha256"]==facts["manifest_sha256"] and r["simulation_workers"]==d["workers"][task]
          and d["runtime"]==dict(gpu=r["physical_gpu_uuid"],render=r["render_environment"])
          and all(tr[k]==facts[k] for k in ("initial_history_sha256","action_statistics_sha256")),
          "Source, scale or release changed")
    raw = HOME/"cache/upstream"/folder.name/filename.replace(".json",".txt.json")
    check(r["upstream_sha256"]==e1.sha256_file(raw) and r["episode_successes"]==read(raw)["metrics"]["episode_successes"],
          "Official success records disagree")
    check_cell(r)
    reset.validate(r)
    if mode=="direct":
        if d["split"]=="official":
            base = shared(folder,d,task,w,draw,"direct")
            check(all(base[k]==r[k] for k in ("episode_successes","starts","checkpoint","evaluation_config",
                      "action_history","world_sha256","script_sha256","environment_seeds","versions"))
                  and base.get("paired_reset")==r.get("paired_reset")
                  and all(base["trace"][k]==tr[k] for k in ("solver_calls","live_steps","module_inputs",
                                                           "all_actions_sha256")), "Direct replication drift")
        return r
    direct = shared(folder,d,task,w,draw,"direct")
    panel.validate_pair(direct,r)
    if mode=="identity":
        return r
    check(r["adapter"]==d["configs"][mode] and digest(np.array(tr["primitive_mean_scale"]))==tr["action_statistics_sha256"]
          and len(r["physical"])==d["n"], "Wrong adapter, action scale or slot count")
    identity = shared(folder,d,task,w,draw,"identity")
    for j,log in enumerate(tr["plans"]):
        check(log["parameter_updates"]==0 and log["nominal_sha256"]==direct["trace"]["solver_calls"][j]["plan_sha256"]
              and log["visual_sha256"]==identity["trace"]["identity_latents"][j]["sha256"]
              and all(0.<=log[k]<float("inf") for k in ("compute_ms","wall_ms"))
              and log["readout_fits"]==(len(log["slots"]) if j and method.POLICIES[mode].basis!="none" else 0)
              and (not j or 0.<=log["max_roundtrip_error"]<1.e-5), "Plan or computation drift")
    a,b = executed(direct),executed(r)
    for slot,(left,right) in enumerate(zip(direct["trace"]["live_steps"],tr["live_steps"],strict=True)):
        t = min(left,35)
        check(t==min(right,35) and a[:t,slot].tobytes()==b[:t,slot].tobytes(), "Unprotected prefix")
    return r


def run(folder: Path, d: dict, sha: str, task: str) -> None:
    original = e1.run_cell
    check(task in d["tasks"], "Wrong task")
    if d["split"]=="official":
        check((REFERENCE/"summary.json").is_file() and len(list(REFERENCE.glob("official-*.json")))==288,
              "Wait for the complete original comparison")
        panel.verify_assets(HOME,[task])

    def dispatch(evaluator,args,kind,w,draw,mode,policy,manifest,pairs,gpu):
        check(args.out==folder and kind==task and args.split==d["split"] and w in d["weights"]
              and draw in d["draws"] and mode in d["arms"], "Unregistered cell")
        filename = name(d,task,w,draw,mode)
        if (folder/filename).is_file():
            return validate(folder,d,sha,task,w,draw,mode)
        panel.bind_cell(folder,filename,sha,before=True)
        print("Consistency live",task,w,draw,mode,flush=True)
        raw = HOME/"cache/upstream"/folder.name/filename.replace(".json",".txt.json")
        check(not raw.exists(), "Unexpected existing response")
        physical = []
        logpath = HOME/"log"/(folder.name+"-"+filename+f"-{time.time_ns()}.txt")

        def adapter(**kwargs):
            check(kwargs["mode"]==mode and kwargs["gain"]==1., "Different adapter choice")
            return method.POLICIES[mode]

        def store(path,row):
            check(path==folder/filename and d["code"]==versions(), "Source changed")
            row.update(selection=sha,upstream_sha256=e1.sha256_file(raw),physical=physical)
            if task=="pusht":
                row.update(paired_reset=dict(receipt))
            reset.validate(row)
            panel.create(path,row)

        world = evaluator.swm.World
        renderer = reset.common_prefix(world,draw) if task=="pusht" else nullcontext()
        history = e1.instrumented_history if mode in SHARED else wrap_history(e1.instrumented_history)
        with renderer as receipt, observe(world,task,physical), patch.object(e1,"write_json",store), \
                patch.object(e1,"instrumented_history",history), \
                patch.object(intact_ring,"RingConfig",RingConfig if mode in SHARED else adapter), \
                logpath.open("x") as log,redirect_stdout(log):
            original(evaluator,args,task,w,draw,mode,policy,manifest,pairs,gpu)
        return validate(folder,d,sha,task,w,draw,mode)

    argv = [__file__,"--out",str(folder),"--split",d["split"],"--tasks",task,"--gain","1",
            "--cube-workers",str(d["workers"]["cube"]),"--n-dev",str(d["n"]),"--train-seeds",*map(str,d["weights"]),
            "--eval-seeds",*map(str,d["draws"]),"--modes",*d["arms"]]
    with patch.object(e1,"MODES",(*e1.MODES,*ARMS)),patch.object(e1,"run_cell",dispatch),patch.object(sys,"argv",argv):
        e1.main()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("pilot","freeze","run"))
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--task",choices=e1.TASKS)
    parser.add_argument("--selection")
    args = parser.parse_args()
    pilot = args.command=="pilot"
    check((args.pilot is not None)==pilot and (args.task is not None)==(args.command=="run"),"Inconsistent request")
    folder = args.pilot.resolve() if pilot else OUT
    check(not pilot or HOME/"cache" in folder.parents,"Separate pilot folder required")
    design = setup(pilot)
    selection = args.selection
    if args.command!="run":
        check(not selection and not folder.exists(),"Preserve prior trials")
        panel.create(folder/"design.json",dict(design=design,created_ns=time.time_ns()))
        selection = e1.sha256_file(folder/"design.json")
        print("Selection",selection,flush=True)
        if not pilot:
            sys.exit(0)
    check(panel.selection(folder,selection)["design"]==design,"Changed frozen design")
    run(folder,design,selection,"pusht" if pilot else args.task)
    check(setup(pilot)==design,"Changed input after run")
    print("Completed consistency",args.task or "pilot",flush=True)
