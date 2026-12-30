"""Run the public SWM World and E5 solver with strictly pre-start and executed actions."""
from __future__ import annotations

from contextlib import nullcontext
import gc
from hashlib import sha256
import time
from unittest.mock import patch

import numpy as np
import torch

from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_e5_control as control
from experiments import mqr_jepa_e5_runtime as e5
from experiments import mqr_jepa_temporal_live as temporal

base, fork = temporal.base, temporal.fork
e1 = fork.e1
WORLD = ("direct","ring")


class Endpoints:
    """The environment can read reset/goal states. Only the five earlier actions are exposed."""
    fields = dict(tworoom=("proprio",), pusht=("state",), reacher=("qpos","qvel"),
                  cube=("qpos","qvel","privileged_block_0_pos","privileged_block_0_quat"))

    def __init__(self, task: str, archive, starts: list):
        self.view = fork.view(task,archive,starts)
        self.column_names = ("pixels",*self.fields[task])
        self.origins = [(e,t,t+26) for e,t in starts]
        self.history = {(e,max(0,t-5),t) for e,t in starts if t>0}
        check(len(starts)>0 and all(e>=0 and t>=0 and t+25<int(np.asarray(self.view["ep_len"][e]).item())
                                    for e,t in starts),
              "Window outside the source")

    def load_chunk(self, episodes, starts, ends) -> list:
        queries = [(int(e),int(t),int(s)) for e,t,s in zip(episodes,starts,ends,strict=True)]
        offsets = self.view["ep_offset"]
        if len(queries)==1 and queries[0] in self.history:
            e,t,s = queries[0]
            j = int(np.asarray(offsets[e]).item())
            return [dict(action=self.view["action"][j+t:j+s])]
        check(queries==self.origins,"Undeclared or non-causal E5 dataset read")
        rows = []
        for e,t,_ in self.origins:
            j = int(np.asarray(offsets[e]).item())+t
            item = {k:torch.from_numpy(np.stack((self.view[k][j], self.view[k][j+25])))
                    for k in self.column_names}
            item["pixels"] = item["pixels"].permute(0,3,1,2)
            rows.append(item)
        return rows


def configuration(task: str, draw: int, weight: int):
    """Use the released paper runtime's eval config with the headline Direct overrides."""
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(version_base=None,config_dir=str(e5.PAPER/"config/eval")):
        cfg = compose(config_name=task,overrides=[
            f"policy=recovery_delta_full_{task}_s{weight}/weights_epoch_5.pt",f"seed={draw}",
            "eval.num_eval=100","solver=cem","solver.batch_size=1",
            "solver._target_=prior_only_solver.PriorOnlySolver","++eval.actor_warmstart=true"])
    cfg.world.max_episode_steps = 2*cfg.eval.eval_budget
    check((cfg.plan_config.horizon,cfg.plan_config.receding_horizon,cfg.plan_config.action_block,
           cfg.eval.goal_offset_steps,cfg.eval.eval_budget,cfg.eval.dataset_name,cfg.eval.img_size)
          == (5,5,5,25,50,TASKS[task],224), "Unexpected paper evaluation settings")
    return cfg


def policy_class(rt, method: str, trace: dict):
    """Wrap the actual solver, preserving its queue, batching and history interface."""
    class Observed(rt.history.StatefulActionHistoryPolicy):
        def __init__(self, policy, initial_history):
            super().__init__(policy,initial_history)
            self.memory = None
            self.t = 0
            self.live = []
            self.solver = policy.solver
            self.solve = self.solver.solve
            self.model = self.solver.model
            self.plan = self.model.get_action
            s = policy.process["action"].scaler
            trace.update(initial_history_sha256=digest(self.history),
                         action_statistics_sha256=digest(np.stack((s.mean_,s.scale_))),
                         updates=[], live_steps=[0]*len(initial_history), _executed=[], _timing=[])

        def propose(self, inputs, horizon):
            second = self.t==25
            check(self.t in (0,25) and horizon==5 and self.live and len(trace["updates"])==int(second)
                  and ((self.memory is not None)==(second and method=="ring")),
                  "Unexpected E5 solve or memory reuse")
            if second:
                sent = np.stack(trace["_executed"][20:25],1)[self.live]
                check(np.array_equal(sent,self.history[self.live]), "Command history mismatch")
            torch.cuda.synchronize()
            start = time.perf_counter()
            path,goal,leaves,calls = control.capture(self.model,self.plan,inputs,method=="ring")
            torch.cuda.synchronize()
            middle = time.perf_counter()
            command,revision,self.memory = control.decide(
                path,goal,leaves,method,memory=self.memory,slots=self.live if second else None)
            torch.cuda.synchronize()
            end = time.perf_counter()
            trace["_timing"].append(dict(forward_ms=(middle-start)*1000.,extra_ms=(end-middle)*1000.))
            seen = torch.cat((path.start[:,None],goal[:,None],path.prediction.detach()),1)
            trace["updates"].append(dict(slots=self.live, step=self.t, calls=calls,
                seen=base.pack(seen), nominal=base.pack(path.command), inputs={k:e1.array_digest(v)
                    for k,v in inputs.items()}, bytes=0 if self.memory is None else self.memory.nbytes,
                vjp=int(revision is not None), correction={} if revision is None else
                    {k:base.pack(v) for k,v in revision._asdict().items()}))
            return command

        def dispatch(self, info, *args, **kwargs):
            # No physics, episode index, success or archive action enters the model.
            safe = {k:info[k] for k in ("pixels","goal","action")}
            with patch.object(self.model,"get_action",self.propose):
                result = self.solve(safe,*args,**kwargs)
            trace["updates"][-1]["queue"] = e1.array_digest(result["actions"])
            return result

        def get_action(self, info_dict, **kwargs):
            check("_needs_flush" not in info_dict,"Expected wait-mode evaluation")
            dead = np.asarray(info_dict.get("terminated",np.zeros(len(self.history))),bool)
            self.live = np.flatnonzero(~dead.reshape(-1)).tolist()
            with patch.object(self.solver,"solve",self.dispatch):
                result = super().get_action(info_dict,**kwargs)
            check(np.isfinite(result[self.live]).all(),"Invalid physical command")
            for i in self.live:
                trace["live_steps"][i] += 1
            trace["_executed"].append(np.ascontiguousarray(result).copy())
            self.t += 1
            trace["primitive_steps"] = self.t
            return result
    return Observed


@torch.inference_mode()
def evaluate(rt, model, archive, source: dict, stats: np.ndarray, method: str,
             workers: int, nvidia: bool) -> tuple:
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    task, w, draw = (source[k] for k in ("task","train_seed","eval_seed"))
    cfg = configuration(task,draw,w)
    check(method in WORLD and len(source["starts"])==100 and cfg.world==source["evaluation_config"]["world"]
          and (not nvidia or task=="reacher") and 1<=workers<=16 and (workers==1 or task=="cube"),
          "Invalid E5 World settings")
    swm = rt.eval.swm
    dataset = Endpoints(task,archive,source["starts"])
    episodes,starts = map(list,zip(*source["starts"]))
    history = rt.history.build_initial_history(base.HistoryRows(dataset,stats.shape[1]),episodes,starts,5)
    check(digest(history)==source["trace"]["initial_history_sha256"], "Changed initial history")
    transform = {k:rt.eval.img_transform(cfg) for k in ("pixels","goal")}
    solver = instantiate(cfg.solver,model=model)
    check(type(solver) is rt.prior_only_solver.PriorOnlySolver and solver.model is model,
          "Wrong E5 solver or frozen model")
    policy = swm.policy.WorldModelPolicy(solver=solver,config=swm.PlanConfig(**cfg.plan_config),
            transform=transform,process={"action":rt.history.BlockStandardScaler(fork.scaler_from(stats))})
    trace,physical = {},[]
    world = swm.World(**cfg.world,image_shape=(224,224))
    scheduler = None
    try:
        if workers>1:
            scheduler = base.CubeScheduler(world.envs,workers)
        world.set_policy(policy_class(rt,method,trace)(policy,history))
        shared = base.reset.common_prefix(swm.World,draw) if task=="pusht" else nullcontext()
        renderer = base.native.renderer() if nvidia else nullcontext()
        with shared as reset, renderer as camera, base.measure.observe(swm.World,task,physical):
            metrics = world.evaluate(dataset=dataset,episodes_idx=episodes,start_steps=starts,
                     eval_budget=50,goal_offset=25,callables=OmegaConf.to_container(cfg.eval.callables,resolve=True),
                     video=None)
        timing = solver.timing_summary()
        check(timing["num_solves"]==len(trace["updates"]) and metrics.get("seeds") is None
              and all(timing[k+"_sum"]==0. for k in ("candidate_action_steps","get_cost_calls",
                                                      "configured_rollout_budget")), "Unexpected search or reset")
    finally:
        if scheduler is not None:
            scheduler.close()
        base.close_world(world)
    actual = np.stack(trace.pop("_executed"))
    trace["executed"] = e1.packed_array(actual)
    trace["all_actions_sha256"] = sha256(actual.tobytes()).hexdigest()
    trace["first_plan_executed_sha256"] = sha256(actual[:25].tobytes()).hexdigest()
    row = dict(task=task,n_eval=100,eval_seed=draw,train_seed=w,starts=source["starts"],scale=stats.tolist(),
               trace=trace,physical=physical,method=method,camera=camera,
               episode_successes=np.asarray(metrics["episode_successes"]).tolist())
    if task=="pusht":
        row["paired_reset"] = reset
    gc.collect()
    return row,trace.pop("_timing")


def validate(row: dict, source: dict, method: str) -> None:
    """Check the paired starting law, precise budget, action queue and actual delivery."""
    trace, ref = row["trace"],source["trace"]
    scales = np.asarray(row["scale"])
    stops = np.asarray(trace["live_steps"])
    issued = executed(row)
    check(method in WORLD and row["method"]==method and all(row[k]==source[k] for k in
          ("task","train_seed","eval_seed","starts","n_eval")) and len(row["physical"])==len(stops)==100
          and len(row["episode_successes"])==100 and digest(scales)==trace["action_statistics_sha256"]
          and all(trace[k]==ref[k] for k in ("initial_history_sha256","action_statistics_sha256"))
          and trace["updates"][0]["inputs"]==ref["solver_calls"][0]["inputs"]
          and ((stops>=1)&(stops<=50)&(np.asarray(row["episode_successes"],bool)|(stops==50))).all()
          and len(trace["updates"])==1+int((stops>25).any()) and len(issued)==stops.max(),
          "Mismatched controls, stopping or prior history")
    base.reset.validate(row)
    if row["task"]=="pusht":
        check(all(row["paired_reset"][k]==source["paired_reset"][k] for k in
              ("seeds","rule","implementation","reset_sha256","restored_sha256")), "Different PushT reset")
    for i,entry in enumerate(trace["updates"]):
        slots = np.flatnonzero(stops > 25*i).tolist()
        n,d = len(slots),scales.shape[1]
        check(entry["step"]==25*i and entry["slots"]==slots and entry["calls"]==control.expected(n,d*5)
              and entry["vjp"]==int(method=="ring") and entry["bytes"]==
              ((192*4+(192+d)*8)*100 if method=="ring" and i==0 else 0), "Wrong E5 work or memory")
        temporal.payload(entry["seen"],(n,7,192),"<f4")
        u = temporal.payload(entry["nominal"],(n,5,d*5),"<f4")
        if method=="ring":
            # Shape validation is shared with E1 only after the E5-specific actor was checked.
            shapes = dict(entry["calls"])
            shapes["intent_actor"] = shapes.pop("inverse_actor")
            revised = temporal.validate_inputs(entry,shapes,n,5*d)
            check(np.array_equal(revised["actions"],u+revised["step"]) and
                  (i or not revised["beta"].any()),"Invalid nominal or prior feedback")
            u = revised["actions"]
        else:
            check(not entry["correction"],"Direct intervention")
        check(digest(u)==entry["queue"],"E5 solver changed actions")
        commands = inverse_transform(u,scales)
        for j,s in enumerate(slots):
            t = min(25,stops[s]-25*i)
            check(np.array_equal(issued[25*i:25*i+t,s],commands[j,:t]),"Undelivered E5 actions")
