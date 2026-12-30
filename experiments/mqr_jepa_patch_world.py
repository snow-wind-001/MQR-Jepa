"""Live upstream World evaluation of the two declared second-plan PushT policies."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_reset as reset
from experiments import mqr_jepa_patch_replan as trial
from experiments.mqr_jepa_intact_world import close_world

e1, fit, base = trial.e1, trial.fit, trial.base
ARMS = ("frozen", trial.PRIMARY)


class HistoryRows:
    """Expose previous commands and their width to the upstream history builder, without a column scan."""

    def __init__(self, dataset):
        self.data = dataset

    def get_col_data(self, column: str) -> np.ndarray:
        check(column == "action", "Unexpected history column")
        return np.empty((0, 2), dtype=np.float32)

    def load_chunk(self, *args):
        return self.data.load_chunk(*args)


def issue(action: np.ndarray, slots: list[int], step: int, plans: dict) -> np.ndarray:
    """Return real units after the upstream queue and scaler, before history is updated."""
    check(action.dtype == np.float32 and action.ndim == 2 and action.shape[1] == 2 and 0 <= step < 50
          and slots == sorted(set(slots)) and all(0 <= k < len(action) for k in slots),
          "Bad primitive controls")
    if step < 25 or not slots:
        return action
    check(set(plans) == {"nominal","revised","eligible"} and plans["eligible"][slots].all(),
          "Unobserved or reactivated slot")
    j = step - 25
    check(np.array_equal(action[slots], plans["nominal"][slots,j]), "Queue and nominal plan disagree")
    result = action.copy()
    result[slots] = plans["revised"][slots,j]
    check(np.isfinite(result[slots]).all(), "Invalid command")
    return result


def policy_class(upstream, trace: dict, nets: base.Models, arm: str):
    """Instrument the unchanged solver. The new branch only consumes that solver's own activations."""
    check(arm in ARMS, "Unexpected public controller")
    parent = e1.instrumented_history(upstream, None, trace)

    class Live(parent):
        def __init__(self, policy, history):
            super().__init__(policy, history)
            action = policy.get_action
            solve = policy.solver.solve
            model = policy.solver.model
            stats = policy.process["action"].scaler
            norm = np.stack([stats.mean_,stats.scale_])
            limit = float(np.sqrt(np.square(norm[1]).mean()))
            plans = {}
            trace["revision"] = {}

            @torch.inference_mode()
            def observed(observations, *args, **kwargs):
                check(self.t == 25*len(trace["solver_calls"]) and self.t in (0,25)
                      and self.live, "Unexpected solve time")
                if self.t == 0:
                    check(self.live == list(range(len(history))), "Missing first action")
                    return solve(observations,*args,**kwargs)
                slots = list(self.live)
                previous = self.history[slots].copy()
                actual = np.stack(trace["_executed"][-5:],axis=1)[slots]
                check(np.array_equal(previous,actual), "History missing executed commands")
                views, signatures = {}, {}
                if arm == trial.PRIMARY:
                    with base.scene.capture(model.encoder) as (_,outputs):
                        response = solve(observations,*args,**kwargs)
                    check(len(outputs["late"]) == len(outputs["early"]) == 2, "Extra image encoding")
                    for j,key in enumerate(("cls_late","goal_cls_late")):
                        _,late,_ = base.rp.strip(outputs,j,len(slots))
                        q, bits = base.scene.decode(nets.readers.networks["late"],late)
                        views[key] = q
                        signatures[key] = dict(bits=bits,tokens=digest(late.half().cpu().numpy()))
                else:
                    response = solve(observations,*args,**kwargs)
                nominal = inverse_transform(response["actions"].cpu().numpy(),norm)
                revised = base.commands(nets,views,previous,nominal,trial.METHODS[arm],limit,fit.DEVICE)
                plans["eligible"] = np.zeros(len(history),dtype=bool)
                plans["eligible"][slots] = True
                for k,v in (("nominal",nominal),("revised",revised)):
                    plans[k] = np.full((len(history),25,2),np.nan,dtype=np.float32)
                    plans[k][slots] = v
                trace["revision"] = dict(slots=slots, history=digest(previous), masks=signatures,
                                         nominal=digest(nominal), plan=digest(revised))
                return response

            def physical_action(*args,**kwargs):
                raw = action(*args,**kwargs)
                return issue(raw,self.live,self.t,plans)

            policy.solver.solve = observed
            policy.get_action = physical_action

    return Live


def sent(trace: dict, wins: np.ndarray) -> np.ndarray:
    """Reconstruct only actions actually delivered before a first hit."""
    stops = np.asarray(trace["live_steps"])
    n = len(stops)
    raw = np.stack(trace.pop("_executed"),axis=1)
    clock = np.arange(raw.shape[1])
    check(raw.shape == (n,trace["primitive_steps"],2) and 1 <= raw.shape[1] <= 50
          and wins.shape == (n,) and wins.dtype == np.bool_ and np.issubdtype(stops.dtype,np.integer)
          and (stops >= 1).all() and (stops <= raw.shape[1]).all() and (wins | (stops == 50)).all(),
          "Wrong live-step accounting")
    active = clock[None] < stops[:,None]
    check(np.isfinite(raw[active]).all() and np.isnan(raw[~active]).all(), "Bad live mask")
    command = np.zeros((n,50,2),dtype=np.float32)
    command[:,:raw.shape[1]] = np.where(active[:,:,None],raw,0.)
    return command


def verify(record: dict, direct: dict, native: dict | None, arm: str) -> None:
    """Compare against archived evidence only after both live decisions."""
    trace, old = record["trace"], direct["trace"]
    check(arm in ARMS and record["arm"] == arm and record["paired_reset"] == direct["paired_reset"]
          and record["starts"] == direct["starts"] and all(trace[k] == old[k] for k in (
              "initial_history_sha256", "action_statistics_sha256", "module_inputs",
              "solver_calls", "first_plan_executed_sha256")), "Changed upstream configuration or solver")
    after = np.flatnonzero(np.asarray(trace["live_steps"])>25).tolist()
    check(after == np.flatnonzero(np.asarray(old["live_steps"])>25).tolist()
          and len(trace["solver_calls"]) == 1 + int(bool(after)), "Different surviving slots")
    if arm == "frozen":
        check(trace["live_steps"] == old["live_steps"] and record["success"] == direct["episode_successes"]
              and trace["all_actions_sha256"] == old["all_actions_sha256"], "World did not match Direct")
    if after:
        rev = trace["revision"]
        check(rev["slots"] == after and (arm != "frozen" or rev["nominal"] == rev["plan"]),
              "Wrong second segment")
    else:
        check(not trace["revision"], "Empty batch received a replan")
    if native is not None:
        arrays = native["arms"][arm]
        check(record["issued"] == arrays["sent"] and digest(np.array(trace["live_steps"],dtype=np.int64))
              == arrays["stops"] and digest(np.asarray(record["success"],dtype=bool)) == arrays["success"],
              "Upstream actions or outcomes differ from independent simulation")
        if after:
            masks = native["calls"][1]["masks"]
            expected = {k:masks[k] for k in ("cls_late","goal_cls_late")} if arm == trial.PRIMARY else {}
            check(rev["masks"] == expected and rev["plan"] == arrays["plan"]
                  and rev["nominal"] == native["arms"]["frozen"]["plan"]
                  and rev["history"] == native["calls"][1]["issued"], "Changed camera or revision")

def evaluate(evaluator, model, nets: base.Models, w: int, draw: int, arm: str, spec: dict, metadata: dict) -> dict:
    from hydra import compose, initialize_config_dir, utils
    from omegaconf import OmegaConf
    from sdpa_policy import sdpa_kernel_context

    clips_home = trial.clips.HOME
    checkpoint = e1.checkpoint(clips_home,"pusht",w)
    with initialize_config_dir(version_base=None,config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name="pusht",overrides=[
            "solver=direct", f"seed={draw}", f"policy={checkpoint}", f"cache_dir={clips_home}",
            "eval.num_eval=100","eval.protocol=official","eval.inference_mode=direct",
            "++eval.save_video=false","sdpa_backend=math",
        ])
    evaluator.validate_evaluation_contract(cfg)
    check((cfg.plan_config.horizon,cfg.plan_config.receding_horizon,cfg.plan_config.action_block,
           cfg.eval.goal_offset_steps,cfg.eval.eval_budget,cfg.eval.dataset_name) ==
          (5,5,5,25,50,"pusht_expert_train"), "Wrong E1 task or decision budget")
    fact = spec["inputs"][str(draw)]
    episodes, starts = map(list,zip(*fact["starts"]))
    check(len(episodes) == cfg.eval.num_eval, "Changed batch length")
    cfg.world.max_episode_steps = 2*cfg.eval.eval_budget
    swm = evaluator.swm
    dataset = swm.data.HDF5Dataset(cfg.eval.dataset_name,keys_to_cache=[],cache_dir=clips_home)
    trace = {}
    world = swm.World(**cfg.world,image_shape=(224,224))
    try:
        history = evaluator.build_initial_history(HistoryRows(dataset),episodes,starts,5)
        check(digest(history) == fact["initial_history_sha256"], "Different previous commands")
        process = {"action":evaluator.BlockStandardScaler(trial.scaler(fact,metadata))}
        transform = {key:evaluator.img_transform(cfg) for key in ("pixels","goal")}
        model.interpolate_pos_encoding = True
        solver = utils.instantiate(cfg.solver,model=model)
        policy = swm.policy.WorldModelPolicy(solver=solver,config=swm.PlanConfig(**cfg.plan_config),
                                             process=process,transform=transform)
        live = policy_class(evaluator.StatefulActionHistoryPolicy,trace,nets,arm)
        world.set_policy(live(policy,history))
        with reset.common_prefix(swm.World,draw) as start, sdpa_kernel_context("math"):
            metrics = world.evaluate(dataset=dataset,start_steps=starts,goal_offset=cfg.eval.goal_offset_steps,
                                     eval_budget=cfg.eval.eval_budget,episodes_idx=episodes,
                                     callables=OmegaConf.to_container(cfg.eval.callables,resolve=True),video=None)
    finally:
        close_world(world)
        if dataset.h5_file is not None:
            dataset.h5_file.close()
    hits = np.asarray(metrics["episode_successes"])
    commands = sent(trace,hits)
    result = dict(task="pusht",n_eval=len(starts),eval_seed=draw,weight=w,arm=arm,starts=fact["starts"],
                  paired_reset=start,trace=trace,success=hits.tolist(),issued=digest(commands),
                  model=spec["checkpoints"][str(w)],solver=cfg.solver._target_)
    reset.validate(result)
    return result


@torch.inference_mode()
def run(selection: str, verify_only: bool, pilot: bool) -> None:
    gpu = e1.bind_gpu()
    import eval as evaluator
    import cv2

    cv2.setNumThreads(1)
    check(not (pilot and (selection or verify_only)), "Pilot is separate")
    if pilot:
        spec,book = trial.development()
    else:
        check(trial.bind(selection)["world"] == list(ARMS), "Unknown upstream arms")
        spec,book = trial.audited("published")
        native = read(trial.OUT/"receipts.json")
        check(native["selection"] == selection, "Changed native design")
    _,_,inventory = trial.observer.study.inputs()
    submissions = {}
    for w in spec["weights"]:
        trained = inventory["weights"][str(w)]
        check(trained["weights"] == spec["checkpoints"][str(w)], "Wrong checkpoint")
        model = fit.checkpoint(w,trained)
        nets = base.networks(w,gpu)
        initial = base.fingerprints(model,nets)
        for draw in spec["draws"]:
            key = trial.name(w,draw)
            for arm in ARMS:
                record = evaluate(evaluator,model,nets,w,draw,arm,spec,book[key])
                if pilot:
                    direct = book[key]["reference"]
                    comparison = None
                else:
                    direct = read(trial.prior.E1/trial.prior.public_name(w,draw))
                    path = trial.OUT/"published"/(key+".json")
                    check(trial.sha(path) == native["cells"]["published"][key], "Changed native submission")
                    comparison = read(path)
                verify(record,direct,comparison,arm)
                check(base.fingerprints(model,nets) == initial, "Changed weights during control")
                if not pilot:
                    path = trial.OUT/"upstream"/(key+"-"+arm+".json")
                    trial.clips.save(path,record,verify_only)
                    submissions[path.name] = trial.sha(path)
                print("Checked upstream live",key,arm,flush=True)
                gc.collect()
        del model,nets
        gc.collect()
        torch.cuda.empty_cache()
    if not pilot:
        trial.bind(selection)
        trial.clips.save(trial.OUT/"world.json",dict(selection=selection,cells=submissions),verify_only)
    print("Verified live pilot" if pilot else "Verified live public panel",len(spec["weights"])*len(spec["draws"])*2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selection",default="")
    grp = cli.add_mutually_exclusive_group()
    grp.add_argument("--pilot",action="store_true")
    grp.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    run(args.selection,args.verify,args.pilot)
