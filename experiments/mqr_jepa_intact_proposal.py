"""Development-only extension of the upstream Guarded A proposal distribution.

The original solver generates its Gaussian tensor before _score is called.
The extension replaces a subset in place at that boundary, before evaluation,
so the unmodified solver also uses those exact candidates for elite updates.
It does not change model scoring or final selection.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_guarded as guarded
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_world import close_world
from mqr.jepa.intact_proposal import MODES, Proposal, START

STAGES = ("late","both")
PANELS = {"smoke":(12,(3072,),(32171,)), "dev1":(100,(3072,),(32171,)),
          "check3":(100,e1.TRAINING_SEEDS,(32223,)),
          "check4":(100,e1.TRAINING_SEEDS,(32261,32263,32267))}


def sources() -> dict:
    return {"extension":e1.sha256_file(Path(__file__)),
            "learner":e1.sha256_file(ROOT/"mqr/jepa/intact_proposal.py"),
            "protocol":e1.sha256_file(ROOT/"analysis/mqr_jepa_proposal_protocol.md")}


def label(stage: str, mode: str) -> str:
    if stage not in STAGES or mode not in MODES:
        raise ValueError("Unknown proposal schedule")
    return f"{stage}_{mode}"


class Intervention:
    """Hold state for one solver call, separated by live slot and CEM round."""

    def __init__(self, stage: str, mode: str):
        self.label = label(stage,mode)
        self.stage = stage
        self.mode = mode
        self.selection = []
        self.arrays = {}
        self.logs = []
        self.elapsed_ns = 0

    def solve(self, solver, solve, live: list[int], *args, **kwargs) -> dict:
        solve_id = len(self.selection)
        check(solve_id < 2 and solver.batch_size == 1 and live and len(set(live))==len(live),
              "Requires one search per live slot and at most two solves")
        mode = self.mode if solve_id or self.stage=="both" else "neutral"
        current_score = solver._score
        criterion = solver.model.criterion
        decisions, summaries, pending, controls = [], [], [], []
        state, mean, partial, updates = None, None, [], []

        def observe(info):
            original = criterion(info)
            check(not pending, "Duplicate criterion")
            pending.append((info["predicted_emb"][0].detach().cpu().numpy().copy(),
                            info["goal_emb"][0].detach().cpu().numpy().copy()))
            return original

        def propose(info,candidates):
            nonlocal state, mean, partial, updates
            r = len(partial)
            n = 1 if r==3 else 128
            check(candidates.shape == (1,n,5,10) and candidates.dtype == torch.float32, "Unexpected search size")
            raw = candidates[0].detach().cpu().numpy().copy()
            stamp = time.perf_counter_ns()
            if r == 0:
                state = Proposal(mode)
            elif r in (1,2):
                new = state.revise(raw,mean)
                check(np.array_equal(new[:START],raw[:START]),"Changed Gaussian front or reference")
                if mode!="neutral":
                    candidates[0,START:].copy_(torch.as_tensor(new[START:],device=candidates.device))
            elif r==3:
                check(np.array_equal(raw[0],mean), "Final mean was not evaluated as released")
            self.elapsed_ns += time.perf_counter_ns()-stamp
            costs = current_score(info,candidates)
            check(len(pending) == 1, "Missing cost evaluation")
            paths, goal = pending.pop()
            actions = candidates[0].detach().cpu().numpy().copy()
            if partial:
                check(np.array_equal(goal,partial[0][3]), "Goal changed within one search")
            stamp = time.perf_counter_ns()
            if r < 3:
                elite = torch.topk(costs[0],k=16,largest=False).indices
                mean = candidates[0,elite].mean(0).detach().cpu().numpy().copy()
                if r < 2:
                    state.update(actions,paths,goal)
                    updates.append(state.receipt())
                else:
                    # Record elite indices for every one of the three rounds.
                    updates.append({})
                updates[-1].update(elite=elite.tolist(),mean=e1.array_digest(mean))
            self.elapsed_ns += time.perf_counter_ns()-stamp
            partial.append((actions,paths,costs[0].detach().cpu().numpy().copy(),goal,raw))
            if r==3:
                slot = live[len(decisions)]
                actions,paths,values,raw = (np.concatenate([v[k] for v in partial]) for k in (0,1,2,4))
                k = int(values.argmin())
                tag = f"{solve_id}_{slot}"
                for name,data in (("actions",actions), ("paths",paths), ("costs",values),
                                  ("goal",goal), ("raw",raw)):
                    self.arrays[tag+"_"+name] = data
                decisions.append(dict(slot=slot, winner=k, choice=k, actions=e1.array_digest(actions),
                                      paths=e1.array_digest(paths), costs=e1.array_digest(values),
                                      goal=e1.array_digest(goal), nominal_cost=float(values[k]),
                                      chosen_nominal_cost=float(values[k]), selected=e1.array_digest(actions[k])))
                controls.append(actions[k])
                summaries.append(dict(slot=slot, mode=mode, rounds=updates,
                                      first_round={k:e1.array_digest(v[:128]) for k,v in
                                                   (("raw",raw),("paths",paths),("costs",values))},
                                      changed=int(np.any(raw!=actions,axis=(1,2)).sum())))
                state, mean, partial, updates = None, None, [], []
            return costs

        with patch.object(solver, "_score", propose), patch.object(solver.model,"criterion",observe):
            result = solve(*args,**kwargs)
        check(not partial and not pending and len(decisions)==len(live)
              and torch.equal(result["actions"],torch.from_numpy(np.stack(controls)))
              and np.array_equal(result["costs"],[v["nominal_cost"] for v in decisions]),
              "Different searches or selected trajectories")
        self.logs.append(summaries)
        chosen = e1.array_digest(result["actions"])
        self.selection.append({"slots":list(live), "selected":chosen, "original":chosen, "decisions":decisions})
        return result


def compare(base: dict, record: dict) -> None:
    """Check equality up to the specified first intervention, including restored physics."""
    for k in ("task","split","n_eval","train_seed","eval_seed","action_history","physical_gpu_uuid",
              "evaluation_config","manifest_sha256","source","runtime_source","contract","torch","starts",
              "sdpa","checkpoint","environment_seeds"):
        check(record[k]==base[k],"Changed "+k)
    reset.validate(record)
    a,b = base["trace"], record["trace"]
    for k in ("seeds","rule","reset_sha256","restored_sha256","implementation"):
        check(base["paired_reset"][k]==record["paired_reset"][k], "Initial reset changed")
    check(a["module_inputs"][0]==b["module_inputs"][0] and
          a["solver_calls"][0]["inputs"]==b["solver_calls"][0]["inputs"], "Different initial model inputs")
    if record["mode"].startswith("late_") or record["mode"].endswith("_neutral"):
        reset.validate(record,base["paired_reset"])
        check(record["selection"][0]==base["selection"][0] and
              a["first_plan_executed_sha256"]==b["first_plan_executed_sha256"] and
              a["module_inputs"]==b["module_inputs"] and
              [v["inputs"] for v in a["solver_calls"]]==[v["inputs"] for v in b["solver_calls"]],
              "Different first plan or subsequent budget")
    if record["mode"].endswith("_neutral"):
        check(a==b and record["episode_successes"]==base["episode_successes"]
              and record["selection"]==base["selection"],"Neutral hook affected original planner")


def first_round_check(record: dict, neutral: dict) -> None:
    """Match random inputs and scores up to each schedule's first possible change."""
    compare_keys = ("source","train_seed","eval_seed","starts","n_eval")
    check(neutral["mode"] == "late_neutral" and
          all(record[k] == neutral[k] for k in compare_keys) and
          neutral["extension"]["sources"] == record["extension"]["sources"], "Unmatched neutral reference")
    for j in range(len(record["selection"]) if record["mode"].startswith("late_") else 1):
        def prefix(row):
            return [(r["slot"],r["first_round"]) for r in row["extension"]["diagnostics"][j]]
        check(prefix(record)==prefix(neutral), "First 128 candidates or their JEPA predictions differ")


def evaluate(upstream, home: Path, root: Path, panel: str, seed: int, draw: int,
             stage: str, mode: str, gpu: str) -> None:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    count, weights, draws = PANELS[panel]
    check(seed in weights and draw in draws and draw not in e1.CANONICAL_SEEDS, "Development panel only")
    method = label(stage,mode)
    tag = guarded.key("pusht",seed,draw,method)
    ref = root/f"guarded-pusht-{panel}"/(guarded.key("pusht",seed,draw,"baseline")+".json")
    reference = read(ref)
    out = root/f"proposal-pusht-{panel}"
    out.mkdir(exist_ok=True,parents=True)
    dest = out/(tag+".json")
    anchor = out/(guarded.key("pusht",seed,draw,"late_neutral")+".json")
    check(dest == anchor or anchor.exists(), "Run late_neutral before interventions")
    cache = home/"cache/proposal"/out.name/(tag+".npz")
    check(not dest.exists() and not cache.exists(), "Do not overwrite an existing evaluation")
    manifest,reserved = e1.partitions(home,"pusht","pusht_expert_train",count)
    policy = e1.checkpoint(home,"pusht",seed)
    sidecar = home/"cache/upstream"/out.name/(tag+".txt")
    before = sources()
    upstream_hashes = guarded.source_hashes()
    check(reference["source"]==upstream_hashes, "Guarded A implementation changed")
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name="pusht",overrides=[
            "solver=guarded_a",f"seed={draw}",f"policy={policy}",f"cache_dir={home}",
            f"eval.num_eval={count}","eval.protocol=official","eval.inference_mode=guarded_a",
            "++eval.save_video=false","sdpa_backend=math",f"output.filename={sidecar}"])
    OmegaConf.update(cfg,"eval.episode_manifest",str(manifest),force_add=True)
    OmegaConf.update(cfg,"eval.episode_split","test",force_add=True)
    trace,worlds = {},[]
    hook = Intervention(stage,mode)
    history = guarded.history_class(upstream.StatefulActionHistoryPolicy,trace,hook)
    cls = upstream.swm.World

    def world(*args,**kwargs):
        env = cls(*args,**kwargs)
        worlds.append(env)
        return env

    start = time.time_ns()
    try:
        with reset.common_prefix(cls,draw) as receipt, patch.object(upstream,"StatefulActionHistoryPolicy",history), \
                patch.object(upstream.swm,"World",world):
            upstream.run.__wrapped__(cfg)
    finally:
        for env in worlds:
            close_world(env)
    end = time.time_ns()
    data = read(sidecar.with_suffix(".txt.json"))
    timing = data["metrics"]["solver_timing"]
    starts = list(map(list,zip(data["eval_episodes"],data["eval_start_steps"])))
    excluded = {i for pairs in reserved.values() for i,_ in pairs}
    check(len(starts)==count and not any(i in excluded for i,_ in starts), "Reserved draw")
    success = list(map(int,data["metrics"]["episode_successes"]))
    active = sum(len(t["slots"]) for t in trace["solver_calls"])
    check(len(success)==count and timing["candidate_action_sequences_sum"]==384*active
          and timing["candidate_action_steps_sum"]==1920*active
          and timing["final_mean_rescored_sequences_sum"]==active
          and timing["get_cost_calls_sum"]==4*active, "Proposal budget mismatch")
    trace["executed"] = e1.packed_array(np.stack(trace.pop("_executed")))
    config = OmegaConf.to_container(cfg,resolve=True)
    config.pop("output")
    row = dict(task="pusht",split="dev",train_seed=seed,eval_seed=draw,mode=method,n_eval=count,starts=starts,
               episode_successes=success,successes=sum(success),actuator="nominal",rollout_started_ns=start,
               rollout_finished_ns=end,trace=trace,environment_seeds=data["metrics"].get("seeds"),
               manifest_sha256=e1.sha256_file(manifest),evaluation_config=config,contract=data["evaluation_contract"],
               sdpa=data["sdpa"],checkpoint=data["checkpoint_audit"],action_history=data["action_history_protocol"],
               physical_gpu_uuid=gpu,torch=str(torch.__version__),source=upstream_hashes,timing=timing,
               runtime_source=data["runtime_source_sha256"],eval_seconds=data["eval_total_time"],paired_reset=receipt,
               extension={"scope":"development_custom_search_distribution", "sources":before,
                          "reference_sha256":e1.sha256_file(ref),"proposal_work_ns":hook.elapsed_ns,
                          "raw_array_bytes":sum(a.nbytes for a in hook.arrays.values()),"diagnostics":hook.logs},
               selection=hook.selection,cache=str(cache.relative_to(home)),
               array_digests={k:e1.array_digest(v) for k,v in hook.arrays.items()})
    compare(reference,row)
    first_round_check(row, row if dest == anchor else read(anchor))
    check(sources()==before and guarded.source_hashes()==upstream_hashes, "Changed methods while running")
    cache.parent.mkdir(exist_ok=True,parents=True)
    with cache.open("xb") as f:
        np.savez(f,**hook.arrays)
    e1.write_json(dest,row)
    print("RESULT",tag, sum(success),"/",count,active-count,"replanned",flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS,required=True)
    p.add_argument("--home",type=Path,default=e1.DEFAULT_HOME)
    p.add_argument("--stages",nargs="+",choices=STAGES,default=["late","both"])
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--resume",action="store_true")
    a = p.parse_args()
    root,home = a.root.resolve(),a.home.resolve()
    os.environ.update(STABLEWM_HOME=str(home),HF_HUB_OFFLINE="1",SDL_VIDEODRIVER="dummy")
    gpu = e1.bind_gpu()
    upstream = importlib.import_module("eval")
    check(Path(upstream.__file__).resolve()==e1.REFERENCE/"eval.py","Wrong evaluator")
    n,weights,draws = PANELS[a.panel]
    for w in weights:
        for d in draws:
            for s in a.stages:
                for m in a.modes:
                    path = root/f"proposal-pusht-{a.panel}"/(guarded.key("pusht",w,d,label(s,m))+".json")
                    if a.resume and path.is_file():
                        row = read(path)
                        check(row["extension"]["sources"]==sources() and row["source"]==guarded.source_hashes()
                              and (home/row["cache"]).is_file() and row["mode"]==label(s,m),"Stale records")
                        continue
                    evaluate(upstream,home,root,a.panel,w,d,s,m,gpu)
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
