"""Run the two declared PushT policies through the released World and Direct solver."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, check_cell, read
from experiments import mqr_jepa_intact_reset as reset
from experiments import mqr_jepa_predictor_confirmation as study
from mqr.jepa import intact_ring
from mqr.jepa.intact_predictor import direct_plan

e1, fit, panel = study.e1, study.fit, study.panel
HOME = study.HOME
PRIMARY = study.PRIMARY


@dataclass(frozen=True)
class FrozenIncrement:
    """The predictor increment is enabled. There is no deployment-time parameter update."""
    mode: str = PRIMARY
    predictor_scale: float = 1.
    gain: float = 0.  # Cross-plan update gain in the generic E1 audit.


def wrap(instrument, weight: int):
    """Keep the official solver, queue, action history, and original parameter objects."""
    def factory(upstream, config, trace):
        check(config == FrozenIncrement(), "Unexpected predictor mode")
        base = instrument(upstream,None,trace)

        class Policy(base):
            def __init__(self, policy, initial_history):
                super().__init__(policy,initial_history)
                model = policy.solver.model
                path = study.clips.OUT/"fit"/f"{weight}-{PRIMARY}.json"
                net = fit.restore(weight, PRIMARY, read(path))
                params = fit.hashes(net)
                trace["plans"] = []
                trace["increment"] = params
                owner = self

                class Predictor:
                    def __init__(self):
                        self.last = None

                    def __getattr__(self, field):
                        return getattr(model,field)

                    @torch.inference_mode()
                    def get_action(self, info, horizon=1, prefix_actions=None):
                        inputs = {k:info[k] for k in ("pixels","goal","action")}
                        slots = list(owner.live)
                        check(len(trace["plans"]) < 2 and owner.t == 25*len(trace["plans"])
                              and prefix_actions is None and horizon == 5 and slots, "Unregistered solve")
                        difference = 0.
                        if self.last is not None:
                            u = inputs["action"][:,0].detach().cpu().numpy()
                            difference = float(np.max(abs(u-self.last[slots])))
                            check(difference <= 1.e-4, "Missing actual command history")
                        else:
                            check(slots == list(range(len(initial_history))), "Incomplete initial batch")
                        result = direct_plan(model,net,inputs)
                        path = torch.cat((result.start[:,None],result.goal[:,None],result.prediction),1)
                        if self.last is None:
                            self.last = result.actions[:, -1].cpu().numpy().copy()
                        check(params == fit.hashes(net), "Changed predictor weights during deployment")
                        trace["plans"].append(dict(batch=len(slots),slots=slots,forward_calls=5,
                                                   online_updates=0,nonzero_updates=0,
                                                   max_previous_action_error=difference,
                                                   prediction=e1.array_digest(path)))
                        return result.actions

                policy.solver.model = Predictor()

        return Policy
    return factory


def filename(spec: dict, w: int, draw: int, arm: str) -> str:
    split = "dev" if spec["group"] == "pilot" else "official"
    return f"{split}-pusht-s{w}-e{draw}-{arm}.json"


def validate(folder: Path, spec: dict, lock: str, w: int, draw: int, arm: str) -> dict:
    name = filename(spec,w,draw,arm)
    panel.bind_cell(folder,name,lock)
    record = read(folder/name)
    check_cell(record)
    reset.validate(record)
    fact = spec["inputs"][str(draw)]
    trace = record["trace"]
    original = HOME/"cache/upstream"/folder.name/name.replace(".json",".txt.json")
    check(w in spec["weights"] and draw in spec["draws"] and arm in spec["world"]
          and (record["train_seed"],record["eval_seed"],record["mode"],record["task"]) == (w,draw,arm,"pusht")
          and record["selection"] == lock and record["adapter"] == (None if arm == "direct" else asdict(FrozenIncrement()))
          and record["starts"] == fact["starts"] and record["n_eval"] == spec["n"]
          and record["actuator"] == "nominal" and record["manifest_sha256"] == fact["manifest_sha256"]
          and spec["runtime"] == dict(gpu=record["physical_gpu_uuid"],render=record["render_environment"])
          and spec["checkpoints"][str(w)] == record["checkpoint"]["sha256"]
          and all(trace[k] == fact[k] for k in ("initial_history_sha256","action_statistics_sha256"))
          and record["raw"] == e1.sha256_file(original)
          and record["episode_successes"] == read(original)["metrics"]["episode_successes"],
          "Incorrect World source, configuration or decision")
    if arm == "direct":
        if spec["group"] == "published":
            old = read(study.E1/name)
            check(old["starts"] == record["starts"] and old["episode_successes"] == record["episode_successes"]
                  and old["paired_reset"] == record["paired_reset"] and old["checkpoint"] == record["checkpoint"]
                  and all(old["trace"][k] == trace[k] for k in ("solver_calls","live_steps","all_actions_sha256",
                                                                "module_inputs")), "Original E1 not reproduced")
        return record
    base = read(folder/filename(spec,w,draw,"direct"))
    status = read(study.clips.OUT/"fit"/f"{w}-{PRIMARY}.json")
    check(trace["increment"] == status["final"] and all(base[k] == record[k] for k in
          ("sdpa","checkpoint","simulation_workers","starts","versions","evaluation_config","action_history"))
          and all(record["paired_reset"][k] == base["paired_reset"][k]
                  for k in ("reset_sha256","restored_sha256","seeds"))
          and record["paired_reset"]["physical_prefix"][:5] == base["paired_reset"]["physical_prefix"][:5]
          and trace["solver_calls"][0]["inputs"] == base["trace"]["solver_calls"][0]["inputs"],
          "Unpaired initial conditions")
    return record


def run(folder: Path, group: str, lock: str) -> None:
    check(group in ("pilot","published"), "Only registered World runs")
    spec = study.bind(folder,group,lock)
    original = e1.run_cell
    def dispatch(evaluator,args,kind,w,draw,mode,policy,manifest,pairs,gpu):
        check(args.out == folder and kind == "pusht" and w in spec["weights"]
              and draw in spec["draws"] and mode in spec["world"], "Unknown World run")
        name = filename(spec,w,draw,mode)
        if (folder/name).exists():
            return validate(folder,spec,lock,w,draw,mode)
        panel.bind_cell(folder,name,lock,before=True)
        print("World predictor",group,w,draw,mode,flush=True)
        raw = HOME/"cache/upstream"/folder.name/name.replace(".json",".txt.json")
        check(not raw.exists(), "Unexpected upstream data")
        output = HOME/"log"/(folder.name+"-"+name+f"-{time.time_ns()}.txt")
        def config(**kwargs):
            check(kwargs["mode"] == PRIMARY, "Changed policy")
            return FrozenIncrement()
        def save(path,record):
            check(path == folder/name and spec["code"] == study.versions(), "Unregistered code or cell")
            record.update(paired_reset=dict(receipt),selection=lock,raw=e1.sha256_file(raw))
            reset.validate(record)
            panel.create(path,record)
        history = e1.instrumented_history if mode == "direct" else wrap(e1.instrumented_history,w)
        with reset.common_prefix(evaluator.swm.World,draw) as receipt, \
                patch.object(e1,"write_json",save),patch.object(e1,"instrumented_history",history), \
                patch.object(intact_ring,"RingConfig",config),output.open("x") as log,redirect_stdout(log):
            original(evaluator,args,kind,w,draw,mode,policy,manifest,pairs,gpu)
        return validate(folder,spec,lock,w,draw,mode)
    split = "official" if group == "published" else "dev"
    argv = [__file__,"--tasks","pusht","--split",split,"--out",str(folder),"--n-dev",str(spec["n"]),
            "--gain","0","--train-seeds",*map(str,spec["weights"]),"--eval-seeds",*map(str,spec["draws"]),
            "--modes",*spec["world"]]
    with patch.object(e1,"MODES",(*e1.MODES,PRIMARY)),patch.object(e1,"run_cell",dispatch),patch.object(sys,"argv",argv):
        e1.main()
    check(spec == study.bind(folder,group,lock), "Changed experiment")
    print("Completed predictor World",group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=("published","pilot"))
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--selection",required=True)
    args = parser.parse_args()
    run(study.directory(args.group,args.pilot),args.group,args.selection)
