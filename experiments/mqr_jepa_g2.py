"""Second-solve Guarded A proposals on paired first-plan experiences.

Search runs here without access to the simulator. An independent evaluator
applies exactly one selected plan per variant after the entire batch is saved.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_guarded_prefix as prefix
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_guarded_prefix as run
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_proposal as observer
from mqr.jepa import guarded_feedback as learner

HOME = run.HOME
OUTPUT = run.OUTPUT.parent/"pusht-guarded-feedback"
PROTOCOL = ROOT/"analysis/mqr_jepa_g2_protocol.md"
STREAMS = ("original", "repeat")
ARMS = learner.MODES


def design(root: Path, smoke: bool) -> dict:
    paths = (PROTOCOL, Path(__file__), Path(learner.__file__), Path(prefix.__file__),
             ROOT/"analysis/mqr_jepa_g2.py", ROOT/"analysis/mqr_jepa_intact_proposal.py",
             ROOT/"analysis/mqr_jepa_intact_guarded.py", ROOT/"analysis/mqr_jepa_intact_recovery.py",
             ROOT/"analysis/mqr_jepa_intact_outcomes.py", ROOT/"analysis/mqr_jepa_intact_audit.py")
    return dict(reference=e1.sha256_file(root/"verified_prefix.json"), baseline=run.versions(),
                files={str(k.relative_to(ROOT)): e1.sha256_file(k) for k in paths},
                upstream=observer.sources(), streams=list(STREAMS), arms=list(ARMS),
                weights=[3072] if smoke else list(TRAIN), draws=[32171] if smoke else list(run.DRAWS),
                primary="feedback_ring", controls=["plain", "endpoint"], bootstrap=10000, bootstrap_seed=54679)


def tag(weight: int, draw: int, stream: str, method: str) -> str:
    return f"w{weight}-d{draw}-{stream}-{method}"


@dataclass(frozen=True)
class Experience:
    """Legal solver inputs and selected prior trajectories in live-slot order."""

    slots: list[int]
    inputs: dict[str, torch.Tensor]
    first: np.ndarray
    random_state: torch.Tensor


def experience(handle, draw: int, stream: str) -> Experience:
    """Recover only the three solver inputs and preceding JEPA path. No true outcomes."""
    check(stream in STREAMS, "Unexpected random stream")
    slots = handle["live"].tolist()
    a = {key: torch.from_numpy(handle["input_"+key]) for key in ("pixels", "action", "goal")}
    first = handle["first_path"][slots]
    state = torch.from_numpy(handle["generator"])
    if stream == "repeat":
        state = torch.Generator(device="cuda").manual_seed(1000000+draw).get_state()
    check(first.shape == (len(slots), 6, 192) and len(slots) == len(set(slots))
          and a["pixels"].shape == a["goal"].shape == (len(slots), 1, 3, 224, 224)
          and a["action"].shape == (len(slots), 1, 10), "Malformed second solver batch")
    return Experience(slots, a, first, state)


def solve(model, sample: Experience, method: str) -> tuple[dict, dict]:
    """Call the original optimizer once, preserving the original criterion and Gaussian stream."""
    from abcd_solvers import GuardedCEMSolver
    from gymnasium.spaces import Box
    from sdpa_policy import sdpa_kernel_context

    check(method in ARMS, "Unplanned method")
    n = len(sample.slots)
    solver = GuardedCEMSolver(model=model, batch_size=1, num_samples=128, var_scale=.25,
                              n_steps=3, topk=16, device="cuda")
    solver.configure(action_space=Box(-np.inf, np.inf, shape=(n, 2), dtype=np.float32), n_envs=n,
                     config=SimpleNamespace(action_block=5, horizon=5))
    solver.torch_gen.set_state(sample.random_state)
    used = []
    mode = "neutral" if method == "plain" else "ring"
    log = observer.Intervention("both", mode)
    t0 = time.perf_counter_ns()
    memories = ([learner.PathFeedback.write(path, method) for path in sample.first]
                if method in learner.FEEDBACK else [None]*n)
    precompute = time.perf_counter_ns()-t0

    def factory(request):
        check(request == mode and len(used) < n, "Different proposal schedule")
        state = learner.FeedbackProposal(method, memories[len(used)])
        used.append(sample.slots[len(used)])
        return state

    draws, shapes = [], {k: [] for k in ("encoder", "predictor", "intent_actor", "action_encoder")}
    randn = torch.randn

    def normal(*a, **kw):
        noise = randn(*a, **kw)
        if kw.get("generator") is solver.torch_gen:
            check(noise.shape == (1, 128, 5, 10), "Unexpected random draw")
            draws.append(e1.array_digest(noise))
        return noise

    def hook(name):
        def track(module, args):
            shapes[name].append(list(args[0].shape))
        return track

    with ExitStack() as stack:
        stack.enter_context(sdpa_kernel_context("math"))
        stack.enter_context(patch.object(observer, "Proposal", factory))
        stack.enter_context(patch.object(torch, "randn", normal))
        for name in shapes:
            stack.callback(getattr(model, name).register_forward_pre_hook(hook(name)).remove)
        response = log.solve(solver, solver.solve, sample.slots, dict(sample.inputs))
    check(len(draws) == 3*n and used == sample.slots and len(log.selection) == len(log.logs) == 1,
          "Incomplete optimizer pass")
    actions = response["actions"].numpy()
    check(actions.shape == (n, 5, 10) and digest(actions) == log.selection[0]["selected"],
          "Different selected plans")
    timing = solver.timing_summary()
    check(timing["get_cost_calls_sum"] == n*4 and timing["candidate_action_sequences_sum"] == n*384
          and timing["candidate_action_steps_sum"] == n*1920 and timing["final_mean_rescored_sequences_sum"] == n,
          "Different evaluation budget")
    record = dict(method=method, inputs={k: e1.array_digest(v) for k, v in sample.inputs.items()},
                  module_inputs=shapes, draws=draws, selection=log.selection[0], diagnostics=log.logs[0],
                  timing=timing, proposal_ns=log.elapsed_ns, precompute_ns=precompute,
                  history_bytes=sum(m.nbytes for m in memories if m is not None),
                  replay_first_path_bytes=sample.first.nbytes,
                  array_digests={k: digest(a) for k, a in log.arrays.items()})
    return record, log.arrays


def common(ref: dict, row: dict) -> None:
    for k in ("draws", "inputs", "module_inputs", "prefix", "stream", "weight", "draw"):
        check(ref[k] == row[k], "Different paired "+k)
    check(ref["selection"]["slots"] == row["selection"]["slots"] and
          [v["first_round"] for v in ref["diagnostics"]] == [v["first_round"] for v in row["diagnostics"]],
          "Initial random candidates, forecasts or costs changed")


def generate(root: Path, target: Path, selection: str, locked: dict) -> None:
    import stable_worldmodel as swm

    verified = read(root/"verified_prefix.json")
    check(verified["releases"] == run.versions() and verified["source"] == e1.sha256_file(Path(prefix.__file__)),
          "Changed prefix verification")
    for weight in locked["weights"]:
        policy = e1.checkpoint(HOME, "pusht", weight)
        model = swm.wm.utils.load_pretrained(policy).eval().requires_grad_(False).to("cuda")
        for draw in locked["draws"]:
            path = run.cell(root, weight, draw, "baseline")
            fingerprint = e1.sha256_file(path)
            check(verified["checked"][f"{weight}_{draw}"]["baseline"] == fingerprint,
                  "Unverified first search")
            row = read(path)
            check(row["checkpoint"]["sha256"] == e1.sha256_file(HOME/"checkpoints"/policy) and
                  e1.sha256_file(HOME/row["cache"]) == row["cache_sha256"], "Changed model or inputs")
            if len(row["trace"]["solver_calls"]) == 1:
                check(max(row["trace"]["live_steps"]) <= 25 and all(row["episode_successes"]),
                      "Missing second solve")
                print("G2 completed prefix", weight, draw, flush=True)
                continue
            with np.load(HOME/row["cache"], allow_pickle=False) as handle:
                for stream in STREAMS:
                    sample = experience(handle, draw, stream)
                    ref = None
                    for method in ARMS:
                        label = tag(weight, draw, stream, method)
                        dest = target/(label+".json")
                        cache = HOME/"cache/g2"/target.name
                        cache.mkdir(parents=True, exist_ok=True)
                        ticket = target/"requests"/(label+".json")
                        if not ticket.exists():
                            check(not dest.exists(), "Output without request")
                            panel.create(ticket, dict(selection=selection, name=label, prefix=fingerprint,
                                                      issued_ns=time.time_ns()))
                        request = read(ticket)
                        check(request["selection"] == selection and request["name"] == label and
                              request["prefix"] == fingerprint, "Changed request")
                        if dest.exists():
                            current = read(dest)
                            check(current["selection_id"] == selection and current["method"] == method
                                  and current["prefix"] == fingerprint and current["weight"] == weight
                                  and current["draw"] == draw and current["stream"] == stream
                                  and current["cache_sha256"] == e1.sha256_file(HOME/current["cache"]),
                                  "Resume mismatch")
                        else:
                            print("G2", label, flush=True)
                            start = time.time_ns()
                            current, arrays = solve(model, sample, method)
                            call = row["trace"]["solver_calls"][1]
                            check(current["module_inputs"] == row["trace"]["module_inputs"][1]
                                  and current["inputs"] == call["inputs"], "Search history or budget changed")
                            if method == "plain" and stream == "original":
                                check(current["selection"]["selected"] == call["plan_sha256"],
                                      "Unable to reproduce official plan")
                                for slot in sample.slots:
                                    for k in ("actions", "costs", "paths", "goal"):
                                        name = f"{slot}_{k}"
                                        check(digest(arrays["0_"+name]) == row["array_digests"][name],
                                              "Changed nominal replay "+name)
                            pool = cache/f"{label}-{start}.npz"
                            with pool.open("xb") as file:
                                np.savez(file, **arrays)
                            current.update(selection_id=selection, prefix=fingerprint, weight=weight, draw=draw,
                                           stream=stream, started_ns=start, finished_ns=time.time_ns(),
                                           cache=str(pool.relative_to(HOME)), cache_sha256=e1.sha256_file(pool))
                        if ref is None:
                            check(method == "plain", "Missing replay control")
                            ref = current
                        common(ref, current)
                        if not dest.exists():
                            panel.create(dest, current)
                check(design(root, target != OUTPUT) == locked, "Design drift")
        del model
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("smoke", "freeze", "run"))
    p.add_argument("--prefix", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--selection")
    args = p.parse_args()
    smoke = args.command == "smoke"
    if smoke:
        check(args.prefix is not None and args.out is not None and not args.out.exists()
              and all(HOME/"cache" in v.resolve().parents for v in (args.prefix, args.out)),
              "Isolate smoke runs")
    else:
        check(args.prefix is args.out is None, "Unexpected input override")
    target = args.out or OUTPUT
    root = args.prefix or run.OUTPUT
    inputs = design(root, smoke)
    if args.command in ("freeze", "smoke"):
        check(not (target/"design.json").exists() and not list(target.glob("w*-d*-*.json")), "Already started")
        panel.create(target/"design.json", dict(created_ns=time.time_ns(), design=inputs))
        key = e1.sha256_file(target/"design.json")
        print("Design", key, flush=True)
        if not smoke:
            return
    else:
        key = args.selection or ""
    check(panel.selection(target, key)["design"] == inputs, "Wrong G2 selection")
    e1.bind_gpu()
    generate(root, target, key, inputs)


if __name__ == "__main__":
    main()
