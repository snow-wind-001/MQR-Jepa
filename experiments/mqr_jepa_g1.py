"""Run an independent, fixed-budget Guarded A comparison on released PushT starts."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import fcntl
import gc
import importlib
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import EVAL, REVISION, TRAIN, check, read, source_facts
from analysis.mqr_jepa_intact_guarded import same_prefix
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_guarded as guarded
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_proposal as proposal
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_world import close_world

BASE = ROOT / "analysis/results/mqr_jepa_v4/route_a"
OUTPUT = BASE / "g1_guarded_pusht"
ARMS = ("plain", "late_neutral", "both_ring", "first_ring", "late_ring", "both_swap",
        "both_sum", "both_endpoint", "both_coherent", "both_recent")


def specification() -> dict:
    """One separate search experiment. No Direct result participates in selection."""
    return dict(task="pusht", n_eval=100, weights=list(TRAIN), draws=list(EVAL), arms=list(ARMS),
                criterion="paired 50-step success of both_ring minus plain",
                protocol="official", model_release=panel.MODEL_REV, upstream=REVISION,
                reset=reset.RULE, solver="guarded_a", horizon=5, receding=5, block=5, samples=128,
                rounds=3, topk=16, std=.25, rescored=1, batch_size=1,
                conditional_seed=53719, conditional_draws=10000)


def dependencies() -> dict:
    files = (Path(__file__), ROOT/"analysis/mqr_jepa_g1_protocol.md", ROOT/"analysis/mqr_jepa_g1.py",
             ROOT/"experiments/mqr_jepa_intact_panel.py",
             *(ROOT/f"analysis/mqr_jepa_intact_{t}.py" for t in
               ("proposal", "guarded", "recovery", "pusht", "outcomes", "audit")))
    development = {tag: e1.sha256_file(BASE/"e1_development"/f"proposal-pusht-{tag}"/"proposal_replay.json")
                   for tag in ("dev1", "check3", "check4")}
    return dict(versions=panel.sources(), guarded=guarded.source_hashes(), proposal=proposal.sources(),
                scripts={str(f.relative_to(ROOT)): e1.sha256_file(f) for f in files},
                development=development)


def check_reference() -> None:
    revision = subprocess.check_output(["git", "-C", str(e1.REFERENCE), "rev-parse", "HEAD"], text=True)
    check(revision.strip() == REVISION, "Wrong upstream revision")
    subprocess.run(["git", "-C", str(e1.REFERENCE), "diff", "--quiet", "HEAD", "--"], check=True)


def frozen(expected: str) -> dict:
    lock = panel.selection(OUTPUT, expected)
    check_reference()
    check(lock["design"] == specification() and lock["runtime"] == panel.environment()
          and lock["code"] == dependencies(), "G1 configuration changed")
    return lock


def schedule(arm: str, index: int) -> str:
    """Map the arm and zero-based solve index to one unchanged learner."""
    check(arm in ARMS[1:] and index in (0, 1), "Unknown schedule")
    stage, mode = arm.split("_")
    if (stage == "first" and index == 1) or (stage == "late" and index == 0):
        return "neutral"
    return mode


class Scheduled(proposal.Intervention):
    """Allow the first-search-only intervention while preserving both optimizers."""

    def __init__(self, arm: str):
        super().__init__("both", schedule(arm, 0))
        self.arm = arm

    def solve(self, solver, solve, live: list[int], *args, **kwargs) -> dict:
        self.mode = schedule(self.arm, len(self.selection))
        return super().solve(solver, solve, live, *args, **kwargs)


def tag(weight: int, draw: int, arm: str) -> str:
    return f"pusht-s{weight}-e{draw}-{arm}"


def pair_check(plain: dict, other: dict, neutral: dict | None, both: dict | None) -> None:
    """Require equal starts, restored physics, initial solves, and matched random prefixes."""
    check(plain["mode"] == "plain" and other["mode"] in ARMS[1:], "Wrong arm pair")
    for key in ("train_seed", "eval_seed", "starts", "physical_gpu_uuid", "evaluation_config",
                "checkpoint", "source", "contract", "selection_sha256", "action_history",
                "n_eval", "split", "runtime_source", "environment_seeds", "sdpa", "torch"):
        check(plain[key] == other[key], "Unequal input " + key)
    reset.validate(plain)
    reset.validate(other)
    for key in ("seeds", "reset_sha256", "restored_sha256"):
        check(plain["paired_reset"][key] == other["paired_reset"][key], "Different initial physics")
    a, b = plain["trace"], other["trace"]
    check(a["solver_calls"][0]["inputs"] == b["solver_calls"][0]["inputs"]
          and a["module_inputs"][0] == b["module_inputs"][0], "Different initial observation or work")
    if other["mode"] == "late_neutral":
        check(a == b and plain["episode_successes"] == other["episode_successes"]
              and plain["paired_reset"] == other["paired_reset"], "Logger affected control")
        return
    check(neutral is not None, "No neutral reference")
    proposal.first_round_check(other, neutral)
    if other["mode"] in ("first_ring", "late_ring"):
        ref = both if other["mode"] == "first_ring" else neutral
        check(ref is not None and ref["mode"] == ("both_ring" if other["mode"] == "first_ring"
                                                  else "late_neutral"), "Wrong paired strategy")
        same_prefix(ref, other)
        check(ref["selection"][0] == other["selection"][0], "First search differs")
        def first_round(row):
            return [[(r["slot"], r["first_round"]) for r in solve]
                    for solve in row["extension"]["diagnostics"]]
        check(first_round(ref) == first_round(other), "Different noise at second decision")


def execute(upstream, home: Path, folder: Path, key: tuple, selection: str, facts: dict,
            trial_id: str) -> None:
    """One real evaluation. The policy sees exactly the inputs passed by eval.run."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    weight, draw, arm = key
    smoke = selection == "smoke"
    check((weight, draw) in ([(3072, 32171)] if smoke else product(TRAIN, EVAL))
          and arm in ARMS and (folder == OUTPUT) != smoke, "Split mismatch")
    name = tag(*key)
    dest = folder / (name + ".json")
    check(not dest.exists(), "Refusing to replace a run")
    sidecar = home/"cache/upstream"/folder.name/(trial_id+".txt")
    cache = home/"cache/g1"/folder.name/(trial_id+".npz")
    raw_log = sidecar.with_suffix(".stdout")
    sidecar.parent.mkdir(exist_ok=True, parents=True)
    check(not sidecar.with_suffix(".txt.json").exists() and not cache.exists()
          and trial_id.startswith(name+"-"), "Repeated attempt")
    count = 12 if smoke else 100
    policy = e1.checkpoint(home, "pusht", weight)
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name="pusht", overrides=[
            "solver=guarded_a", f"seed={draw}", f"policy={policy}", f"cache_dir={home}",
            f"eval.num_eval={count}", "eval.protocol=official", "eval.inference_mode=guarded_a",
            "++eval.save_video=false", "sdpa_backend=math", f"output.filename={sidecar}"])
    if smoke:
        path, _ = e1.partitions(home, "pusht", "pusht_expert_train", count)
        OmegaConf.update(cfg, "eval.episode_manifest", str(path), force_add=True)
        OmegaConf.update(cfg, "eval.episode_split", "test", force_add=True)
    else:
        check(not cfg.eval.get("episode_manifest"), "No custom official manifest allowed")
    trace, worlds = {}, []
    hook = None if arm == "plain" else Scheduled(arm)
    history = guarded.history_class(upstream.StatefulActionHistoryPolicy, trace, hook)
    cls = upstream.swm.World

    def world(*args, **kwargs):
        env = cls(*args, **kwargs)
        worlds.append(env)
        return env

    before = time.time_ns()
    try:
        with raw_log.open("x") as stream, redirect_stdout(stream), reset.common_prefix(cls, draw) as receipt, patch.object(
                upstream, "StatefulActionHistoryPolicy", history), patch.object(upstream.swm, "World", world):
            upstream.run.__wrapped__(cfg)
    finally:
        for env in worlds:
            close_world(env)
    after = time.time_ns()
    side = sidecar.with_suffix(".txt.json")
    data = read(side)
    metrics = data["metrics"]
    starts = list(map(list, zip(data["eval_episodes"], data["eval_start_steps"], strict=True)))
    successes = list(map(int, metrics["episode_successes"]))
    check(starts == facts["starts"] and len(successes) == count
          and np.isclose(sum(successes)*100/count, metrics["success_rate"]), "Input or score mismatch")
    trace["executed"] = e1.packed_array(np.stack(trace.pop("_executed")))
    config = OmegaConf.to_container(cfg, resolve=True)
    config.pop("output")
    row = dict(task="pusht", mode=arm, split="dev" if smoke else "official", train_seed=weight,
               eval_seed=draw, n_eval=count, starts=starts, episode_successes=successes,
               successes=sum(successes), trace=trace, selection_sha256=selection, paired_reset=receipt,
               attempt_id=trial_id, stdout_sha256=e1.sha256_file(raw_log),
               source=guarded.source_hashes(), runtime_source=data["runtime_source_sha256"],
               evaluation_config=config, contract=data["evaluation_contract"], sdpa=data["sdpa"],
               environment_seeds=metrics.get("seeds"), manifest_sha256=facts["manifest_sha256"],
               checkpoint=data["checkpoint_audit"], action_history=data["action_history_protocol"],
               physical_gpu_uuid=panel.environment()["gpu"], torch=str(torch.__version__),
               timing=metrics["solver_timing"], actuator="nominal", rollout_started_ns=before,
               rollout_finished_ns=after, upstream=str(side.relative_to(home)),
               upstream_sha256=e1.sha256_file(side))
    if hook is not None:
        row.update(selection=hook.selection, cache=str(cache.relative_to(home)),
                   array_digests={k: e1.array_digest(a) for k, a in hook.arrays.items()},
                   extension=dict(sources=proposal.sources(), diagnostics=hook.logs,
                                  proposal_work_ns=hook.elapsed_ns))
        def prior(label):
            path = folder/(tag(weight, draw, label)+".json")
            return read(path) if path.exists() else None
        pair_check(prior("plain"), row, prior("late_neutral"), prior("both_ring"))
        cache.parent.mkdir(exist_ok=True, parents=True)
        with cache.open("xb") as handle:
            np.savez(handle, **hook.arrays)
        row["cache_sha256"] = e1.sha256_file(cache)
    else:
        reset.validate(row)
    from analysis.mqr_jepa_g1 import validate
    validate(row, facts, home)
    if not smoke:
        frozen(selection)
    e1.write_json(dest, row)


def cells(smoke: bool) -> list[tuple]:
    return list(product((3072,) if smoke else TRAIN, (32171,) if smoke else EVAL, ARMS))


def run(folder: Path, selection: str, home: Path) -> None:
    smoke = selection == "smoke"
    if not smoke:
        frozen(selection)
        panel.verify_assets(home, ["pusht"])
    else:
        e1.partitions(home, "pusht", "pusht_expert_train", 12)
    facts = source_facts(home, "pusht", "dev" if smoke else "official",
                         12 if smoke else 100, [32171] if smoke else EVAL)
    e1.bind_gpu()
    upstream = importlib.import_module("eval")
    check(Path(upstream.__file__).resolve() == e1.REFERENCE/"eval.py", "Wrong evaluator")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in cells(smoke):
            path = folder/(tag(*key)+".json")
            if path.exists():
                row = read(path)
                from analysis.mqr_jepa_g1 import check_attempts, validate
                check(row["selection_sha256"] == selection
                      and (row["train_seed"], row["eval_seed"], row["mode"]) == key
                      and ("cache" not in row or e1.sha256_file(home/row["cache"]) == row["cache_sha256"]),
                      "Different prior run")
                check_attempts(folder, home, row)
                validate(row, facts[key[1]], home)
                continue
            print("G1 starting", *key, flush=True)
            stamp = time.time_ns()
            trial_id = f"{tag(*key)}-{stamp}"
            panel.create(folder/"requests"/(trial_id+".json"),
                         dict(key=key, selection=selection, issued_ns=stamp, attempt_id=trial_id))
            execute(upstream, home, folder, key, selection, facts[key[1]], trial_id)
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "freeze", "run"))
    parser.add_argument("--selection")
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    home = e1.DEFAULT_HOME
    os.environ.update(STABLEWM_HOME=str(home), HF_HUB_OFFLINE="1", SDL_VIDEODRIVER="dummy")
    if args.command == "smoke":
        check(args.scratch is not None and not args.selection
              and args.scratch.resolve() != OUTPUT, "Choose a separate smoke directory")
        run(args.scratch.resolve(), "smoke", home)
    elif args.command == "freeze":
        check_reference()
        check(not args.selection and not args.scratch and not list(OUTPUT.glob("pusht-*.json")),
              "Freeze only before the first score")
        panel.verify_assets(home, ["pusht"])
        panel.create(OUTPUT/"design.json", dict(design=specification(), code=dependencies(),
                                               runtime=panel.environment(), created_ns=time.time_ns()))
        print(e1.sha256_file(OUTPUT/"design.json"))
    else:
        check(not args.scratch and args.selection is not None and len(args.selection) == 64,
              "Provide the original selection digest")
        run(OUTPUT, args.selection, home)


if __name__ == "__main__":
    main()
