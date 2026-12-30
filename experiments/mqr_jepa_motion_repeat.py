"""Repeat all 17 PushT motion-memory policies with fixed official and supplemental origins."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_motion_control as motion
from experiments import mqr_jepa_staged_clear as selective

fit, sha, clips = motion.fit, motion.sha, motion.clips
panel, world, old = selective.panel, selective.world, selective.old.old
FORECAST, PRIMARY, ARMS = motion.forecast, motion.PRIMARY, motion.ARMS
UPSTREAM = ("frozen", "ring", "gru", "instant", "plain_ring", "ring_reset", "ring_swap")
OUT, CACHE = motion.OUT/"repeat", motion.CACHE/"repeat"


def design() -> dict:
    roots = (Path(__file__), Path(selective.__file__), Path(world.__file__), Path(old.__file__),
             Path(motion.__file__), Path(motion.intact_motion.__file__),
             ROOT/"analysis/mqr_jepa_motion_repeat.py", ROOT/"analysis/mqr_jepa_motion_control.py",
             ROOT/"analysis/mqr_jepa_contact_repeat.py", ROOT/"analysis/mqr_jepa_predictor_confirmation.py",
             ROOT/"analysis/mqr_jepa_predictor_control.py", ROOT/"test_mqr_jepa_motion_repeat.py",
             ROOT/"analysis/mqr_jepa_motion_repeat_protocol.md", ROOT/"analysis/mqr_jepa_motion_control_results.md",
             motion.OUT/"receipts.json", motion.OUT/"outcomes.json",
             *(old.prior.directory(k)/"receipts.json" for k in old.PARENTS))
    prior = read(motion.OUT/"receipts.json")
    config = read(motion.OUT/"design.json")
    scores = read(motion.OUT/"outcomes.json")
    windows = read(clips.OUT/"clips.json")["windows"]
    check(prior["design"] == sha(motion.OUT/"design.json") == scores["design"]
          and scores["source"] == sha(motion.OUT/"receipts.json")
          and config == motion.design(panel.environment()["gpu"], motion.frames.groups(), windows)
          and scores["positive_both"]["frozen"] and len(ARMS) == 17,
          "Unconfirmed developer evidence")
    roots_by_group = {}
    assigned = {e for e, _ in windows}
    for name in old.PARENTS:
        spec, _ = old.audited(name)
        ids = {e for item in spec["inputs"].values() for e, _ in item["starts"]}
        check(not assigned.intersection(ids), "Source in common with local training or previous panel")
        assigned.update(ids)
        roots_by_group[name] = spec["origins"]
    current = {str(f.relative_to(ROOT)): sha(f) for f in roots}
    check(all(config["code"].get(k, v) == v for k, v in current.items()), "Changed paired control code")
    return dict(code={**config["code"], **current},
                groups=roots_by_group, methods=list(ARMS), primary=PRIMARY, world=list(UPSTREAM),
                parents=old.PARENTS, comparisons=list(motion.COMPARISONS))


def bind(selection: str) -> None:
    config = panel.selection(OUT, selection)
    check(config["design"] == design() and config["runtime"] == panel.environment()
          and config["code"] == panel.sources(), "Changed input or source")


@dataclass(frozen=True)
class Batch:
    spec: dict
    original: dict
    weight: int
    draw: int
    model: torch.nn.Module
    readers: dict
    processor: object

    @property
    def key(self) -> str:
        return self.spec["group"] + "/" + old.name(self.weight, self.draw)

    @property
    def fact(self) -> dict:
        return self.spec["inputs"][str(self.draw)]

    @property
    def root(self) -> Path:
        return CACHE/"pilot" if self.spec["group"] == "pilot" else OUT

    @property
    def record(self) -> Path:
        return self.root/(self.key+".json")

    def cache(self, name: str) -> Path:
        return CACHE/"native"/self.key/(name+".npz")

    def upstream(self, name: str) -> Path:
        return self.root/"world"/(self.key+"-"+name+".json")


def batches(selection: str, pilot: bool, world_only: bool):
    import cv2

    cv2.setNumThreads(1)
    gpu = motion.e1.bind_gpu()
    if not pilot:
        bind(selection)
    training = FORECAST.trained(gpu)
    inventory = read(fit.tokens.OUT)
    _, processor = fit.tokens.preprocess()
    count = 0
    for group in (("pilot",) if pilot else ("published",) if world_only else tuple(old.PARENTS)):
        spec, book = old.development() if pilot else old.audited(group)
        for w in spec["weights"]:
            info = inventory["weights"][str(w)]
            check(info["weights"] == spec["checkpoints"][str(w)] == training["weights"][str(w)]["upstream"],
                  "Changed upstream network")
            model, readers = fit.checkpoint(w, info), FORECAST.nets(w, training)
            before = [fit.hashes(m) for m in (model, *readers.values())]
            for d in spec["draws"]:
                yield Batch(spec, book[old.name(w, d)], w, d, model, readers, processor)
                count += 1
            check(before == [fit.hashes(m) for m in (model, *readers.values())], "Learning during control")
            del model, readers
            gc.collect()
            torch.cuda.empty_cache()
    if not pilot:
        bind(selection)
    check(count == (1 if pilot else 9 if world_only else 81), "Incomplete submission")


def direct(b: Batch, calls: list, result: dict) -> None:
    if b.spec["group"] == "pilot":
        motion.physical.check_baseline(b.original["reference"], dict(calls=calls), result)
        return
    record = b.original["arms"]["frozen"]
    check({k: digest(a) for k, a in result.items()} == record["arrays"] and
          calls == record["receipt"]["calls"], "Different archived Direct")
    if b.spec["group"] == "published":
        reference = read(old.prior.E1/old.prior.public_name(b.weight, b.draw))
        motion.physical.check_baseline(reference, dict(calls=calls), result)


def native(b: Batch, archive, pool, verify: bool) -> dict:
    starts = b.fact["starts"]
    src = motion.camera.inputs(selective.selected(archive, starts), starts)
    stats = np.asarray(b.original["scale"])
    scaler = old.scaler(b.fact, b.original)
    check(digest(src[-1]) == b.fact["initial_history_sha256"] and
          digest(stats) == b.fact["action_statistics_sha256"], "Changed previous actions")
    arrays, reports = {}, {}
    for name in ARMS:
        spec = FORECAST.VARIANTS[name]
        def solve(x, goal, past):
            return motion.solve(b.model, b.readers[spec.trained], spec, b.processor, scaler, x, goal, past)
        receipt, value = motion.physical.fork(solve, src, b.draw, stats, pool)
        if name == "frozen":
            direct(b, receipt["calls"], value)
        arrays[name] = value
        reports[name] = dict(receipt=receipt, arrays=fit.retain(b.cache(name), value, verify))
        motion.validate(name, value, receipt, arrays, reports)
    result = dict(arms=reports, scale=stats.tolist(), origins=starts)
    if b.spec["group"] == "pilot":
        existing = read(motion.OUT/"receipts.json")["cells"]["dev-pusht-"+old.name(b.weight, b.draw)]
        check(existing == result, "Pilot differed from old trajectories")
    return result


def policy_class(upstream, trace: dict, nets: dict, arm: str):
    check(arm in UPSTREAM, "Unknown World arm")
    base = motion.e1.instrumented_history(upstream, None, trace)

    class Policy(base):
        def __init__(self, policy, history):
            super().__init__(policy, history)
            if arm == "frozen":
                return
            model = policy.solver.model
            owner = self
            spec = FORECAST.VARIANTS[arm]
            trace["path"] = []

            class Adapter:
                def __getattr__(self, name):
                    return getattr(model, name)

                def get_action(self, info, horizon=1, prefix_actions=None):
                    check(horizon == 5 and prefix_actions is None and owner.t in (0, 25)
                          and owner.t == 25*len(trace["path"]), "Wrong planning schedule")
                    inputs = {k: info[k] for k in ("pixels", "goal", "action")}
                    result = motion.intact_motion.direct_plan(model, nets[spec.trained], inputs,
                                                              method=spec.intervention)
                    value = torch.cat((result.start[:, None], result.goal[:, None], result.prediction), 1)
                    trace["path"].append(motion.e1.array_digest(value))
                    return result.actions

            policy.solver.model = Adapter()
    return Policy


def compare_direct(record: dict, reference: dict) -> None:
    """Verify the unwrapped Direct trajectory, including a possible second solve."""
    trace,old_trace = record["trace"],reference["trace"]
    keys = ("initial_history_sha256","action_statistics_sha256","module_inputs","solver_calls",
            "first_plan_executed_sha256","live_steps","all_actions_sha256")
    check(record["arm"]=="frozen" and "revision" not in trace and "path" not in trace
          and record["paired_reset"]==reference["paired_reset"] and record["starts"]==reference["starts"]
          and record["success"]==reference["episode_successes"] and all(trace[k]==old_trace[k] for k in keys),
          "Changed frozen Direct trajectory")
    stops = np.asarray(trace["live_steps"])
    calls = trace["solver_calls"]
    check(len(calls)==1+int(bool((stops>25).any())) and all(
          call["step"]==25*i and call["slots"]==np.flatnonzero(stops>25*i).tolist()
          for i,call in enumerate(calls)), "Invalid frozen decision slots")


def compare_world(b: Batch, arm: str, record: dict, case: dict) -> None:
    world.reset.validate(record)
    signed = case["arms"][arm]
    trace = record["trace"]
    stops = np.asarray(trace["live_steps"], dtype=np.int64)
    check(record["arm"] == arm and record["weight"] == b.weight and record["eval_seed"] == b.draw
          and record["starts"] == case["origins"] == b.fact["starts"]
          and record["model"] == b.spec["checkpoints"][str(b.weight)]
          and record["issued"] == signed["arrays"]["sent"]
          and digest(stops) == signed["arrays"]["stops"]
          and digest(np.asarray(record["success"], bool)) == signed["arrays"]["success"]
          and all(trace[k] == b.fact[k] for k in ("initial_history_sha256", "action_statistics_sha256")),
          "Changed World basis, commands or hits")
    calls = signed["receipt"]["calls"]
    for i, (a, c, logs) in enumerate(zip(trace["solver_calls"], calls, trace["module_inputs"], strict=True)):
        check(a["slots"] == np.flatnonzero(stops > i*25).tolist() and a["step"] == i*25
              and a["inputs"] == c["inputs"] and a["plan_sha256"] == c["plan"]
              and logs == {k: [x[0] for x in rows] for k, rows in c["calls"].items()}, "Wrong World plan")
    if arm != "frozen":
        check(trace["path"] == [x["latent"] for x in calls], "Changed activation paths")
    else:
        ref = b.original["reference"] if b.spec["group"] == "pilot" else read(
            old.prior.E1 / old.prior.public_name(b.weight, b.draw))
        compare_direct(record, ref)


def upstream(b: Batch, archive, arm: str) -> dict:
    import eval as evaluator

    def dataset(name, *, keys_to_cache, cache_dir):
        check(name == "pusht_expert_train" and not keys_to_cache and Path(cache_dir) == clips.HOME,
              "Unexpected archive")
        return selective.WorldRows(archive, b.fact["starts"])

    with patch.object(evaluator.swm.data, "HDF5Dataset", dataset), patch.object(world, "policy_class", policy_class):
        return world.evaluate(evaluator, b.model, b.readers, b.weight, b.draw, arm, b.spec, b.original)


def submission(root: Path, phase: str, selection: str, pilot: bool) -> dict:
    path = root/(phase+".json")
    record = read(path)
    check(record["selection"] == selection and (pilot or read(root/(phase+".verified.json")) ==
          dict(record=sha(path))), "Incomplete phase or unknown selection")
    return record["files"]


@torch.inference_mode()
def collect(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    pilot, verify, live = args.pilot, args.verify, args.phase == "world"
    root = CACHE/"pilot" if pilot else OUT
    previous = submission(root, "native", args.selection, pilot) if live else None
    files = {}
    with h5py.File(clips.SOURCE, "r", swmr=True) as f, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for b in batches(args.selection, pilot, live):
            if live:
                check(previous[b.key] == sha(b.record), "Altered native plan")
                case = read(b.record)
                for arm in UPSTREAM:
                    record = upstream(b, f, arm)
                    compare_world(b, arm, record, case)
                    clips.save(b.upstream(arm), record, verify)
                    files[b.key+"/"+arm] = sha(b.upstream(arm))
                    gc.collect()
            else:
                clips.save(b.record, native(b, f, pool, verify), verify)
                files[b.key] = sha(b.record)
            print("Submitted motion repeat", args.phase, b.key, flush=True)
            del b
    path = root/(args.phase+".json")
    clips.save(path, dict(selection=args.selection, files=files), verify)
    if verify:
        clips.save(root/(args.phase+".verified.json"), dict(record=sha(path)), False)
    print("Verified repeated motion", args.phase, len(files), flush=True)


def options(audit: bool = False):
    cli = argparse.ArgumentParser(description=__doc__)
    if not audit:
        cli.add_argument("phase", choices=("freeze", "native", "world"))
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--selection", default="")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    check(1 <= args.workers <= 8 and not (args.pilot and args.selection), "Invalid run")
    return args


if __name__ == "__main__":
    args = options()
    if args.phase == "freeze":
        panel.make_lock(OUT, design(), "Repeat the fixed motion predictor after two positive development nets.")
        print(sha(OUT/"design.json"))
    else:
        collect(args)
