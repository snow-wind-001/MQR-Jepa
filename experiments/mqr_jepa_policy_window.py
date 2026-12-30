"""Execute the complete Direct x action-ring cross at the fifth block of the first plan."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_imagined_control as actor
from experiments import mqr_jepa_imagined_measure as diagnostic
from experiments import mqr_jepa_development_scale as cached
from mqr.jepa import policy_window as gate

physical, learned, e1, fit = actor.physical, actor.learned, actor.e1, actor.fit
OUT = actor.diag.BASE/"window"
CACHE = actor.diag.CACHE/"window"
PROTOCOL = ROOT/"analysis/mqr_jepa_policy_window_protocol.md"
ANCHORS = {"DD":"frozen", "RR":actor.FIRST}


@contextmanager
def diagnostic_precision():
    """Match the historical fixed-horizon study without changing the live solver."""
    before = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = before


def design(gpu: str) -> dict:
    files = (PROTOCOL, Path(__file__), Path(gate.__file__), Path(actor.__file__), Path(diagnostic.__file__),
             ROOT/"analysis/mqr_jepa_policy_window.py", ROOT/"test_mqr_jepa_policy_window.py",
             actor.OUT/"outcomes.json", actor.OUT/"receipts.json", diagnostic.OUT, actor.diag.OUT)
    return dict(gpu=gpu, code={**actor.diag.codes(), **cached.provenance(),
                              **{str(p.relative_to(ROOT)):e1.sha256_file(p) for p in files}},
                primary=["RR", "RD"], windows=list(gate.ALL), weights=list(TRAIN),
                diagnostic_seed=diagnostic.SEED, bootstrap_seed=38177,
                diagnostic_cudnn_tf32=False, live_cudnn_tf32=torch.backends.cudnn.allow_tf32)


def prefixes(a: dict, b: dict) -> None:
    """Compare commands, actual states and first hits before the fifth block can act."""
    check(all(np.array_equal(a[k][:, :4], b[k][:, :4]) for k in ("first", "first_delta"))
          and np.array_equal(a["sent"][:, :20], b["sent"][:, :20])
          and np.array_equal(a["prefix"][:22], b["prefix"][:22])
          and np.array_equal(a["stops"] <= 20, b["stops"] <= 20)
          and np.array_equal(a["stops"].clip(max=20), b["stops"].clip(max=20)),
          "Fifth-block intervention has an early effect")


def cell(model, policy, processor, scaler, pool, archive, key: str, meta: dict,
         previous: dict, pilot: bool, verify: bool) -> dict:
    base = physical.baseline(key, meta)
    source = physical.camera.inputs(archive, base["starts"])
    stats = np.stack([scaler.mean_, scaler.scale_])
    check(base["starts"] == previous["origins"] and np.array_equal(stats, previous["scale"])
          and digest(source[-1]) == base["trace"]["initial_history_sha256"], "Wrong prefix conditions")
    methods, collected = {}, {}
    for label in gate.ALL:
        net = gate.WindowPolicy(policy, label)
        # The shared FIRST setting turns the entire second solve off.
        solver = actor.Solver(model, {actor.PRIMARY:net}, actor.FIRST, processor, scaler)
        receipt, values = physical.fork(solver, source, meta["draw"], stats, pool)
        values["first_delta"] = solver.deltas[0]
        values["second_delta"] = solver.deltas[1] if len(solver.deltas) == 2 else np.empty_like(values["second"])
        check(not values["second_delta"].any() and len(receipt["calls"]) == 1+bool(len(values["slots"])),
              "Second solve must remain unmodified")
        for j, flag in enumerate(label[:2]):
            if flag == "D":
                section = slice(4, 5) if j else slice(0, 4)
                check(not values["first_delta"][:, section].any(), "Disabled block has a residual")
        if label in ANCHORS:
            saved = previous["arms"][ANCHORS[label]]
            check(saved["receipt"] == receipt and saved["arrays"] == {k:digest(x) for k,x in values.items()},
                  "Original physical branch changed")
        if label == "DD":
            physical.check_baseline(base, receipt, values)
        if label[1] == "R":
            prefixes(collected[label[0]+"D"], values)
        if not pilot:
            methods[label] = dict(receipt=receipt, arrays=fit.retain(CACHE/key/(label+".npz"), values, verify))
        collected[label] = values
    return dict(arms=methods, starts=base["starts"], scale=stats.tolist())


def play_continuous(item: tuple) -> tuple:
    """Reach 25 even after a diagnostic hit. This never provides data to a controller."""
    from stable_worldmodel.envs.pusht.env import PushT
    index, start, goal, commands = item
    env = PushT()
    try:
        env.reset(seed=diagnostic.SEED+index)
        env._set_state(start)
        env._set_goal_state(goal)
        states = [env._get_obs().copy()]
        hits = []
        for j, command in enumerate(commands, 1):
            obs, _, term, trunc, _ = env.step(command)
            check(not trunc, "Unexpected diagnostic truncation")
            hits.append(bool(term))
            if j % 5 == 0:
                states.append(obs["state"].copy())
        return np.stack(states), np.array(hits, dtype=bool)
    finally:
        env.close()


def diagnostic_cell(model, net, w: int, panel: dict, raw: dict, source: dict,
                    previous: dict, pool, verify: bool) -> dict:
    samples = fit.features(w, "evaluation", panel, raw)
    result, trajectories = {}, {}
    for name in gate.ALL:
        policy = gate.WindowPolicy(net, name)
        plan = actor.diag.propose(model, policy, "keep", samples["original"][:, [0, 5]].contiguous(),
                                  samples["previous"][:, 0].contiguous())
        physics = inverse_transform(plan["actions"], source["scale"])
        tasks = [(i, row[0], row[-1], physics[i]) for i, row in enumerate(source["states"])]
        states, hits = [np.stack(x) for x in zip(*pool.map(play_continuous, tasks, chunksize=3), strict=True)]
        values = dict(**plan, sent=physics, state=states, hits=hits)
        if name in ANCHORS:
            old = previous["frozen" if name == "DD" else actor.PRIMARY]
            check(digest(physics) == old["commands"]
                  and all(digest(values[k]) == old["measured"][k] for k in ("state", "hits")),
                  "Continuous anchors differ")
        if name[1] == "R":
            ref = trajectories[name[0]+"D"]
            for k, n in (("actions", 4), ("prediction", 4), ("sent", 20), ("state", 5), ("hits", 20)):
                check(np.array_equal(values[k][:, :n], ref[k][:, :n]), "Continuous prefix mismatch")
        trajectories[name] = values
        result[name] = fit.retain(CACHE/f"fixed-{w}-{name}.npz", values, verify)
        print("Checked diagnostic window", w, name, flush=True)
    return result


@torch.inference_mode()
def run(verify: bool, pilot: bool, workers: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    panels, raw, manifest = learned.inventory(gpu)
    previous = read(actor.OUT/"receipts.json")
    scores = read(actor.OUT/"outcomes.json")
    check(scores["receipts"] == e1.sha256_file(actor.OUT/"receipts.json") and 1 <= workers <= 10,
          "Missing prior study or invalid worker count")
    table = physical.frames.groups()
    spec = design(gpu)
    _, processor = learned.parent.tokens.preprocess()
    report = dict(design=spec, cells={}, diagnostic={})
    with h5py.File(actor.diag.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scalers = cached.scaling(archive, table)
        for w in TRAIN:
            panel = panels["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            net = learned.restore(w, actor.PRIMARY)
            frozen = [fit.hashes(module) for module in (model, net)]
            for key, meta in sorted(table.items()):
                if meta["weight"] != w or meta["panel"] not in actor.PANELS:
                    continue
                report["cells"][key] = cell(model, net, processor, scalers[meta["panel"]], pool, archive,
                                           key, meta, previous["cells"][key], pilot, verify)
                print("Checked policy window", key, flush=True)
                if pilot:
                    print("Verified first 100 policy windows", flush=True)
                    return
            if w == TRAIN[0]:
                source = diagnostic.data(archive, manifest, raw, False)
                anchors = read(diagnostic.OUT)["records"]
            with diagnostic_precision():
                report["diagnostic"][str(w)] = diagnostic_cell(model, net, w, panel, raw, source,
                                                                anchors[str(w)], pool, verify)
            check(frozen == [fit.hashes(module) for module in (model, net)], "Frozen network drift")
            del model, net
            gc.collect()
            torch.cuda.empty_cache()
    check(len(report["cells"]) == 36 and spec == design(gpu), "Unexpected paired panel")
    actor.diag.clips.save(OUT/"receipts.json", report, verify)
    print("Verified window controls", len(report["cells"]), len(report["diagnostic"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot, args.workers)
