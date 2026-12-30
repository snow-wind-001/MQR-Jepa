"""Closed-loop PushT test for the five-block action residual with two independent solves."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_imagined_diagnostic as diag
from experiments import mqr_jepa_predictor_control as physical

learned, e1, fit = diag.learned, diag.e1, diag.fit
OUT = diag.BASE/"control"
CACHE = diag.CACHE/"control"
PRIMARY = diag.PRIMARY
FIRST, SECOND = PRIMARY+"_first", PRIMARY+"_second"
ARMS = (*diag.ARMS, FIRST, SECOND)
PANELS = physical.PANELS


def setting(name: str, solve_index: int) -> tuple[str, str]:
    """Select a fixed trained controller and intervention, never by the outcome."""
    if solve_index not in (0, 1) or name not in ARMS:
        raise ValueError("Unscheduled policy or planning index")
    if name in (FIRST, SECOND):
        return PRIMARY, "keep" if solve_index == int(name == SECOND) else "off"
    return diag.branch(name)


def design(table: dict, windows: list, gpu: str) -> dict:
    spec = physical.design(table, windows, gpu)
    files = [Path(__file__), ROOT/"analysis/mqr_jepa_imagined_control.py",
             ROOT/"test_mqr_jepa_imagined_control.py", diag.OUT]
    spec.update(arms=list(ARMS), primary=PRIMARY,
                methods={n: [list(setting(n, i)) for i in (0, 1)] for n in ARMS},
                code={**spec["code"], **diag.codes(),
                      **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files}})
    return spec


class Solver:
    """Only the stage ablations see a solve counter. Each call creates a fresh hidden state."""

    def __init__(self, model, nets: dict, name: str, processor, scaler):
        self.model, self.nets, self.name = model, nets, name
        self.processor, self.scaler = processor, scaler
        self.deltas = []

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray, goal: np.ndarray, history: np.ndarray) -> tuple:
        n = len(rgb)
        check(n > 0 and rgb.shape == goal.shape == (n, 224, 224, 3)
              and rgb.dtype == goal.dtype == np.uint8 and history.shape == (n, 5, 2)
              and history.dtype == np.float32 and np.isfinite(history).all(), "Invalid solver input")
        name, method = setting(self.name, len(self.deltas))
        info = {k: self.processor._prepare_info({"pixels": a[:, None]})["pixels"]
                for k, a in (("pixels", rgb), ("goal", goal))}
        previous = self.scaler.transform(history.reshape(-1, 2)).reshape(n, 1, 10)
        info["action"] = torch.from_numpy(previous)
        calls, handles = physical.camera.actor.budget(self.model)
        try:
            rec, change = learned.live.solve(self.model, self.nets[name], info, method)
        finally:
            for h in handles:
                h.remove()
        check([len(calls[k]) for k in ("encoder", "predictor", "intent_actor", "action_encoder")] == [2, 5, 5, 11]
              and [v[0][1] for v in calls["predictor"]] == [1, 2, 3, 3, 3]
              and self.model.last_direct_diagnostics["candidate_sequences"] == 0,
              "Extra model calls or search")
        path = torch.cat((rec.start[:, None], rec.goal[:, None], rec.prediction), 1)
        actions, delta = (x.cpu().numpy() for x in (rec.actions, change))
        check(actions.shape == delta.shape == (n, 5, 10) and actions.dtype == delta.dtype == np.float32
              and np.isfinite(actions).all() and torch.isfinite(path).all() and np.max(abs(delta)) <= .5
              and (method != "off" or not delta.any()), "Invalid or unbounded residual")
        self.deltas.append(delta)
        return dict(rgb=digest(rgb), goal=digest(goal), preceding=digest(history),
                    inputs={k: e1.array_digest(a) for k, a in info.items()}, calls=calls,
                    plan=digest(actions), latent=e1.array_digest(path), adjustment=digest(delta)), actions


def check_pair(name: str, r: dict, x: dict, previous: dict, receipts: dict) -> None:
    """Check timing at matched inputs and identical physical prefixes when required."""
    check(len(r["calls"]) == 1+bool(len(x["slots"]))
          and np.array_equal(x["slots"], np.flatnonzero(x["stops"] > 25)), "Wrong stage count")
    for j, key in enumerate(("first", "second")):
        delta = x[key+"_delta"]
        check(delta.shape == x[key].shape and (j < len(r["calls"]) or not len(delta)),
              "Invalid delta shape or phantom stage")
        if j < len(r["calls"]):
            check(digest(delta) == r["calls"][j]["adjustment"] and np.max(abs(delta)) <= .5
                  and (setting(name, j)[1] != "off" or not delta.any()), "Wrong action residual")
    if name == "frozen":
        return
    base = previous["frozen"]
    trace = receipts["frozen"]["receipt"]
    check(np.array_equal(base["prefix"][:2], x["prefix"][:2])
          and r["calls"][0]["inputs"] == trace["calls"][0]["inputs"], "Unpaired planning inputs")
    if name == PRIMARY+"_off":
        check(r == trace and set(x) == set(base) and all(digest(x[k]) == digest(v) for k,v in base.items()),
              "Disabled adaptation did not restore Direct")
    if name in (FIRST, SECOND):
        ref = PRIMARY if name == FIRST else "frozen"
        control, other = previous[ref], receipts[ref]["receipt"]
        check(all(np.array_equal(x[k], control[k]) for k in ("first", "first_delta", "slots", "prefix"))
              and r["calls"][0] == other["calls"][0]
              and np.array_equal(x["stops"].clip(max=25), control["stops"].clip(max=25))
              and np.array_equal(x["success"] & (x["stops"] <= 25),
                                 control["success"] & (control["stops"] <= 25)),
              "First solve affected by a later decision")
        if len(x["slots"]):
            check(all(r["calls"][1][k] == other["calls"][1][k]
                      for k in ("inputs", "rgb", "goal", "preceding")), "Changed arrival")
    if name in (PRIMARY+"_reset", PRIMARY+"_swap"):
        k = 1 if name.endswith("_reset") else 2
        y = previous[PRIMARY]
        check(np.array_equal(x["prefix"][:2+5*k], y["prefix"][:2+5*k]), "Early simulator effect")
        for j,key in enumerate(("first", "second")):
            if j and (not len(x["slots"]) or not np.array_equal(x["slots"], y["slots"])
                      or r["calls"][j]["inputs"] != receipts[PRIMARY]["receipt"]["calls"][j]["inputs"]):
                continue
            check(all(np.array_equal(x[v][:, :k], y[v][:, :k]) for v in (key, key+"_delta")),
                  "Early action effect")


def collect(model, nets, processor, scaler, archive, pool, key: str, meta: dict,
            verify: bool, pilot: bool) -> dict:
    ref = physical.baseline(key, meta)
    source = physical.camera.inputs(archive, ref["starts"])
    stats = np.stack([scaler.mean_, scaler.scale_])
    check(digest(source[-1]) == ref["trace"]["initial_history_sha256"]
          and digest(stats) == ref["trace"]["action_statistics_sha256"], "Wrong normalization or history")
    results, prior = {}, {}
    for name in ARMS:
        solve = Solver(model, nets, name, processor, scaler)
        receipt, arrays = physical.fork(solve, source, meta["draw"], stats, pool)
        arrays["first_delta"] = solve.deltas[0]
        arrays["second_delta"] = solve.deltas[1] if len(solve.deltas) == 2 else np.empty_like(arrays["second"])
        if name == "frozen":
            physical.check_baseline(ref, receipt, arrays)
        check_pair(name, receipt, arrays, prior, results)
        info = dict(receipt=receipt)
        if not pilot:
            info["arrays"] = fit.retain(CACHE/key/(name+".npz"), arrays, verify)
            diag.clips.save(OUT/key/(name+".json"), info, verify)
        prior[name], results[name] = arrays, info
        print("Replayed actor" if verify else "Committed actor", key, name, flush=True)
    return dict(arms=results, scale=stats.tolist(), origins=ref["starts"])


def inventory(gpu: str) -> tuple:
    panels, _, manifest = learned.inventory(gpu)
    report = read(diag.OUT)
    check(report["code"] == diag.codes() and report["gpu"] == gpu
          and report["windows"] == manifest["windows"][4480:] and report["arms"] == list(diag.ARMS)
          and set(report["proposals"]) == set(map(str, TRAIN))
          and all(set(v) == set(diag.ARMS) for v in report["proposals"].values()), "Missing diagnostic plans")
    return panels["weights"], manifest["windows"]


@torch.inference_mode()
def run(verify: bool, pilot: bool, workers: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1 <= workers <= 12 and not (pilot and verify), "Unexpected request")
    gpu = e1.bind_gpu()
    table = physical.frames.groups()
    panels, windows = inventory(gpu)
    spec = design(table, windows, gpu)
    _, processor = learned.parent.tokens.preprocess()
    if not pilot:
        diag.clips.save(OUT/"design.json", spec, verify)
    results = {}
    with h5py.File(diag.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scalers = physical.enc.scaling(archive, table)
        for w in TRAIN:
            model = fit.checkpoint(w, panels[str(w)])
            nets = {n: learned.restore(w, n) for n in learned.SPECS}
            frozen = [fit.hashes(m) for m in (model, *nets.values())]
            for key, meta in sorted(table.items()):
                if meta["weight"] != w or meta["panel"] not in PANELS:
                    continue
                check(physical.baseline(key, meta)["checkpoint"]["sha256"] == panels[str(w)]["weights"],
                      "Different original weights")
                results[key] = collect(model, nets, processor, scalers[meta["panel"]], archive, pool, key,
                                       meta, verify, pilot)
                check(frozen == [fit.hashes(m) for m in (model, *nets.values())], "Test updated the model")
                if pilot:
                    print("Verified actor pilot", key)
                    return
            del model, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(len(results) == 36 and spec == design(physical.frames.groups(), windows, gpu), "Invalid actor panel")
    diag.clips.save(OUT/"receipts.json", dict(design=e1.sha256_file(OUT/"design.json"), cells=results), verify)
    print("Verified complete actor experiment", len(results), len(ARMS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot, args.workers)
