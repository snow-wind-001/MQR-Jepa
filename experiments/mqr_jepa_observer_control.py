"""Commit a forecast before simulating PushT, then correct the independent next solve.

Every condition shares the untouched Direct prefix. No terminal, reward, simulator
state or second-stage observation is an argument to the observer's initial write.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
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
from experiments import mqr_jepa_development_scale as cached
from experiments import mqr_jepa_observer_predictions as obs
from experiments import mqr_jepa_predictor_control as physical

ao, study, fit, e1 = obs.ao, obs.study, obs.fit, obs.e1
clips, frames = study.clips, physical.frames
OUT, CACHE = study.OUT/"control", study.CACHE/"control"
PRIMARY = "ring"
ARMS = ("frozen", *obs.ARMS, "bypass")
IMAGES = ("start", "goal", "cls", "goal_cls")


def design(table: dict, gpu: str) -> dict:
    """Preserve the old simulator, weights and origin split without opening new sources."""
    orig = read(clips.OUT/"clips.json")
    base = physical.design(table, orig["windows"], gpu)
    files = (Path(__file__), ROOT/"analysis/mqr_jepa_observer_control.py",
             ROOT/"analysis/mqr_jepa_observer_reference.py", ROOT/"analysis/mqr_jepa_predictor_control.py",
             ROOT/"analysis/mqr_jepa_observer_predictions.py", ROOT/"test_mqr_jepa_observer_control.py",
             study.OUT/"training.json", study.tokens.OUT)
    base.update(primary=PRIMARY, arms=list(ARMS), comparisons=["frozen", "fixed_joint", "instant"],
                methods={k:asdict(v) for k,v in obs.BRANCHES.items()}, bootstrap=38177,
                scope="old development, common unmodified prefix, actual replan and native branches",
                code={**base["code"], **cached.provenance(), **study.versions(), **obs.versions(),
                      **{str(f.relative_to(ROOT)):e1.sha256_file(f) for f in files}})
    return base


@torch.inference_mode()
def direct(model, processor, scaler, rgb: np.ndarray, goal: np.ndarray, previous: np.ndarray) -> tuple:
    """Read CLS at the input of the existing projector. No third image encoding."""
    n = len(rgb)
    check(n > 0 and rgb.shape == goal.shape == (n, 224, 224, 3)
          and rgb.dtype == goal.dtype == np.uint8
          and previous.shape == (n, 5, 2) and previous.dtype == np.float32, "Wrong solver data")
    captured = []

    def before(_, args):
        captured.append(args[0].detach().clone())

    hook = model.projector.register_forward_pre_hook(before)
    try:
        raw, log = physical.camera.solve(model, processor, scaler, rgb, goal, previous)
    finally:
        hook.remove()
    check(len(captured) == 2 and raw["path"].shape == (n, 5, 192)
          and model.last_direct_diagnostics["candidate_sequences"] == 0, "Changed Direct")
    fields = {k:raw[k] for k in ("start", "goal", "path", "commands")}
    fields.update(cls=captured[0].cpu().numpy(), goal_cls=captured[1].cpu().numpy())
    check(all(fields[k].shape == (n, 192) for k in IMAGES)
          and all(a.dtype == np.float32 and np.isfinite(a).all() for a in fields.values()),
          "Bad upstream observation")
    return fields, log


def array(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().copy()


@torch.no_grad()
def commit(c: ao.Coordinates, nets: dict, z0: torch.Tensor, c0: torch.Tensor,
           imagined: torch.Tensor, physical_commands: torch.Tensor) -> tuple[dict, torch.Tensor, dict]:
    """Commit all [B,384] arrival estimates using just the first proposed 25 commands."""
    x = c.represent(z0, c0)
    path = (imagined-c.center_z)/c.scale_z
    known = ao.from_physical(physical_commands, c.mean, c.std)
    stored = {}
    for name, branch in obs.BRANCHES.items():
        net = nets[branch.mode]
        prediction = net.forecast(x, path, known, branch.method)
        stored[name] = net.boundary(c, x, prediction, known, branch.method)
    traces = dict(estimate=array(torch.stack([b.estimate for b in stored.values()], dim=1)),
                  code=array(torch.stack([b.code for b in stored.values()], dim=1)),
                  initial=array(x), known=array(known))
    check(all(np.isfinite(t).all() for t in traces.values()), "Non-finite prediction")
    return stored, known[:, -1].clone(), traces


@torch.no_grad()
def arrive(c: ao.Coordinates, nets: dict, stored: dict, previous: torch.Tensor, slots: torch.Tensor,
           z: torch.Tensor, goal_z: torch.Tensor, cls: torch.Tensor, goal_cls: torch.Tensor) -> dict:
    """Select surviving histories and use only each slot's real t25 and original goal."""
    check(len(slots) == len(z) > 0 and previous.shape == (len(stored[PRIMARY].estimate), 10),
          "Missing surviving observation")
    current, goal = c.represent(z, cls), c.represent(goal_z, goal_cls)
    totals = obs.calibrated(c, current, goal, cls, goal_cls)
    last = previous.index_select(0, slots)
    for name, branch in obs.BRANCHES.items():
        state = stored[name].select(slots)
        proposal = nets[branch.mode].arrive(c, state, current, goal, last, branch.method)
        if name == PRIMARY:
            check(torch.equal(proposal.nominal, totals["fixed_joint"]), "Fixed readout drift")
        totals[name] = proposal.total
    check(tuple(totals) == obs.ARMS and all(torch.isfinite(x).all() for x in totals.values()),
          "Missing or nonfinite decisions")
    return totals


def plans(direct_plan: torch.Tensor, totals: dict, std: torch.Tensor, limit: float) -> dict:
    """Return the two no-op controls and all revised plans in physical units."""
    check(tuple(totals) == obs.ARMS, "Wrong branch order")
    result = dict(frozen=array(direct_plan))
    for key, target in totals.items():
        result[key] = array(ao.revise(direct_plan, target, std, limit))
    result["bypass"] = array(direct_plan.clone())
    return result


def continue_from(source: list, seed: int, first: np.ndarray, second: np.ndarray, stage: list,
                  slots: np.ndarray, pool) -> dict:
    """Re-execute the exact prefix in each environment. Emit no post-stop command."""
    stops = np.array([r[0] for r in stage], dtype=np.int64)
    success = np.array([r[1] for r in stage], dtype=bool)
    check(np.array_equal(np.flatnonzero(~success), slots) and (stops[slots] == 25).all()
          and len(second) == len(slots), "Missing, reordered or dead replan slot")
    final = np.stack([r[2][-1] for r in stage])
    tasks = [(source[i], seed+int(i), np.concatenate([first[i], second[p]])) for p,i in enumerate(slots)]
    for i, (n, won, path, image) in zip(slots, pool.map(physical.simulate, tasks, chunksize=2), strict=True):
        check(n > 25 and np.array_equal(path[:27], stage[i][2]) and image is None,
              "Prefix drift or an additional image")
        stops[i], success[i], final[i] = n, won, path[-1]
    issued = physical.issue(first, second, slots, stops)
    check((success | (stops == 50)).all(), "Unexpected stopping condition")
    return dict(stops=stops, success=success, final=final, sent=issued, plan=second)

def on_device(fields: dict, names: tuple) -> list:
    return [torch.as_tensor(fields[k], device=fit.DEVICE) for k in names]


def cell(model, processor, scaler, c, nets: dict, archive, pool, key: str, meta: dict,
         pilot: bool, verify: bool) -> dict:
    original = physical.baseline(key, meta)
    x, goal, private, previous = physical.camera.inputs(archive, original["starts"])
    stats = np.stack([scaler.mean_, scaler.scale_])
    limit = float(np.sqrt(np.mean(stats[1]**2)))
    check(digest(previous) == original["trace"]["initial_history_sha256"]
          and digest(stats) == original["trace"]["action_statistics_sha256"], "Preprocess mismatch")
    first, call1 = direct(model, processor, scaler, x, goal, previous)
    issued = inverse_transform(first["commands"], stats)
    memories, last, early = commit(c, nets, *on_device(first, ("start", "cls", "path")),
                                   torch.as_tensor(issued, device=fit.DEVICE))
    early.update({"first_"+k:v for k,v in first.items()})
    # The initial predictions are durable before a true t25 image can be observed.
    saved = {} if pilot else fit.retain(CACHE/key/"prior.npz", early, verify)
    draw = meta["draw"]
    work = [(s, draw+i, issued[i]) for i, s in enumerate(private)]
    stage = list(pool.map(physical.simulate, work, chunksize=3))
    prefix = np.stack([r[2] for r in stage], 1)
    slots = np.array([i for i, r in enumerate(stage) if not r[1]], dtype=np.int64)
    check(len(slots) > 0 and all((r[3] is None) == r[1] for r in stage),
          "Unexpected development survival or phantom image")
    images = np.stack([stage[i][3] for i in slots])
    second, call2 = direct(model, processor, scaler, images, goal[slots], issued[slots, -5:].copy())
    prior = inverse_transform(second["commands"], stats)
    totals = arrive(c, nets, memories, last, torch.as_tensor(slots, device=fit.DEVICE),
                    *on_device(second, IMAGES))
    decisions = plans(torch.as_tensor(prior, device=fit.DEVICE), totals, c.std, limit)
    shared = dict(**second, prefix=prefix, slots=slots, totals=array(torch.stack(list(totals.values()), dim=1)))
    later = {} if pilot else fit.retain(CACHE/key/"measurement.npz", shared, verify)
    receipt = dict(calls=[call1, call2], prior=saved, second=later, origins=original["starts"],
                   scale=stats.tolist(), limit=limit, arms={})
    base = None
    for name, actions in decisions.items():
        arrays = continue_from(private, draw, issued, actions, stage, slots, pool)
        if name in ("frozen", "bypass"):
            physical.check_baseline(original, receipt, dict(**arrays, prefix=prefix, slots=slots))
            hashes = {k:digest(v) for k,v in arrays.items()}
            if name == "frozen":
                base = hashes
            else:
                check(hashes == base, "Bypass did not restore the full physical trajectory")
        if not pilot:
            receipt["arms"][name] = fit.retain(CACHE/key/(name+".npz"), arrays, verify)
    if not pilot:
        clips.save(OUT/"cells"/(key+".json"), receipt, verify)
    return receipt


@torch.inference_mode()
def run(verify: bool, pilot: bool, workers: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    book = study.records()
    _, _, inventory = study.inputs()
    check(gpu == book["gpu"] and 1 <= workers <= 10, "Unexpected training or execution device")
    table = frames.groups()
    spec = design(table, gpu)
    if not pilot:
        clips.save(OUT/"design.json", spec, verify)
    _, processor = fit.tokens.preprocess()
    scales = cached.scaling(None, table)
    cells = {}
    with h5py.File(clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for weight in TRAIN:
            frozen = inventory["weights"][str(weight)]
            model = fit.checkpoint(weight, frozen)
            c, nets = obs.networks(weight, book)
            checks = [fit.hashes(net) for net in (model, c, *nets.values())]
            for key, meta in sorted(table.items()):
                if meta["weight"] != weight or meta["panel"] not in physical.PANELS:
                    continue
                check(physical.baseline(key, meta)["checkpoint"]["sha256"] == frozen["weights"],
                      "Different upstream weights")
                row = cell(model, processor, scales[meta["panel"]], c, nets, archive,
                           pool, key, meta, pilot, verify)
                if pilot:
                    print("Verified observer control pilot", len(row["origins"]), len(ARMS), flush=True)
                    return
                cells[key] = e1.sha256_file(OUT/"cells"/(key+".json"))
                print("Replayed observer controls" if verify else "Committed observer controls", key, flush=True)
            check(checks == [fit.hashes(net) for net in (model, c, *nets.values())], "Network drift")
            del model, c, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(len(cells) == 36 and spec == design(frames.groups(), gpu), "Incomplete control run")
    clips.save(OUT/"receipts.json", dict(cells=cells, design=e1.sha256_file(OUT/"design.json")), verify)
    print("Verified observer controls", len(cells), len(ARMS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot, args.workers)
