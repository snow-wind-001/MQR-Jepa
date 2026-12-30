"""Test endpoint-preserving contact forecasts with a fixed terminal calibration on INTACT PushT."""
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
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_object_control as previous
from experiments import mqr_jepa_patch_replan as calibrated
from mqr.jepa import contact_schedule as schedule

CLIPS = calibrated.clips
OUT, CACHE = previous.OUT/"repeat", previous.CACHE/"repeat"
PRIMARY = "ring_late"
LATE = "late_second"
PARENTS = calibrated.PARENTS
PRIOR = "63b3598b65acaa0a8a87f9f1d18ce3ad786e7aae0af2df5512731a113fce5ad2"
ARMS = {"frozen": ("direct", "direct"), LATE: ("direct", "actuator"),
        "ring_first": ("ring", "direct"), "ring_both": ("ring", "ring"),
        **{m+"_late": (m, "actuator") for m in (*schedule.MODES, "opposite", "reverse")}}
PREFIXES = tuple(dict.fromkeys(x for x, _ in ARMS.values()))
WORLD = ("frozen", LATE, PRIMARY, "ring_both")
base, fit, e1, panel, sha = previous.base, previous.fit, calibrated.e1, calibrated.panel, previous.sha


def design() -> dict:
    upstream = calibrated.bind(PRIOR)
    check(previous.MODES == schedule.MODES, "Changed contact intervention")
    files = [Path(__file__), Path(schedule.__file__), ROOT/"experiments/mqr_jepa_contact_world.py",
             ROOT/"analysis/mqr_jepa_contact_repeat.py", ROOT/"analysis/mqr_jepa_contact_repeat_protocol.md",
             ROOT/"test_mqr_jepa_contact_schedule.py", ROOT/"test_mqr_jepa_contact_repeat.py",
             ROOT/"test_mqr_jepa_contact_world.py", ROOT/"test_mqr_jepa_contact_repeat_audit.py",
             ROOT/"analysis/mqr_jepa_object_control_results.md", ROOT/"analysis/mqr_jepa_patch_replan_results.md",
             previous.OUT/"receipts.json", previous.OUT/"outcomes.json",
             previous.OUT/"sensitivity/response.json", calibrated.OUT/"design.json",
             calibrated.OUT/"receipts.json", calibrated.OUT/"world.json", calibrated.OUT/"outcomes.json"]
    primary = previous.design(base.observer.frames.groups(), panel.environment()["gpu"])
    return dict(primary=PRIMARY, comparisons=["frozen", LATE], world=list(WORLD),
                schedules={k: list(v) for k, v in ARMS.items()}, selection=PRIOR, sources=PARENTS,
                precision=primary["precision"], code={**upstream["code"], **primary["code"],
                    **{str(p.relative_to(ROOT)): sha(p) for p in files}})


def bind(selection: str) -> None:
    lock = panel.selection(OUT, selection)
    check(lock["design"] == design() and panel.sources() == lock["code"]
          and panel.environment() == lock["runtime"], "Changed configuration, code or execution backend")


def plans(nets: previous.Networks, fields: dict, past: np.ndarray, nominal: np.ndarray,
          limit: float, choices: tuple, device: str) -> tuple:
    """Restrict the model to the six permitted arrays. Return commands and diagnostic tensors."""
    visible = [fields["cls_late"], fields["goal_cls_late"], past, nominal, fields["start"], fields["path"]]
    ob = schedule.Plan(*(torch.as_tensor(v, device=device) for v in visible), limit)
    candidate, log = schedule.decide(ob, nets.actuator.pair, nets.readers, choices)
    return tuple({k: v.cpu().numpy() for k, v in row.items()} for row in (candidate, log))


def confirm_reference(case: dict, group: str, key: str, original: dict) -> None:
    if group == "pilot":
        return
    old = calibrated.OUT/group/(key+".json")
    check(sha(old) == original[key], "Earlier control receipt changed")
    previous_run = read(old)
    check(all(case[k] == previous_run[k] for k in ("scale", "limit", "origins", "draw", "weight")) and
          all(case["arms"][name] == previous_run["arms"][name] for name in ("frozen", LATE)),
          "Direct or calibrated branch drift")


def cell(model, processor, nets, archive, pool, w: int, draw: int, spec: dict, old: dict,
         earlier: dict, verify: bool) -> dict:
    group, key = spec["group"], calibrated.name(w, draw)
    fact = spec["inputs"][str(draw)]
    scaler = calibrated.scaler(fact, old)
    stats = np.stack([scaler.mean_, scaler.scale_])
    limit = float(np.sqrt(np.square(stats[1]).mean()))
    x, goal, private, history = base.physical.camera.inputs(archive, fact["starts"])
    check(digest(history) == fact["initial_history_sha256"], "Different prior commands")
    first, call = base.scene.observe(model, processor, scaler, x, goal, history,
                                     nets.actuator.readers, previous.STAGES)
    u = inverse_transform(first["commands"], stats)
    proposed, log = plans(nets, first, history, u, limit, PREFIXES, fit.DEVICE)
    if group == "pilot":
        candidates, _ = previous.plans(nets, first, history, u, limit, ("b", "a"), fit.DEVICE)
        check(np.array_equal(proposed["ring"], candidates["b"]), "Changed B in pilot")

    def retain(name: str, arrays: dict) -> dict:
        return fit.retain(CACHE/group/key/(name+".npz"), arrays, verify)

    case = dict(weight=w, draw=draw, origins=fact["starts"], scale=stats.tolist(), limit=limit,
                first=retain("initial", {**first, **log}), call=call, prefixes={}, arms={})
    for name, issued in proposed.items():
        arms = {k: b for k, (a, b) in ARMS.items() if a == name}
        modes = tuple(dict.fromkeys(arms.values()))
        state, slots, prefix = base.active(private, draw, issued, pool)
        after, calls = dict(prefix=prefix, slots=slots), [call]
        if len(slots):
            actual = np.stack([state[i][3] for i in slots])
            past = issued[slots, -5:].copy()
            fields, live = base.scene.observe(model, processor, scaler, actual, goal[slots], past,
                                                nets.actuator.readers, previous.STAGES)
            commands = inverse_transform(fields["commands"], stats)
            final, details = plans(nets, fields, past, commands, limit, modes, fit.DEVICE)
            after.update(fields)
            after.update(details)
            calls.append(live)
        case["prefixes"][name] = dict(calls=calls, arrays=retain("after_"+name, after))
        for arm, mode in arms.items():
            second = final[mode] if len(slots) else np.empty_like(issued[:0])
            out = base.observer.continue_from(private, draw, issued, second, state, slots, pool)
            if arm == "frozen":
                calibrated.check_direct(group, w, draw, old, calls, first, after, out)
            case["arms"][arm] = retain(arm, out)
    check(set(case["arms"]) == set(ARMS) and case["arms"]["dream_late"] == case["arms"][LATE],
          "Missing control or altered zero-derivative case")
    confirm_reference(case, group, key, earlier)
    return case


@torch.inference_mode()
def main(selection: str, workers: int, verify: bool, pilot: bool) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    gpu = e1.bind_gpu()
    check(1 <= workers <= 8 and not (pilot and (selection or verify)), "Invalid worker count or pilot")
    if not pilot:
        bind(selection)
    _, _, inventory = base.observer.study.inputs()
    _, processor = fit.tokens.preprocess()
    previous_runs = {} if pilot else read(calibrated.OUT/"receipts.json")["cells"]
    cells, completed = {}, 0
    with h5py.File(CLIPS.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for group in (("pilot",) if pilot else PARENTS):
            spec, book = calibrated.development() if pilot else calibrated.audited(group)
            entries = cells[group] = {}
            for w in spec["weights"]:
                trained = inventory["weights"][str(w)]
                check(spec["checkpoints"][str(w)] == trained["weights"], "Different checkpoint")
                model = fit.checkpoint(w, trained)
                networks = previous.networks(w, gpu)
                before = previous.hashes(model, networks)
                for draw in spec["draws"]:
                    key = calibrated.name(w, draw)
                    record = cell(model, processor, networks, archive, pool, w, draw, spec, book[key],
                                  previous_runs.get(group, {}), verify)
                    path = (CACHE if pilot else OUT)/group/(key+".json")
                    CLIPS.save(path, record, verify)
                    entries[key] = sha(path)
                    completed += 1
                    print("Checked contact stages", group, key, len(ARMS), flush=True)
                check(before == previous.hashes(model, networks), "Changed model or adapters")
                del model, networks
                gc.collect()
                torch.cuda.empty_cache()
    if not pilot:
        bind(selection)
        CLIPS.save(OUT/"receipts.json", dict(selection=selection, cells=cells), verify)
    check(completed == (1 if pilot else 81), "Unexpected number of completed input batches")
    print("Verified contact repeat pilot" if pilot else "Verified contact repeat",
          completed, len(ARMS), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--selection", default="")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--pilot", action="store_true")
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.freeze:
        panel.make_lock(OUT, design(), "Separate initial contact path and measured terminal correction.")
        print(sha(OUT/"design.json"))
    else:
        main(args.selection, args.workers, args.verify, args.pilot)
