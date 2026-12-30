"""Run the paired-physics calibrators on one shared original Direct forecast per batch."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intervention_training as training
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_kernel_world as world
from experiments import mqr_jepa_staged_clear as restricted
from experiments import mqr_jepa_staged_control as old
from mqr.jepa import intervention_control as ctrl

base, fit, clips, sha = old.base, old.fit, old.clips, old.sha
physical, frames = old.physical, old.base.observer.frames
OUT, CACHE = training.run.OUT/"control", training.run.CACHE/"control"
RULES = {
    "direct": ctrl.Rule("nominal", step="none"),
    "backward": ctrl.Rule("nominal"),
    **{k: ctrl.Rule(k) for k in training.run.RECIPES},
    **{k: ctrl.Rule(memory=k) for k in ("reset", "swap", "cut")},
    **{k: ctrl.Rule(derivative=k) for k in ("value", "slope", "path", "command")},
    "constant": ctrl.Rule(step="constant"),
    "constant_cut": ctrl.Rule(memory="cut", step="constant"),
    "scale": ctrl.Rule("scale"),
}
ARMS = {"frozen": ("direct", False), "backward_only": ("backward", False), "ring_only": ("ring", False),
        **{name: (name, True) for name in RULES}}
PRIMARY = "ring"
MAIN = ("frozen", "direct", "backward", "reset", "swap", "cut", "gru", "instant", "plane", "uniform_ring")
# Names of the identical historical conditions, not additional policy inputs.
SHARED = dict(frozen="frozen", direct="frozen_late", backward_only="adjoint_frozen",
              backward="adjoint_frozen_late")
PILOT = CACHE/"pilot2"


def pilot_record() -> dict:
    """Retain the original single-run pilot and the first failed numerical replay."""
    old_folder = CACHE/"pilot"
    frozen = old_folder/"receipts.json"
    spec, data = read(old_folder/"design.json"), read(frozen)
    error = ROOT/".external/jepa-study/log/intervention_control-check-pilot-1.log"
    check(sha(old_folder/"design.json")==data["design"]==
          "4a4392269a663bbf486695015dd4bfc554cb2de58c8e5234af842814e71adcd1"
          and sha(frozen)=="daaa3a52b14229db81abe7005c5dc953c39c08f642af929e7b71ba297c84662d"
          and sha(error)=="971740f8828073a1f232b111df09d5b6e28a095818d4dfac73d1712b68890938",
          "Changed precision pilot")
    original = CACHE/"pilot_original_code"
    for name in ("analysis/mqr_jepa_intervention_control.py", "experiments/mqr_jepa_intervention_control.py",
                 "analysis/mqr_jepa_intervention_control_protocol.md", "test_mqr_jepa_intervention_audit.py"):
        check(sha(original/name)==spec["code"][name], "Missing original pilot code")
    return dict(record=sha(frozen), error=sha(error), cells=data["cells"])


def design(table: dict, gpu: str) -> dict:
    spec = base.design(table, gpu)
    files = (Path(__file__), Path(ctrl.__file__), Path(ctrl.adjoint.__file__), Path(training.__file__),
             training.run.TRAINING, training.REPORT, Path(old.__file__), old.OUT/"receipts.json",
             Path(world.__file__), Path(restricted.__file__), ROOT/"analysis/mqr_jepa_intervention_control.py",
             ROOT/"analysis/mqr_jepa_adjoint_control.py", ROOT/"analysis/mqr_jepa_motion_control.py",
             ROOT/"analysis/mqr_jepa_predictor_source_signs.py", ROOT/"analysis/mqr_jepa_predictor_confirmation.py",
             ROOT/"analysis/mqr_jepa_intervention_control_protocol.md", ROOT/"test_mqr_jepa_intervention_control.py",
             ROOT/"analysis/mqr_jepa_intervention_precision.py", ROOT/"test_mqr_jepa_intervention_precision.py",
             ROOT/"test_mqr_jepa_intervention_audit.py")
    check(len(RULES) == 23 and len(ARMS) == 26 and len(set(MAIN)) == 10, "Changed design")
    spec.update(fit=training.run.design(gpu), arms=list(ARMS), methods={k: list(v) for k,v in ARMS.items()},
                code={**spec["code"], **{str(f.relative_to(ROOT)): sha(f) for f in files}},
                primary=PRIMARY, family=list(MAIN), rules={k:asdict(v) for k,v in RULES.items()},
                original_pilot=pilot_record())
    return spec


def keys(table: dict, pilot: bool) -> list:
    batches = [k for w in TRAIN for k, m in sorted(table.items())
               if m["weight"] == w and m["panel"] in physical.PANELS]
    check(len(batches) == 36, "Unexpected development split")
    return batches[:1] if pilot else batches


def readers(w: int, gpu: str, book: dict) -> tuple:
    nets = {k: training.restore(w, k, book, fit.DEVICE) for k in training.run.RECIPES}
    beta = torch.tensor(book["weights"][str(w)]["beta"], device=fit.DEVICE, dtype=torch.double)
    return base.networks(w, gpu), nets, beta


def fingerprints(model, modules: tuple) -> list:
    observer, nets, beta = modules
    return base.fingerprints(model, observer) + [fit.hashes(net) for net in nets.values()] + [
        digest(beta.cpu().numpy())]


@torch.no_grad()
def first(model, processor, scale, modules: tuple, rgb: np.ndarray, goal: np.ndarray,
          history: np.ndarray) -> tuple:
    """Keep the original predictor graph live. All actor outputs are independent leaves."""
    observer, nets, beta = modules
    capture = world.Capture(model, True)
    with patch.object(model, "rollout_one_step", capture.rollout):
        views, call = base.scene.observe(model, processor, scale, rgb, goal, history,
                                        observer.readers, old.STAGES)
    with torch.enable_grad():
        start, target = (torch.as_tensor(views[k], device=fit.DEVICE) for k in ("start", "goal"))
        path = capture.y[:, 1:]
        u = torch.stack(capture.leaves, 1)
        check(torch.equal(start, capture.y[:, 0]) and len(capture.leaves) == 5
              and np.array_equal(u.detach().cpu().numpy(), views["commands"])
              and np.array_equal(path.detach().cpu().numpy(), views["path"]), "Not the live Direct plan")
        results = {}
        for i, (name, rule) in enumerate(RULES.items()):
            decision = ctrl.solve(start, target, path, capture.leaves, nets.get(rule.source), beta, rule,
                                  retain_graph=i < len(RULES)-1)
            results[name] = {k: v.cpu().numpy() for k,v in decision._asdict().items() if v is not None}
    validate(views, results)
    return views, call, results


def validate(views: dict, solutions: dict) -> None:
    original = views["commands"]
    check(set(solutions) == set(RULES) and original.shape[1:] == (5, 10), "Missing first plan")
    for name, data in solutions.items():
        check(data["terminal"].shape == views["goal"].shape and data["loss"].shape == (len(original),)
              and data["step"].shape == original.shape and np.array_equal(original + data["step"], data["actions"])
              and all(v.dtype == np.float32 and np.isfinite(v).all() for v in data.values()),
              "Malformed first decision")
        if name == "direct":
            check("gradient" not in data and np.array_equal(data["actions"], original)
                  and not data["step"].any(), "Changed pure Direct")
        else:
            check(data["gradient"].shape == original.shape, "No derivative")
    for names in (("ring", "cut", "value", "path", "command", "constant", "constant_cut"),
                  ("direct", "backward", "slope")):
        for key in ("terminal", "loss"):
            check(all(np.array_equal(solutions[names[0]][key], solutions[n][key]) for n in names),
                  "A derivative intervention changed a value")
    g = {k: v["gradient"] for k,v in solutions.items() if "gradient" in v}
    check(np.array_equal(g["constant"], g["ring"]) and np.array_equal(g["constant_cut"], g["cut"])
          and np.allclose(g["ring"][:, -1], g["cut"][:, -1], rtol=2.e-6, atol=1.e-6)
          and np.allclose(g["path"]+g["command"]-g["value"], g["ring"], rtol=1.e-5, atol=2.e-5),
          "Incorrect stop-gradient pathways")


def previous(key: str, origins: list) -> dict:
    manifest = read(old.OUT/"receipts.json")
    f = old.OUT/"cells"/(key+".json")
    check(manifest["cells"][key] == sha(f), "Changed two-stage reference")
    cell = read(f)
    check(cell["origins"] == origins, "Mismatch with previous starts")
    return cell


@torch.no_grad()
def cell(model, processor, scale, modules: tuple, archive, pool, key: str, meta: dict,
         verify: bool, pilot: bool) -> dict:
    folder = (PILOT if pilot else CACHE/"native")/key

    def save(filename, values):
        return fit.retain(folder/(filename+".npz"), values, verify)

    row = physical.baseline(key, meta)
    origins = row["starts"]
    archive = restricted.selected(archive, origins)
    x, g, private, past = physical.camera.inputs(archive, origins)
    stats, limit = base.checked_input(row, scale, past)
    observer = modules[0]
    views, call, plans = first(model, processor, scale, modules, x, g, past)
    data = dict(origins=origins, scale=stats.tolist(), limit=limit, call=call, initial=save("initial", views),
                prefixes={}, arms={})
    for key_first, solution in plans.items():
        issued = inverse_transform(solution["actions"], stats)
        stage, slots, states = base.active(private, meta["draw"], issued, pool)
        after = dict(prefix=states, slots=slots)
        calls = [call]
        if len(slots):
            history = issued[slots, -5:].copy()
            images = np.stack([stage[i][3] for i in slots])
            second, info = base.scene.observe(model, processor, scale, images, g[slots], history,
                                              observer.readers, old.STAGES)
            calls.append(info)
            after.update(second)
            nominal = inverse_transform(second["commands"], stats)
        data["prefixes"][key_first] = dict(first=save("first_"+key_first, solution),
                                            after=save("after_"+key_first, after), calls=calls)
        for name, (kind, late) in ARMS.items():
            if kind != key_first:
                continue
            mode = "late" if late else "off"
            plan = (base.commands(observer, after, history, nominal, mode, limit, fit.DEVICE)
                    if len(slots) else np.empty_like(issued[:0]))
            item = base.observer.continue_from(private, meta["draw"], issued, plan, stage, slots, pool)
            if name == "frozen":
                physical.check_baseline(row, dict(calls=calls), dict(item, slots=slots, prefix=states))
            data["arms"][name] = save(name, item)
    # Only after all arms are committed, compare the previous score-independent execution hashes.
    prior = previous(key, origins)
    check(data["initial"] == prior["initial"] and data["call"] == prior["call"]
          and all(data["arms"][k] == prior["arms"][other] for k,other in SHARED.items()),
          "Different matched Direct or backward execution")
    return data


def options(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check(1 <= args.workers <= 8, "Invalid worker count")
    return args


def run(args) -> None:
    gpu = old.e1.bind_gpu()
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    table = frames.groups()
    spec = design(table, gpu)
    folder = PILOT if args.pilot else OUT
    clips.save(folder/"design.json", spec, args.verify)
    inventory, book = read(fit.tokens.OUT), training.verified(gpu)
    batches = keys(table, args.pilot)
    _, processor = fit.tokens.preprocess()
    result = {}
    with h5py.File(clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        scales = base.observer.cached.scaling(None, table)
        for w in TRAIN[:1] if args.pilot else TRAIN:
            panel = inventory["weights"][str(w)]
            model, modules = fit.checkpoint(w, panel), readers(w, gpu, book)
            before = fingerprints(model, modules)
            for k in batches:
                m = table[k]
                if m["weight"] != w:
                    continue
                check(physical.baseline(k, m)["checkpoint"]["sha256"] == panel["weights"],
                      "Unexpected upstream weight")
                data = cell(model, processor, scales[m["panel"]], modules, archive, pool, k, m,
                            args.verify, args.pilot)
                check(before == fingerprints(model, modules), "Changed parameters")
                path = folder/"cells"/(k+".json")
                clips.save(path, data, args.verify)
                result[k] = sha(path)
                if k in spec["original_pilot"]["cells"]:
                    check(result[k]==spec["original_pilot"]["cells"][k], "Changed original pilot execution")
                print("Submitted intervention control", k, flush=True)
            del modules, model
            gc.collect()
            torch.cuda.empty_cache()
    check(set(result) == set(batches) and spec == design(frames.groups(), gpu), "Changed scope")
    receipt = folder/"receipts.json"
    clips.save(receipt, dict(design=sha(folder/"design.json"), cells=result), args.verify)
    if args.verify:
        clips.save(folder/"receipts.verified.json", dict(record=sha(receipt)), False)
    print("Verified intervention executions", len(result), len(ARMS), flush=True)


if __name__ == "__main__":
    run(options(__doc__))
