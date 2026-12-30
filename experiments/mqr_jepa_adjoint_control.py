"""Matched PushT forward budgets with one optional open-loop terminal backward pass."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_predictor_control as physical
from mqr.jepa import adjoint_control as ctl

fit, clips, e1 = physical.fit, physical.clips, physical.e1
forecast = physical.forecast
OUT = clips.OUT/"adjoint"
CACHE = clips.CACHE/"adjoint"
PRIMARY = "adjoint_ring"
NETWORK = "multi_ring"
PANELS = physical.PANELS
CONTROLS = ("frozen", NETWORK, "multi_ring_swap", "multi_ring_reset", "multi_linear",
            "multi_gru", "multi_commuting", "multi_last")
ADJOINTS = dict(adjoint_frozen="frozen", adjoint_ring=NETWORK, adjoint_swap="multi_ring_swap",
                adjoint_reset="multi_ring_reset", adjoint_linear="multi_linear", adjoint_gru="multi_gru",
                adjoint_commuting="multi_commuting", adjoint_last="multi_last")
EXTRA = ("cut", "norm", "norm_cut", "opposite", "terminal", "dense", "first", "second", "off")
ARMS = (*CONTROLS, *ADJOINTS, *EXTRA)
FIELDS = ("proposed", "loss", "step", "gradient")


def setting(name: str, index: int) -> tuple[str, ctl.Rule]:
    """A plan is selected before observing any outcome; index only drives the two stage controls."""
    check(name in ARMS and index in (0, 1), "Unknown control arm or repeated solver call")
    if name == "off":
        return NETWORK, ctl.Rule(method="off", update="none")
    if name in CONTROLS or name in ADJOINTS:
        spec = forecast.VARIANTS[ADJOINTS.get(name, name)]
        return spec.trained, ctl.Rule(method=spec.intervention, update="none" if name in CONTROLS else "blocks")
    if name in ("first", "second"):
        return NETWORK, ctl.Rule(update="blocks" if index == int(name == "second") else "none")
    update = dict(norm="constant", norm_cut="constant", opposite="opposite",
                  terminal="last", dense="dense").get(name, "blocks")
    return NETWORK, ctl.Rule(update=update, stop_history=name in ("cut", "norm_cut"))


def design(table: dict, windows: list, gpu: str) -> dict:
    spec = physical.design(table, windows, gpu)
    files = (Path(__file__), Path(ctl.__file__), ROOT/"analysis/mqr_jepa_adjoint_protocol.md",
             ROOT/"test_mqr_jepa_adjoint.py", ROOT/"test_mqr_jepa_adjoint_control.py",
             ROOT/"analysis/mqr_jepa_adjoint_control.py", ROOT/"analysis/mqr_jepa_imagined_control.py",
             physical.OUT/"receipts.json")
    def describe(entry: tuple) -> dict:
        training, rule = entry
        return dict(weights=training, **asdict(rule))
    spec.update(arms=list(ARMS), primary=PRIMARY,
                methods={k: [describe(setting(k, i)) for i in (0, 1)] for k in ARMS},
                code={**spec["code"], **{str(f.relative_to(ROOT)): e1.sha256_file(f) for f in files}},
                no_online_updates=True, limit=ctl.LIMIT, max_backward_per_solve=1)
    return spec


def values(plan: ctl.Plan) -> dict:
    return {k: v.detach().cpu().numpy() for k in FIELDS if (v := getattr(plan, k)) is not None}


class Solver:
    """Each call has only current and goal RGB, issued history and frozen weights."""
    def __init__(self, model, nets: dict, name: str, processor, scaler):
        self.model, self.nets, self.name = model, nets, name
        self.processor, self.scaler = processor, scaler
        self.logs = []

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, goal: np.ndarray, previous: np.ndarray) -> tuple:
        n = len(rgb)
        check(n > 0 and rgb.shape == goal.shape == (n, 224, 224, 3) and rgb.dtype == goal.dtype == np.uint8
              and previous.shape == (n,5,2) and previous.dtype == np.float32
              and np.isfinite(previous).all(), "Wrong solver observations")
        key, rule = setting(self.name, len(self.logs))
        info = {k: self.processor._prepare_info({"pixels": x[:, None]})["pixels"]
                for k,x in (("pixels",rgb), ("goal",goal))}
        info["action"] = torch.from_numpy(self.scaler.transform(previous.reshape(-1, 2)).reshape(n,1,10))
        call, handles = physical.camera.actor.budget(self.model)
        try:
            data = {k:x.to(fit.DEVICE) for k,x in info.items()}
            z = self.model.encode(dict(data))["emb"][:, -1]
            g = self.model._encode_goal(data)
            solution = ctl.solve(self.model, self.nets[key], z, g, data["action"][:, 0], rule)
        finally:
            for h in handles:
                h.remove()
        check([len(call[k]) for k in ("encoder", "predictor", "intent_actor", "action_encoder")] == [2,5,5,11]
              and [a[0][1] for a in call["predictor"]] == [1,2,3,3,3], "Extra model calls")
        path = torch.cat((z[:, None], g[:, None], solution.prediction), 1)
        log = values(solution)
        self.logs.append(log)
        commands = solution.actions.cpu().numpy()
        check(commands.shape == (n,5,10) and commands.dtype == np.float32
              and torch.isfinite(path).all() and (solution.gradient is None) == (rule.update == "none"),
              "Nonfinite predictions or extra backward")
        return dict(rgb=digest(rgb), goal=digest(goal), preceding=digest(previous), calls=call,
                    inputs={k: e1.array_digest(v) for k,v in info.items()}, plan=digest(commands),
                    latent=e1.array_digest(path), backward=int(solution.gradient is not None),
                    terms={k:digest(v) for k,v in log.items()}), commands


def check_step(x: dict, actions: np.ndarray, rule: ctl.Rule) -> None:
    """Check zero or descending moves and strict limits, separately for each trajectory."""
    a, loss, step = x["proposed"], x["loss"], x["step"]
    check(actions.shape == a.shape == step.shape == (len(a),5,10) and loss.shape == (len(a),)
          and (loss >= 0).all() and len(actions) > 0 and all(np.isfinite(v).all() for v in x.values())
          and (np.linalg.norm(step.reshape(-1,2).astype(float), axis=1) < ctl.LIMIT+1.e-7).all(),
          "Unexpected solver quantities")
    if rule.update == "none":
        check(not step.any() and "gradient" not in x and np.array_equal(a, actions), "Unexpected revision")
        return
    g = x["gradient"]
    check(g.shape == a.shape and np.array_equal(actions, a+step), "Incorrect action write")
    projection = step.reshape(len(a),5,5,2)
    if rule.update != "dense":
        check((projection == projection[:, :, :1]).all(), "Non-constant block")
    if rule.update == "last":
        check(not step[:, :-1].any(), "Early change in last-only arm")
    dot = np.sum(g.astype(float)*step, axis=(1,2))
    check(np.where(np.any(step != 0, axis=(1,2)), dot*(1 if rule.update == "opposite" else -1) > 0.,
                   dot == 0.).all(), "Wrong first-order direction")


def check_pair(name: str, meta: dict, x: dict, arrays: dict, rows: dict) -> None:
    check(np.array_equal(x["slots"], np.flatnonzero(x["stops"] > 25))
          and len(meta["calls"]) == 1+bool(len(x["slots"])), "Wrong observation count")
    for j, entry in enumerate(meta["calls"]):
        key = ("first", "second")[j]
        terms = {k:x[key+"_"+k] for k in entry["terms"]}
        check({k:digest(v) for k,v in terms.items()} == entry["terms"]
              and digest(x[key]) == entry["plan"], "Changed commands or derivative log")
        check_step(terms, x[key], setting(name, j)[1])
    if name == "frozen":
        return
    nominal = ADJOINTS.get(name, "frozen" if name == "off" else NETWORK)
    first = meta["calls"][0]
    check(np.array_equal(x["prefix"][:2], arrays["frozen"]["prefix"][:2])
          and first["inputs"] == rows["frozen"]["receipt"]["calls"][0]["inputs"], "Different initial input")
    if name not in CONTROLS:
        check(first["latent"] == rows[nominal]["receipt"]["calls"][0]["latent"]
              and np.array_equal(x["first_proposed"], arrays[nominal]["first"])
              and np.array_equal(x["first_loss"], arrays[nominal]["first_loss"]), "Changed nominal plan")
    if name in ("first", "second", "off"):
        ref = {"first":PRIMARY, "second":NETWORK, "off":"frozen"}[name]
        check(all(np.array_equal(x[k], arrays[ref][k]) for k in ("prefix", "first", "slots"))
              and first == rows[ref]["receipt"]["calls"][0], "Unexpected first solve")
        if len(meta["calls"]) > 1:
            check(meta["calls"][1]["inputs"] == rows[ref]["receipt"]["calls"][1]["inputs"],
                  "Changed replanning context")
        if name == "off":
            check(all(digest(v) == digest(arrays[ref][k]) for k,v in x.items()), "Direct not recovered")
    if name in ("cut", "norm_cut"):
        src = arrays[PRIMARY if name == "cut" else "norm"]
        check(np.array_equal(src["first_gradient"][:, 4], x["first_gradient"][:, 4]),
              "Stopping cross-write gradients affected final block")
        if name == "norm_cut":
            a, b = [np.linalg.norm(v["first_step"].astype(float).reshape(len(x["first"]),-1), axis=1)
                    for v in (src,x)]
            check(np.allclose(a,b,rtol=1.e-6,atol=1.e-8), "Unmatched update norms")
    if name == "opposite":
        check(np.array_equal(x["first_step"], -arrays[PRIMARY]["first_step"]), "Wrong mirrored control")


def collect(model, nets, processor, scaler, archive, pool, key: str, meta: dict,
            ref: dict, verify: bool, pilot: bool) -> dict:
    row = physical.baseline(key, meta)
    source = physical.camera.inputs(archive, row["starts"])
    stats = np.stack([scaler.mean_, scaler.scale_])
    check(row["starts"] == ref["origins"] and np.array_equal(stats, ref["scale"])
          and digest(source[-1]) == row["trace"]["initial_history_sha256"], "Misaligned origins")
    outputs, seen = {}, {}
    arms = ARMS if not pilot else ("frozen", NETWORK, "adjoint_frozen", PRIMARY, *EXTRA)
    for name in arms:
        solver = Solver(model, nets, name, processor, scaler)
        receipt, data = physical.fork(solver, source, meta["draw"], stats, pool)
        if name in CONTROLS:
            reference = ref["arms"][name]["arrays"]
            check({k:digest(v) for k,v in data.items()} == reference, "Prior control not recovered "+name)
        if name == "frozen":
            physical.check_baseline(row, receipt, data)
        for prefix, quantities in zip(("first", "second"), solver.logs):
            data.update({prefix+"_"+k:v for k,v in quantities.items()})
        check_pair(name, receipt, data, seen, outputs)
        info = dict(receipt=receipt)
        if not pilot:
            info["arrays"] = fit.retain(CACHE/key/(name+".npz"), data, verify)
            clips.save(OUT/key/(name+".json"), info, verify)
        outputs[name], seen[name] = info, data
        print("Checked adjoint fork", key, name, flush=True)
    return dict(origins=row["starts"], scale=stats.tolist(), arms=outputs)


def run(verify: bool, pilot: bool, workers: int) -> None:
    gpu = e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1 <= workers <= 12 and not (pilot and verify), "Invalid workers or replay request")
    table = physical.frames.groups()
    records, _, manifest = forecast.training()
    spec = design(table, manifest["windows"], gpu)
    original = read(physical.OUT/"receipts.json")
    _, processor = forecast.tokens.preprocess()
    if not pilot:
        clips.save(OUT/"design.json", spec, verify)
    panels = {}
    with h5py.File(clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scalers = physical.enc.scaling(archive, table)
        for w in TRAIN:
            model = fit.checkpoint(w, records["weights"][str(w)])
            nets = forecast.networks(w)
            frozen = [fit.hashes(m) for m in (model, *nets.values())]
            for key, meta in sorted(table.items()):
                if meta["weight"] != w or meta["panel"] not in PANELS:
                    continue
                panels[key] = collect(model, nets, processor, scalers[meta["panel"]], archive, pool,
                                      key, meta, original["cells"][key], verify, pilot)
                check(frozen == [fit.hashes(m) for m in (model, *nets.values())], "Changed weights")
                if pilot:
                    print("Verified adjoint pilot", key)
                    return
            del model, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(len(panels) == 36 and spec == design(physical.frames.groups(), manifest["windows"], gpu),
          "Incomplete or altered panel")
    clips.save(OUT/"receipts.json", dict(design=e1.sha256_file(OUT/"design.json"), cells=panels), verify)
    print("Verified adjoint controls", len(panels), len(ARMS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--verify", action="store_true")
    args.add_argument("--pilot", action="store_true")
    ns = parser.parse_args()
    run(ns.verify, ns.pilot, ns.workers)
