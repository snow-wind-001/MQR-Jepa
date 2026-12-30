"""Recompute command derivatives, route identities and paired rollout scores for PushT."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_adjoint_control as adjoint
from analysis import mqr_jepa_intervention_precision as precision
from analysis import mqr_jepa_motion_control as statistics
from analysis import mqr_jepa_patch_control as patch
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intervention_control as run

fit, sha, clips, base = run.fit, run.sha, run.clips, run.base
replay, reference = patch.replay, run.training.independent
PANELS = run.physical.PANELS
OUT = run.OUT/"outcomes.json"


def nominal(model, start: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    """Rebuild all five positions explicitly without any actor, hook or rollout_one_step."""
    z = start[:, None]
    for j in range(5):
        a = model.action_encoder(command[:, max(0, j-2):j+1].contiguous())
        history = z[:, -3:]
        hidden = model.predictor(history, a)
        y = model.pred_proj(hidden.flatten(0, 1)).reshape_as(history)
        if model.predict_residual:
            y = y + history
        z = torch.cat((z, y[:, -1:]), 1)
    return z[:, 1:]


def check_update(gradient: np.ndarray, energy: np.ndarray, decision: dict,
                 mode: str, command: np.ndarray, scale: np.ndarray) -> dict:
    """Recover the update, including the limiting step, in both coordinate systems."""
    raw, submitted, objective = (decision[k] for k in ("gradient", "step", "loss"))
    check(np.allclose(energy, objective, rtol=2.e-5, atol=2.e-5)
          and np.allclose(gradient, raw, rtol=4.e-5, atol=4.e-5), "Incorrect command derivative")
    m = adjoint.adjustment(raw, objective, mode)
    check(np.allclose(m, submitted, rtol=1.e-6, atol=1.e-8)
          and np.array_equal(command + submitted, decision["actions"]), "Wrong step")
    stats = adjoint.independent_steps(gradient, energy, mode, submitted)
    direction = raw.astype(float).reshape(len(raw), 5, 5, 2).mean(2)
    peak = np.linalg.norm(submitted.astype(float).reshape(len(raw), 25, 2), axis=-1).max(1)
    revised, old = [run.inverse_transform(x, scale) for x in (decision["actions"], command)]
    change = np.linalg.norm(revised.astype(float)-old, axis=-1)
    check((peak <= .2 + 1.e-6).all()
          and (np.sum(raw.astype(float)*submitted, (1, 2)) <= 1.e-12).all(), "Upward or oversize step")
    return dict(**stats, derivative_error=float(abs(gradient-raw).max()),
                projected_energy=(5*np.square(direction).sum((0, 2))).tolist(),
                capped=int((peak >= .2-1.e-6).sum()), peak_sum=float(peak.sum()),
                physical_peak_sum=float(change.max(1).sum()), physical_peak=float(change.max()),
                count=len(raw))


def identity(solutions: dict, term: np.ndarray, *, diagnostic: bool = False) -> dict:
    """Both identities apply to raw gradients only. Test before nonlinear gain clipping."""
    g = {k: v["gradient"].astype(float) for k,v in solutions.items() if "gradient" in v}
    mixed = g["ring"]-g["slope"]-g["value"]+g["backward"]
    via = g["ring"]-g["path"]-g["command"]+g["value"]
    native = precision.compare_routes(g, term)
    if not diagnostic:
        check(native["passed"], "Unexpected derivative route")
    check(np.max(abs(via)) < 5.e-5, "Unexpected derivative pathway")
    h = g["ring"] - g["cut"]
    check(abs(h[:, -1]).max() < 1.e-5, "History reached the last command")
    pieces = dict(full=g["ring"], history=h, value=g["value"]-g["backward"],
                  through_path=g["path"]-g["value"], explicit=g["command"]-g["value"],
                  mixed=mixed)
    components = {}
    for label, values in pieces.items():
        blocks = values.reshape(len(values), 5, 5, -1).mean(2)
        components[label] = dict(raw=np.square(values).sum((0, 2)).tolist(),
                                 projected=(5*np.square(blocks).sum((0, 2))).tolist())
    return dict(mixed_error=float(abs(mixed-term).max()), via_error=float(abs(via).max()),
                components=components, native=native)


@torch.enable_grad()
def derivatives(model, nets: dict, beta: torch.Tensor, views: dict, submitted: dict,
                scale: np.ndarray, *, segmented: bool = False) -> dict:
    """Differentiate reconstructed outputs against a single [B,5,A] command tensor."""
    run.validate(views, submitted)
    x, goal, u = [torch.as_tensor(views[k], device=beta.device) for k in ("start", "goal", "commands")]
    u = u.detach().clone().requires_grad_(True)
    p = nominal(model, x, u)
    check(np.array_equal(p.detach().cpu().numpy(), views["path"]), "Changed nominal path")
    last = p[:, -1]
    checks, target, local, legacy, old_term = {}, None, {}, {}, None
    for key, proposal in submitted.items():
        mode = "constant" if key in ("constant", "constant_cut") else "blocks"
        if key in ("direct", "backward"):
            y = last
        elif key == "scale":
            y = x + beta[-1].to(p)*(last-x)
        else:
            source = key if key in nets else "ring"
            operation = (key if key in ("reset", "swap") else
                         "cut" if key in ("cut", "constant_cut") else "keep")
            path = p.detach() if key == "command" else p
            commands = u.detach() if key == "path" else u
            net = nets[source]
            prediction, _ = reference.predict(x, path, commands, net.state_dict(), net.kind, operation)
            original = prediction[:, -1]-path[:, -1]
            if segmented:
                if key=="ring":
                    old_term, = torch.autograd.grad(original, u, original.detach(), retain_graph=True)
                # Keep a separate record of the original end-to-end reconstruction.
                y0 = (last + (original-original.detach()) if key=="slope" else
                      last + original.detach() if key=="value" else last+original)
                dy, = torch.autograd.grad(y0, u, y0.detach()-goal, retain_graph=True)
                delta = dy.cpu().numpy()-proposal["gradient"]
                old_step = adjoint.adjustment(dy.cpu().numpy(),
                    (.5*(y0.detach()-goal).square().sum(1)).cpu().numpy(), mode)
                legacy[key] = precision.row_errors(delta, 4.e-5*(1.+np.abs(proposal["gradient"]).astype(float)))
                legacy[key]["step_max"] = float(np.linalg.norm(
                    (old_step-proposal["step"]).astype(float).reshape(len(x), -1), axis=1).max())
                local[key] = precision.local(net, x, p, u, operation, goal)
                d = net(x, path, commands, operation).adjustment[:, -1]
            else:
                d = original
            if key == "ring":
                target, = torch.autograd.grad(d, u, d.detach(), retain_graph=True)
            if key == "slope":
                y = last + (d-d.detach())
            elif key == "value":
                y = last + d.detach()
            else:
                y = last + d
        end = y.detach()
        energy = (.5*(end-goal).square().sum(1)).cpu().numpy()
        gap = float(abs(end.cpu().numpy()-proposal["terminal"]).max())
        check(gap < 1.e-4 and np.allclose(energy, proposal["loss"], rtol=2.e-5, atol=2.e-5),
              "Incorrect terminal value: "+key)
        if key != "direct":
            gradient, = torch.autograd.grad(y, u, end-goal, retain_graph=True)
            checks[key] = check_update(gradient.cpu().numpy(), energy, proposal, mode, views["commands"], scale)
            checks[key]["terminal_error"] = gap
    check(target is not None, "Missing interaction")
    result = dict(routes=identity(submitted, target.cpu().numpy(), diagnostic=segmented), methods=checks)
    if segmented:
        check(old_term is not None, "Missing original mixed term")
        old = identity(submitted, old_term.cpu().numpy(), diagnostic=True)["native"]
        high = precision.high_precision(model, nets["ring"], views, submitted, nominal, adjoint.adjustment)
        result.update(local=local, original_derivatives=legacy, original_routes=old, double=high)
    return result

def records(meta: dict, origins: list, values: dict, errors: dict) -> list:
    check(set(values) == set(errors) == set(run.ARMS), "Missing branch")
    rows = [dict(weight=meta["weight"], draw=meta["draw"], slot=i, source=e, start=t, arms={})
            for i,(e,t) in enumerate(origins)]
    for name,item in values.items():
        first, peak, rms = replay.difference(item, values["frozen"])
        when, size, _ = replay.difference(item, values[run.PRIMARY])
        for i, row in enumerate(rows):
            n = int(item["stops"][i])
            baseline = values["frozen"]
            common = min(n, int(baseline["stops"][i]), 25)
            issued = item["sent"][i, :common].astype(float)-baseline["sent"][i, :common]
            row["arms"][name] = dict(stop=n, success=int(item["success"][i]), first=int(first[i]),
                common_first=common, live_first_peak=float(np.linalg.norm(issued, axis=1).max()),
                peak=float(peak[i]), rms=float(rms[i]), first_to_primary=int(when[i]),
                peak_to_primary=float(size[i]), issued=digest(item["sent"][i,:n]),
                final_error=errors[name][i].tolist())
    for a,b in (("direct", "frozen"), ("ring", "ring_only"), ("backward", "backward_only")):
        change = replay.difference(values[a], values[b])[0]
        check(np.all((change == 0) | (change > 25)), "Second planner changed first execution")
    return rows


@torch.no_grad()
def check_cell(model, processor, scale, modules: tuple, archive, pool, key: str, meta: dict,
               data: dict, pilot: bool) -> tuple:
    folder = (run.PILOT if pilot else run.CACHE/"native")/key
    origins = data["origins"]
    baseline = run.physical.baseline(key, meta)
    check(origins == baseline["starts"] and len(origins) == 100 and set(data["prefixes"]) == set(run.RULES)
          and set(data["arms"]) == set(run.ARMS), "Incorrect development cell")
    original = run.previous(key, origins)
    check(all(original["arms"][name] == data["arms"][k] for k,name in run.SHARED.items()),
          "Unmatched baseline")
    x, goal, private, past = replay.reconstruct(run.restricted.selected(archive, origins), origins)
    stats, limit = base.checked_input(baseline, scale, past)
    check(np.array_equal(stats, data["scale"]) and limit == data["limit"], "Wrong physical coordinates")
    obs, nets, beta = modules
    views = fit.retrieve(folder/"initial.npz", data["initial"])
    direct, masks = patch.vision.verify(model, processor, scale, x, goal, past, data["call"], views,
                                       obs.readers, run.old.STAGES)
    forecasts = {k: fit.retrieve(folder/("first_"+k+".npz"), item["first"])
                 for k,item in data["prefixes"].items()}
    info = derivatives(model, nets, beta, views, forecasts, stats, segmented=True)
    coefficients = base.motion.inputs()["coefficients"]
    results, residuals = {}, {}
    correction = 0.
    for prefix, rec in data["prefixes"].items():
        issued = run.inverse_transform(forecasts[prefix]["actions"], stats)
        if prefix == "direct":
            check(np.array_equal(issued, direct), "Changed first issued action")
        after = fit.retrieve(folder/("after_"+prefix+".npz"), rec["after"])
        slots = after["slots"]
        check(rec["calls"][0] == data["call"] and len(rec["calls"]) == 1+bool(len(slots)),
              "Missing replan")
        common = None
        for arm,(kind, late) in run.ARMS.items():
            if kind != prefix:
                continue
            item = results[arm] = fit.retrieve(folder/(arm+".npz"), data["arms"][arm])
            images, residuals[arm] = patch.delivery(private, meta["draw"], pool, issued, after, item)
            if arm == "frozen":
                run.physical.check_baseline(baseline, rec, dict(item, slots=slots, prefix=after["prefix"]))
            if not len(slots):
                continue
            history = issued[slots, -5:].copy()
            if common is None:
                nominal_plan, gap = patch.vision.verify(model, processor, scale, images, goal[slots], history,
                    rec["calls"][1], after, obs.readers, run.old.STAGES)
                common = images
                masks = max(masks, gap)
            check(np.array_equal(common, images), "Mismatched replanning RGB")
            error, _ = patch.validate_plan(after, "late" if late else "off", history, nominal_plan,
                                           item["plan"], coefficients, {}, limit)
            correction = max(correction, error)
    info.update(replan=correction, vision=masks)
    rows = records(meta, origins, results, residuals)
    # This previously verified treatment changes the nominal actor path. Keep separate.
    key_old = run.old.PRIMARY
    historical = fit.retrieve(run.old.CACHE/key/(key_old+".npz"), original["arms"][key_old])
    for row,v in zip(rows, historical["success"], strict=True):
        row["historical"] = int(v)
    return rows, info


def score(rows: list) -> dict:
    ordered = sorted(rows, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    check(len(ordered) == 1800 and all(set(r["arms"]) == set(run.ARMS) for r in rows), "Missing runs")
    counts = {k: replay.paired(ordered, k, "frozen") for k in run.ARMS}
    for k, item in counts.items():
        maxima = np.array([r["arms"][k]["live_first_peak"] for r in ordered])
        item.update(common_first_peak=float(maxima.mean()), changed_first=int((maxima > 0.).sum()))
    y = {k: np.array([r["arms"][k]["success"] for r in ordered], int).reshape(3, 600) for k in run.ARMS}
    comparisons = {}
    for name in run.ARMS:
        x = replay.paired(ordered, name, run.PRIMARY)
        d = y[run.PRIMARY]-y[name]
        sign = statistics.flips(d.sum(0).tolist())
        check(sign["net"] == int(d.sum()) == x["harmed"]-x["rescued"], "Changed pairing")
        first, peak = (np.array([r["arms"][name][field] for r in ordered]).reshape(d.shape)
                       for field in ("first_to_primary", "peak_to_primary"))
        comparisons[name] = dict(saved=x["harmed"], lost=x["rescued"], signs=sign, net=sign["net"],
            weights=d.sum(1).tolist(), changed=x["changed"], above_1e_minus4=x["above_1e_minus4"],
            first=x["first_step"], sensitivity=statistics.flips_by_action(d, first, peak),
            contrast=replay.contrast(d))
    former = np.array([r["historical"] for r in ordered], int).reshape(3, 600)
    comparisons_extra = {
        "interaction": y["ring"]-y["slope"]-y["value"]+y["backward"],
        "upweight": y["ring"]-y["uniform_ring"]-y["gru"]+y["uniform_gru"],
        "constant_cut": y["constant"]-y["constant_cut"],
        "without_late": y["ring_only"]-y["backward_only"],
        "with_late_interaction": y["ring"]-y["backward"]-y["ring_only"]+y["backward_only"],
        "against_old": y["ring"]-former,
    }
    extra = {k: dict(net=int(d.sum()), weights=d.sum(1).tolist(), contrast=replay.contrast(d))
             for k,d in comparisons_extra.items()}
    return dict(vs_frozen=counts, primary_minus=comparisons, extra=extra)


def complete(groups: dict) -> dict:
    check(set(groups) == set(PANELS) and len({r["source"] for rows in groups.values() for r in rows}) == 1200,
          "Overlapping or incomplete panels")
    scores = {k: score(rows) for k,rows in groups.items()}
    family = {p+"/"+k: scores[p]["primary_minus"][k]["signs"]["p"] for p in PANELS for k in run.MAIN}
    positive = {k: all(s["primary_minus"][k]["net"] > 0 for s in scores.values()) for k in run.ARMS}
    return dict(summary=scores, holm=statistics.paired.holm(family), positive_both=positive,
                candidate=positive["frozen"] and positive["backward"])


def audit(args) -> None:
    gpu = run.old.e1.bind_gpu()
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    table = run.frames.groups()
    spec = run.design(table, gpu)
    root = run.PILOT if args.pilot else run.OUT
    path = root/"receipts.json"
    rec = read(path)
    signature = sha(path)
    batches = run.keys(table, args.pilot)
    check(spec == read(root/"design.json") and rec["design"] == sha(root/"design.json")
          and set(rec["cells"]) == set(batches) and
          (args.pilot or read(root/"receipts.verified.json") == dict(record=signature)),
          "Missing parallel run")
    inventory, book = read(fit.tokens.OUT), run.training.verified(gpu)
    _, processor = fit.tokens.preprocess()
    logs, groups = {}, {k: [] for k in PANELS}
    with h5py.File(clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        scales = base.observer.cached.scaling(None, table)
        for w in TRAIN[:1] if args.pilot else TRAIN:
            model = fit.checkpoint(w, inventory["weights"][str(w)])
            nets = run.readers(w, gpu, book)
            old = run.fingerprints(model, nets)
            for k in batches:
                meta = table[k]
                if meta["weight"] != w:
                    continue
                cell = root/"cells"/(k+".json")
                check(sha(cell) == rec["cells"][k], "Different trajectory")
                panel = meta["panel"]
                rows, logs[k] = check_cell(model, processor, scales[panel], nets, archive, pool, k,
                                            meta, read(cell), args.pilot)
                groups[panel].extend(rows)
                check(run.fingerprints(model, nets) == old, "Changed parameters during audit")
                print("Rebuilt intervention control", k, flush=True)
            del nets, model
            gc.collect()
            torch.cuda.empty_cache()
    check(signature == sha(path) and run.design(run.frames.groups(), gpu) == spec, "Changed inputs")
    if not args.pilot:
        clips.save(OUT, dict(receipt=signature, design=rec["design"], records=groups, checks=logs,
                             **complete(groups)), args.verify)
        if args.verify:
            clips.save(OUT.with_suffix(".verified.json"), dict(record=sha(OUT)), False)
    print("Verified intervention controls", len(logs), len(run.ARMS), flush=True)


if __name__ == "__main__":
    audit(run.options(__doc__))
