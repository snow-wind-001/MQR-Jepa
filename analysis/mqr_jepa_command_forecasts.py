"""Rebuild each primed JEPA/actor call, then assess preregistered object forecasts."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motion_content as prior
from analysis import mqr_jepa_predictor_content as metrics
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_command_forecasts as run
from experiments import mqr_jepa_shape_lift as shape

fit, sha, train = run.fit, run.sha, run.train


def arrays(cache: Path, w: int, receipts: dict) -> dict:
    return {name:fit.retrieve(cache/f"{w}-{name}.npz", saved) for name,saved in receipts.items()}


@torch.no_grad()
def check_plan(model, net, name: str, z: torch.Tensor, past: torch.Tensor, u: torch.Tensor,
               data: dict) -> dict:
    """Override the memory input only. Actor's first command history is always intact."""
    start, goal = z[:, 0], z[:, 5]
    check(torch.equal(z, data["projected"]), "Labels leaked or changed projected images")
    scores = {}
    for condition, commands, submitted in (("given", u[:, :7], data["roll"]),
                                            ("chosen", data["issued"], data["plan"])):
        if name == "frozen":
            expected = train.old.original_roll(model, start, commands)
            check(torch.equal(expected, submitted), "Different native INTACT forecast")
        else:
            scores[condition] = run.checked.validate(model, net, start, commands, past, submitted,
                                                     run.EXTRA.get(name), run.policy(name))
    current, last = start, past
    for i in range(5):
        intent = model.goal_intent(current, goal, 5-i)
        expected = model.intent_actor.action_mean(current, intent, model.action_encoder(last[:, None])[:, -1])
        check(torch.equal(expected, data["issued"][:, i]), "Actor did not read its own corrected prediction")
        current, last = data["plan"][:, i], expected
    act = model.action_encoder(u[:, :4])
    for k, x in (("actor", data["roll"][:, :4]), ("response", z[:, 1:5])):
        expected = model.intent_actor.action_mean(x, goal[:, None]-x, act)
        check(torch.equal(expected, data[k]), "Changed teacher or actor reference")
    return scores


def validate(gpu: str, args, w: int, source: dict, book: dict, payload: dict,
             cache: Path, raw: dict) -> dict:
    panel = source["weights"][str(w)]
    model = fit.checkpoint(w, panel)
    nets = run.networks(w, args.pilot, book)
    data = fit.features(w, "fit" if args.pilot else "evaluation", panel, raw, bool(args.pilot))
    if args.pilot:
        data = {k:v[:64] for k,v in data.items()}
    n = 64 if args.pilot else 372
    check(payload["inputs"][str(w)] == {k:digest(v.numpy()) for k,v in data.items()} and
          data["original"].shape == (n, 8, 192), "Different forecast inputs")
    received = arrays(cache, w, payload["weights"][str(w)])
    run.consistent(received, n)
    audit = {}
    for name, saved in received.items():
        peak = {}
        for lo in range(0, n, fit.MICRO):
            s = slice(lo, lo+fit.MICRO)
            batch = {k:torch.as_tensor(val[s], device=fit.DEVICE) for k,val in saved.items()}
            z, p, u = (data[k][s].to(fit.DEVICE) for k in ("original", "previous", "command"))
            result = check_plan(model, nets[run.reader(name)], name, z, p[:, 0].contiguous(), u, batch)
            for key, row in result.items():
                for k,v in row.items():
                    field = key+"_"+k
                    peak[field] = max(peak.get(field, 0.), v)
        audit[name] = peak
        print("Rebuilt command forecasts", w, name, flush=True)
    return audit


def measure(data: dict, probe, truth: np.ndarray, u: np.ndarray) -> tuple[dict,dict]:
    z = data["projected"].astype(float)
    y = data["roll"].astype(float)
    err = probe.error(y, truth[:, 1:])
    err["geometry"] = .5*(err["object"]+err["yaw"])
    def diff(a, b):
        return ((a.astype(float)-b)**2).mean(-1)
    err["latent"] = diff(y, z[:, 1:])
    err["actor"] = diff(data["actor"], data["response"])
    err["imitation"] = diff(data["issued"], u[:, :5])
    err["plan_to_demo"] = diff(data["plan"], z[:, 1:6])
    scores = {k:x.mean(0).tolist() for k,x in err.items()}
    paired = {k:x[:, 4] for k,x in err.items() if x.shape[1] >= 5}
    paired["actor"] = err["actor"].mean(1)
    paired["imitation"] = err["imitation"].mean(1)
    return scores, paired


def compare(paired: dict) -> dict:
    check(set(paired) == set(map(str, TRAIN)), "Incomplete training weights")
    records = {}
    for alt in run.ARMS:
        if alt == "ring":
            continue
        result = records[alt] = {}
        for key in paired["0"]["ring"]:
            d = np.stack([paired[str(w)]["ring"][key] - paired[str(w)][alt][key] for w in TRAIN])
            check(d.shape == (3, 372) and np.isfinite(d).all(), "Unaligned paired scores")
            result[key] = metrics.contrast(d, seed=612037)
    return records


def scoring(cache: Path, inputs: dict, raw: dict, receipt: dict) -> dict:
    # The same designated probe population as the earlier public projection diagnostics.
    y, truth = (prior.prior.target(part, raw) for part in ("probe", "evaluation"))
    check(y.shape == (384, 8, 8) and truth.shape == (372, 8, 8), "Unknown labels")
    summary, paired, validation, rows = {}, {}, {}, {}
    for w in TRAIN:
        key = str(w)
        panel = inputs["weights"][key]
        x = fit.features(w, "probe", panel, raw)["original"].numpy()
        data = fit.features(w, "evaluation", panel, raw)
        u = data["command"].numpy()
        views = arrays(cache, w, receipt["weights"][key])
        # Reconstruct on CPU in the original normalization for a cross-implementation check.
        probe = metrics.StateProbe.fit(x, y)
        summary[key], paired[key], validation[key], rows[key] = {}, {}, {}, {}
        queries = [views["frozen"]["projected"]] + [
            np.concatenate((v["projected"][:, :1], v["roll"]), 1) for v in views.values()]
        def tensor(a):
            return torch.as_tensor(a, device=fit.DEVICE, dtype=torch.float64)
        pred, center, scale = shape.ridge(tensor(x), tensor(y), tensor(np.concatenate(queries)))
        predictions = pred.reshape(len(queries), len(truth), 8, 8)
        for i,(name, values) in enumerate(views.items(), 1):
            scores, individual = measure(values, probe, truth, u)
            summaries = {}
            for field, targets in (("roll", truth[:, 1:]), ("projected", truth)):
                query = values[field]
                estimate = predictions[i, :, 1:] if field == "roll" else predictions[0]
                residual = ((estimate-(tensor(targets)-center)/scale).square()
                            .reshape(*targets.shape[:2], 4, 2).mean(-1).cpu().numpy())
                direct = probe.error(query.astype(float), targets)
                reference = np.stack([direct[k] for k in ("pusher", "object", "yaw", "speed")], -1)
                err = float(np.max(abs(residual-reference)))
                check(err < 1.e-8, "Different GPU and reference state readouts")
                summaries[field] = err
            summary[key][name], paired[key][name], validation[key][name] = scores, individual, summaries
            rows[key][name] = {k:v.tolist() for k,v in individual.items()}
        check(summary[key]["frozen"] == summary[key]["off"], "Off control scores differ")
    return dict(summary=summary, contrasts=compare(paired), probe=validation, sources=rows,
                truth=digest(truth), labels=digest(y))


def audit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    book = run.approved(gpu, args.pilot)
    out, cache = run.folders(args.pilot)
    plan = run.design(gpu, args.pilot)
    receipt = train.rgb.verified(out/"receipts.json")
    check(sha(out/"design.json") == receipt["design"] and read(out/"design.json") == plan and
          set(receipt["weights"]) == set(map(str, plan["weights"])), "Invalid receipt or design")
    inputs, raw, _ = run.history.training()
    report = dict(receipt=sha(out/"receipts.json"), checks={})
    with sdpa_kernel_context("math"):
        for w in plan["weights"]:
            report["checks"][str(w)] = validate(gpu, args, w, inputs, book, receipt, cache, raw)
            gc.collect()
            torch.cuda.empty_cache()
    if not args.pilot:
        report.update(scoring(cache, inputs, raw, receipt))
    check(run.design(gpu, args.pilot) == plan and run.approved(gpu, args.pilot) == book and
          receipt == train.rgb.verified(out/"receipts.json"), "Sources changed during review")
    train.rgb.seal(out/"scores.json", report, args.verify)
    print("Verified primed forecast panels", len(report["checks"]), flush=True)


if __name__ == "__main__":
    audit(train.options())
