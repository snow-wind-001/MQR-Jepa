"""Verify the command-only warm state and every continued prediction without teacher images."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motion_training as base
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_command_seed as run

ref, fit, sha = base.ref, run.fit, run.sha
array = base.array


def weights(state: dict) -> dict:
    return {k.removeprefix("recurrent."): v.astype(float) for k,v in state.items()}


def initialise(past: np.ndarray, params: dict, mode: str) -> np.ndarray:
    """Independently calculate the initial h as complex rotations or a conventional GRU."""
    n = len(past)
    check(past.shape == (n, 10) and mode in (*run.seed.METHODS, "early", "late"),
          "Unknown prior mode")
    h = np.tile(params["initial"], (n, 1))
    if mode == "empty":
        return h
    u = past.astype(float).reshape(n, 5, 2)
    w = params["input.weight"][:, -10:]
    if mode == "flat":
        tokens = [np.tanh(4.*past.astype(float)@w.T)]
    else:
        # Collapse the five repeated copies analytically into two coefficients per row.
        q = np.tanh(4.*u@w.reshape(32, 5, 2).sum(1).T)
        if mode == "early":
            q[:, [1, 2]] = q[:, [2, 1]]
        if mode == "late":
            q[:, [3, 4]] = q[:, [4, 3]]
        if mode == "sum":
            tokens = [q.sum(axis=1)]
        else:
            keep = {"last":1, "recent":2}.get(mode, 5)
            tokens = q[:, -keep:].transpose(1, 0, 2)
    for token in tokens:
        h = ref.cell.recurrence(h, token, params, "gru" if mode == "gru" else "ring")
    return h


def independent(current: np.ndarray, u: np.ndarray, nominal: np.ndarray, past: np.ndarray,
                state: dict, mode: str, method: str) -> tuple:
    """Use the fixed pole, not the warm state, in the recurrent readout."""
    check(current.shape == nominal.shape and current.shape[:2] == u.shape[:2]
          and current.shape[0] == past.shape[0] and method in ("keep", "reset", "off"),
          "Unmatched correction history")
    params = weights(state)
    pole = np.broadcast_to(params["initial"], (len(u), 32))
    prior = initialise(past, params, mode)
    if method == "off":
        return nominal.astype(float), prior, 0.
    inputs = np.concatenate((current, 2.*(nominal.astype(float)-current), 4.*u), axis=2)
    q = np.tanh(ref.cell.linear(inputs, params, "input"))
    h = prior
    history = []
    for token in q.transpose(1, 0, 2):
        h = ref.writer(pole if method == "reset" else h, token, params, "gru" if mode == "gru" else "ring")
        history.append(h)
    memory = np.stack(history, 1)
    features = np.concatenate((q, memory - pole[:, None]), axis=-1)
    drift = 0.
    if mode != "gru":
        norms = np.linalg.norm(np.concatenate((prior[:, None], memory), axis=1), axis=2)
        drift = float(abs(norms - np.linalg.norm(pole[0])).max())
        check(drift < 1.e-10, "Loss of orthogonality in independent recurrence")
    return nominal + ref.cell.linear(features, params, "output"), prior, drift


@torch.no_grad()
def validate(model, reader, start: torch.Tensor, u: torch.Tensor, past: torch.Tensor,
             prediction: torch.Tensor, intervention: str | None = None, method: str = "keep") -> dict:
    current = torch.cat((start[:, None], prediction[:, :-1]), 1)
    nominal = base.nominal(model, current, u)
    expected, prior, drift = independent(array(current), array(u), array(nominal), array(past),
                                          fit.state(reader), intervention or reader.mode, method)
    view = reader.for_history(past, intervention)
    h = view.initial_state(len(u)).h
    init = ref.deviation(array(h), prior, 2.e-5, "initial memory")
    err = ref.deviation(array(prediction), expected, 2.e-5, "command-conditioned predictions")
    check(torch.equal(view.imagine(model, start, u, method), prediction), "FP32 forecast does not replay")
    return dict(initial=init, correction=err, norm=drift)


def first_step(model, data: tuple, ids: list, w: int, name: str, record: dict) -> dict:
    """Rebuild the first update, cross-check losses and independently sum gradients."""
    net = run.network(w, name, fit.DEVICE)
    check(fit.hashes(net) == record["initial"], "Different initial weights")
    z, u, past = (x[ids[0].to(x.device)] for x in data)
    pred = run.old.original_roll(model, z[:, 0], u[:, :7])
    losses = base.upstream_loss(model, z, u, pred, torch.zeros_like(pred), False)
    view = net.for_history(past)
    live = view.imagine(model, z[:, 0], u[:, :7])
    check(torch.equal(pred, live), "First update changed the rollout before learning")
    loss, _ = run.old.pm.objective(model, z, u, live, torch.zeros_like(pred), auxiliary=False)
    loss.backward()
    first = record["trace"][0]
    gap = max(abs(v-first[k]) for k,v in losses.items())
    gradients = {k:float(v.grad.norm()) for k,v in net.named_parameters()}
    check(gradients == first["gradients"] and gap < 1.e-5 and first["submitted"] == digest(array(pred)),
          "First gradients, predictions or objective changed")
    return dict(initial_loss=gap, common=digest(array(pred)))


@torch.no_grad()
def deployment(model, reader, data: tuple, record: dict) -> dict:
    z, u, previous = (x[:64] for x in data)
    past = previous.contiguous()
    view = reader.for_history(past)
    expected = run.old.original_roll(model, z[:, 0], u[:, :7])
    prediction = view.imagine(model, z[:, 0], u[:, :7])
    check(digest(array(prediction)) == record["after"]["live"] and
          digest(array(expected)) == record["before"]["live"] == record["before"]["frozen"] ==
          record["after"]["frozen"] and torch.equal(expected, view.imagine(model, z[:, 0], u[:, :7], "off")),
          "Different rollout or frozen reference")
    stats = validate(model, reader, z[:, 0], u[:, :7], past, prediction)
    past_plan = view.plan(model, z[:, 0], z[:, 5], past)
    off_plan = view.plan(model, z[:, 0], z[:, 5], past, method="off")
    check(torch.equal(past_plan.actions[:, 0], off_plan.actions[:, 0]) and
          torch.equal(past_plan.prediction, view.imagine(model, z[:, 0], past_plan.actions)),
          "Corrupted first actor input or command prefix")
    stats["issued"] = validate(model, reader, z[:, 0], past_plan.actions, past, past_plan.prediction)
    if reader.mode == "ring":
        intervention = reader.for_history(past, "early")
        delta = (view.initial_state(len(past)).h - intervention.initial_state(len(past)).h).norm()
        check(delta > 0., "Atom order was ignored")
        stats["early_change"] = float(delta)
    return stats


def audit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    root, cache = run.paths(args.pilot)
    design = run.design(gpu, args.pilot)
    book = run.rgb.verified(root/"training.json")
    check(design == read(root/"design.json") and sha(root/"design.json") == book["design"] and
          set(book["weights"]) == set(map(str, design["weights"])), "Missing trained weights")
    inputs, raw, _ = run.old.history.training()
    original = run.previous.trained(gpu)
    results = {}
    with sdpa_kernel_context("math"):
        for w in design["weights"]:
            panel = inputs["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            frozen = fit.hashes(model)
            data = run.data_for(w, panel, raw, args.pilot)
            entry = book["weights"][str(w)]
            ids = [torch.arange(64)]*2 if args.pilot else base.order(w, entry["order"])
            check(run.sources(data, ids) == {k:v for k,v in entry.items() if k != "fits"} and
                  set(entry["fits"]) == set(run.seed.METHODS), "Changed training data")
            reports = results[str(w)] = {}
            for name in run.seed.METHODS:
                path = root/f"{w}-{name}.json"
                for stage in ("first", "second"):
                    check(read(root/stage/path.name) == dict(design=book["design"], record=sha(path)),
                          "Unverified individual training")
                net, record = run.restore(root, cache, w, name, book)
                if name == "empty" and not args.pilot:
                    prior, _ = run.old.parameters(w, "plain_ring", original)
                    check(prior == record, "Mismatched no-history control")
                trace = base.validate_trace(record, ids, record["name"])
                first = first_step(model, data, ids, w, name, record)
                info = deployment(model, net, data, record)
                reports[name] = dict(**trace, **first, deployment=info)
                check(fit.hashes(model) == frozen and all(p.grad is None for p in model.parameters()),
                      "Changed reference model")
                print("Rebuilt command memory training", w, name, flush=True)
            del model, data, net
            gc.collect()
            torch.cuda.empty_cache()
    check(design == run.design(gpu, args.pilot) and book == run.rgb.verified(root/"training.json"),
          "Changed while auditing")
    run.rgb.seal(root/"checks.json", dict(source=sha(root/"training.json"), weights=results), args.verify)
    print("Verified command memory training checks", len(results), flush=True)


if __name__ == "__main__":
    audit(run.options())
