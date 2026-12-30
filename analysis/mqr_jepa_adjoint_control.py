"""Independent action Jacobian, simulator and stopping check of the one-backward intervention."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_imagined_control as matched
from analysis import mqr_jepa_predictor_control as replay
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_adjoint_control as study

fit, e1, forecast = study.fit, study.e1, study.forecast
OUT = study.OUT/"outcomes.json"
PRIMARY = study.PRIMARY


@torch.inference_mode(False)
@torch.enable_grad()
def derivative(model, net, start: torch.Tensor, target: torch.Tensor, actions: torch.Tensor,
               rule) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate a single prescribed command sequence, never calling the actor."""
    g = target.detach().clone()
    sequence = actions.detach().clone().requires_grad_(True)
    z = start.detach().clone()[:, None]
    state = net.initial_state(len(z))
    for j in range(5):
        if j > 0 and rule.stop_history:
            state = replace(state, h=state.h.detach())
        next_z, state = net.advance(model, z, sequence[:, :j+1], state, rule.method)
        z = torch.cat((z, next_z[:, None]), 1)
    slope, = torch.autograd.grad(z[:, -1], (sequence,), grad_outputs=z[:, -1].detach()-g)
    return z[:, 1:].detach(), slope


def adjustment(b: np.ndarray, objective: np.ndarray, mode: str) -> np.ndarray:
    """Independent implementation of the direction and trust limit, one plan at a time."""
    x = b.astype(float).reshape(len(b), 5, 5, -1)
    result = np.zeros_like(x)
    for i, current in enumerate(x):
        if mode != "dense":
            current = np.broadcast_to(current.sum(1, keepdims=True)/5., current.shape).copy()
        if mode == "last":
            current[:-1] = 0.
        energy = np.linalg.norm(current)**2
        if energy <= 1.e-12 or not objective[i] > 0:
            continue
        eta = (.2/np.sqrt(energy) if mode == "constant" else objective[i]/(2.*energy))
        peak = np.linalg.norm(current, axis=-1).max()
        eta = min(eta, .2/peak)
        result[i] = eta*current if mode == "opposite" else -eta*current
    return result.reshape(b.shape).astype(b.dtype)


def independent_steps(slope: np.ndarray, objective: np.ndarray, mode: str,
                      submitted: np.ndarray) -> dict:
    """Check the normalized update, including threshold crossings, from a second derivative implementation."""
    step = adjustment(slope, objective, mode)
    a, b = (t.reshape(len(t), -1).astype(float) for t in (step, submitted))
    na, nb = (np.linalg.norm(x, axis=1) for x in (a, b))
    active = na > 0.
    check(np.array_equal(active, nb > 0.), "Independent derivative crossed the zero-step boundary")
    gap = np.linalg.norm(a-b, axis=1)
    cosine = np.divide((a*b).sum(1), na*nb, out=np.ones_like(na), where=active)
    check(np.isfinite(gap).all() and np.isfinite(cosine).all()
          and (gap <= 1.e-7+1.e-4*nb).all() and (cosine >= 1.-1.e-7).all(),
          "Independently derived direction or step length disagrees")
    return dict(zero_steps=int((~active).sum()), max_step_l2_gap=float(gap.max()),
                min_step_cosine=float(cosine.min()), max_length_gap=float(abs(na-nb).max()))


class Checker:
    """Check the nominal plan and derivative before reconstructing any revised action."""
    def __init__(self, name: str, nets: dict, submitted: dict, meta: dict):
        self.name, self.nets = name, nets
        self.submitted = submitted
        self.meta = meta
        self.diagnostics = []

    def plan(self, model, start, goal, previous, *, method):
        index = len(self.diagnostics)
        check(method == self.name and index < len(self.meta["calls"]), "Unexpected plan")
        key, rule = study.setting(method, index)
        prefix = ("first", "second")[index]
        net = self.nets[key]
        nominal = net.plan(model, start, goal, previous, method=rule.method)
        action = nominal.actions.cpu().numpy()
        loss = .5*(nominal.prediction[:, -1]-goal).square().sum(1).cpu().numpy()
        check(np.array_equal(action, self.submitted[prefix+"_proposed"])
              and np.array_equal(loss, self.submitted[prefix+"_loss"]), "Nominal policy drift")
        score = dict(backward=int(rule.update != "none"), n=len(start))
        check(self.meta["calls"][index]["backward"] == score["backward"], "Wrong backward budget")
        if rule.update == "none":
            self.diagnostics.append(score)
            return nominal
        values, slope = derivative(model, net, start, goal, nominal.actions, rule)
        gradient = self.submitted[prefix+"_gradient"]
        independent = slope.cpu().numpy()
        check(torch.equal(values, nominal.prediction) and np.allclose(gradient, independent, atol=1.e-5, rtol=1.e-5),
              "Action derivative mismatch")
        step = adjustment(gradient, loss, rule.update)
        stored = self.submitted[prefix+"_step"]
        check(np.allclose(step, stored, atol=1.e-8, rtol=1.e-6)
              and np.array_equal(action+stored, self.submitted[prefix]), "Wrong delivered command")
        score.update(independent_steps(independent, loss, rule.update, stored))
        revised = nominal.actions+torch.as_tensor(stored, device=start.device)
        directional = np.sum(gradient.astype(float)*stored, axis=(1,2))
        peak = np.linalg.norm(stored.astype(float).reshape(len(stored),25,2), axis=2).max(1)
        score.update(derivative_error=float(abs(independent-gradient).max()),
                     correction_error=float(abs(step-stored).max()),
                     derivative_energy=np.square(gradient.astype(float)).sum((0,2)).tolist(),
                     step_energy=np.square(stored.astype(float)).sum((0,2)).tolist(),
                     capped=int((peak >= .2-1.e-6).sum()), before=float(loss.astype(float).sum()),
                     linear=float(directional.sum()))
        # Extra calls below are audit only, after submitted trajectories have been closed.
        if index == 0 and method in ("adjoint_frozen", PRIMARY):
            end = net.imagine(model, start, revised, rule.method)[:, -1]
            after = .5*(end-goal).square().sum(1).cpu().numpy()
            score.update(after=float(after.astype(float).sum()), lower=int((after < loss).sum()),
                         change=(after.astype(float)-loss).tolist())
        self.diagnostics.append(score)
        return fit.pf.Plan(nominal.prediction, revised)


def records(batch: dict, outcomes: dict, meta: dict, origins: list) -> list:
    rows = [dict(weight=meta["weight"], draw=meta["draw"], slot=i, source=s, start=t, arms={})
            for i,(s,t) in enumerate(origins)]
    for name, values in batch.items():
        first, peak, rms = replay.difference(values, batch["frozen"])
        index, effect, _ = replay.difference(values, batch[PRIMARY])
        for i, row in enumerate(rows):
            t = int(values["stops"][i])
            row["arms"][name] = dict(stop=t, success=int(values["success"][i]), first=int(first[i]),
                                      peak=float(peak[i]), rms=float(rms[i]),
                                      issued=digest(values["sent"][i,:t]), first_to_primary=int(index[i]),
                                      peak_to_primary=float(effect[i]), final_error=outcomes[name][i].tolist())
    return rows


def verify_cell(model, nets, processor, scaler, archive, pool, key: str, meta: dict,
                cell: dict, reference: dict) -> tuple:
    base = study.physical.baseline(key, meta)
    check(base["starts"] == cell["origins"] == reference["origins"]
          and np.array_equal(cell["scale"], np.stack([scaler.mean_, scaler.scale_])),
          "Changed task source or action scale")
    source = replay.reconstruct(archive, cell["origins"])
    inputs, errors, checks = {}, {}, {}
    for name in study.ARMS:
        info = cell["arms"][name]
        check(read(study.OUT/key/(name+".json")) == info, "Receipt changed")
        x = fit.retrieve(study.CACHE/key/(name+".npz"), info["arrays"])
        rec = info["receipt"]
        if name == "frozen":
            study.physical.check_baseline(base, rec, x)
        if name in study.CONTROLS:
            ref = reference["arms"][name]["arrays"]
            check(all(digest(x[k]) == v for k,v in ref.items()), "Mismatched no-backward control")
        study.check_pair(name, rec, x, inputs, cell["arms"])
        spec = SimpleNamespace(projector=False, intervention=name)
        verifier = Checker(name, nets, x, rec)
        errors[name] = replay.replay(model, verifier, spec, source, rec, x, processor, scaler, meta["draw"], pool)
        check(len(verifier.diagnostics) == len(rec["calls"]), "Missed a solve")
        inputs[name] = x
        checks[name] = verifier.diagnostics
    for i in ("gradient", "step"):
        a, b = [inputs[k]["first_"+i].astype(float) for k in (PRIMARY, "cut")]
        checks["stop_"+i] = dict(energy=np.square(a).sum((0,2)).tolist(),
                                 difference=np.square(a-b).sum((0,2)).tolist(),
                                 changed=int(np.any(a!=b, axis=(1,2)).sum()))
    full = inputs[PRIMARY]["first_gradient"].astype(float)
    for name in (PRIMARY, "cut", "norm", "norm_cut"):
        d = inputs[name]["first_step"].astype(float)
        dot = np.sum(full*d, axis=(1,2))
        checks[name][0].update(complete_derivative=float(dot.sum()), positive=int((dot > 0.).sum()))
    return records(inputs, errors, meta, cell["origins"]), checks


def summarize(rows: list, diagnostics: list) -> dict:
    summary = {k:{a:replay.paired(rows, a, k) for a in study.ARMS} for k in ("frozen", PRIMARY)}
    summary["paired"] = {a:matched.stage_effect(rows, a, k) for a,k in study.ADJOINTS.items()}
    for a,b in (("norm","norm_cut"), (PRIMARY,"cut"), (PRIMARY,"adjoint_frozen"),
                (PRIMARY,"first"), (PRIMARY,"second"), ("first", study.NETWORK), ("second", study.NETWORK)):
        summary["paired"][a+"_minus_"+b] = matched.stage_effect(rows,a,b)
    # The matched-stage checks above enforce one complete common 3 x 600 origin grid.
    ordered = sorted(rows, key=lambda r:(r["weight"], r["draw"], r["slot"]))
    def indicators(name: str, early: bool) -> np.ndarray:
        return np.array([int(r["arms"][name]["success"] and (not early or r["arms"][name]["stop"] <= 25))
                         for r in ordered]).reshape(3,600)
    for title, early in (("first_plan", True), ("full_episode", False)):
        base, bare, ring, adj, first = (indicators(m, early)
                                       for m in ("frozen", "adjoint_frozen", study.NETWORK, PRIMARY, "first"))
        if early:
            check(np.array_equal(adj, first), "Changed first-plan successes")
        summary[title] = dict(first_only=replay.contrast(first-ring),
                              interaction=replay.contrast((adj-ring)-(bare-base)))
    stats = summary["derivatives"] = {}
    for name in study.ARMS:
        terms = [x for d in diagnostics for x in d[name] if x["backward"]]
        if not terms:
            continue
        stats[name] = dict(examples=sum(x["n"] for x in terms),
                           zero_steps=sum(x["zero_steps"] for x in terms),
                           max_step_l2_gap=max(x["max_step_l2_gap"] for x in terms),
                           max_length_gap=max(x["max_length_gap"] for x in terms),
                           min_step_cosine=min(x["min_step_cosine"] for x in terms),
                           max_gradient_gap=max(x["derivative_error"] for x in terms),
                           max_step_gap=max(x["correction_error"] for x in terms),
                           directional_change=sum(x["linear"] for x in terms),
                           capped=sum(x["capped"] for x in terms))
        if name in (PRIMARY, "cut", "norm", "norm_cut"):
            first = [x[name][0] for x in diagnostics]
            stats[name].update(complete_derivative=sum(x["complete_derivative"] for x in first),
                               positive=sum(x["positive"] for x in first))
        if name not in ("adjoint_frozen", PRIMARY):
            continue
        terms = [x[name][0] for x in diagnostics]
        check(sum(x["n"] for x in terms) == len(rows) == 1800, "Unequal starting denominator")
        delta = np.concatenate([x["change"] for x in terms])
        sr = study.ADJOINTS[name]
        flips = np.array([r["arms"][name]["success"]-r["arms"][sr]["success"] for r in rows])
        stats[name]["terminal"] = dict(mean_before=sum(x["before"] for x in terms)/(1800*96),
                                       mean_after=sum(x["after"] for x in terms)/(1800*96),
                                       lower=int((delta < 0.).sum()),
                                       cells={f"{v}_{j}":int(((flips == j) & ((delta < 0.) == v)).sum())
                                              for v in (False,True) for j in (-1,0,1)})
    for k in ("stop_step","stop_gradient"):
        v = [x[k] for x in diagnostics]
        summary[k] = dict(energy=np.sum([x["energy"] for x in v], 0).tolist(),
                          difference=np.sum([x["difference"] for x in v], 0).tolist(),
                          changed=sum(x["changed"] for x in v))
    return summary


@torch.no_grad()
def audit(verify: bool, workers: int) -> None:
    gpu = e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1 <= workers <= 12, "Wrong process count")
    table = study.physical.frames.groups()
    receipts, _, manifest = forecast.training()
    spec = study.design(table, manifest["windows"], gpu)
    path = study.OUT/"receipts.json"
    source = e1.sha256_file(path)
    report = read(path)
    ref = read(study.physical.OUT/"receipts.json")
    expected = {k for k,v in table.items() if v["panel"] in study.PANELS}
    check(read(study.OUT/"design.json") == spec and report["design"] == e1.sha256_file(study.OUT/"design.json")
          and set(report["cells"]) == expected and len(expected) == 36
          and all(set(v["arms"]) == set(study.ARMS) for v in report["cells"].values()), "Incomplete panel")
    _, processor = forecast.tokens.preprocess()
    results = {p:[] for p in study.PANELS}
    notes = {}
    with h5py.File(study.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scalers = study.physical.enc.scaling(archive, table)
        for w in TRAIN:
            model = fit.checkpoint(w, receipts["weights"][str(w)])
            nets = forecast.networks(w)
            frozen = [fit.hashes(m) for m in (model, *nets.values())]
            for key in sorted(expected):
                info = table[key]
                if info["weight"] == w:
                    p = info["panel"]
                    rows, notes[key] = verify_cell(model, nets, processor, scalers[p], archive, pool, key,
                                                   info, report["cells"][key], ref["cells"][key])
                    results[p].extend(rows)
                    print("Replayed adjoint", key, flush=True)
            check(frozen == [fit.hashes(m) for m in (model, *nets.values())], "Model updates in scoring")
            del model, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == study.design(study.physical.frames.groups(), manifest["windows"], gpu)
          and e1.sha256_file(path) == source, "Control data changed")
    summary = {p:summarize(rows, [v for k,v in notes.items() if table[k]["panel"] == p])
               for p,rows in results.items()}
    passed = all(v["frozen"][PRIMARY]["contrast"]["mean"] > 0. for v in summary.values())
    study.clips.save(OUT,dict(receipts=source, design=report["design"], records=results, audit=notes,
                             primary=PRIMARY, summary=summary, positive_both=passed),verify)
    print("Verified adjoint outcomes", len(study.ARMS), sum(map(len, results.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    audit(options.verify, options.workers)
