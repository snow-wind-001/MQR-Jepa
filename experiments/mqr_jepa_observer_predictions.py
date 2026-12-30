"""Submit measured-innovation forecasts and action readouts without opening any states."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_arrival_observer as study

fit, data, e1, ao, clips = study.fit, study.data, study.e1, study.ao, study.clips
PROTOCOL = ROOT/"analysis/mqr_jepa_observer_readout_protocol.md"
OUT = study.OUT/"submissions.json"


@dataclass(frozen=True)
class Branch:
    mode: str
    method: str = "keep"


BRANCHES = {**{m:Branch(m) for m in ao.MODES},
            **{"ring_"+k:Branch("ring", k) for k in ao.METHODS if k not in ("keep", "fixed")},
            **{"forecast_only_"+k:Branch("forecast_only", k) for k in ("uncalibrated", "swap")}}
BASES = ("fixed_joint", "fixed_z", "fixed_cls")
ARMS = (*BASES, *BRANCHES)


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, ROOT/"test_mqr_jepa_observer_predictions.py")
    return {str(p.relative_to(ROOT)):e1.sha256_file(p) for p in files}


def filename(weight: int, part: str) -> Path:
    return study.CACHE/f"submissions-{weight}-{part}.npz"


def networks(weight: int, book: dict) -> tuple[ao.Coordinates, dict]:
    """The same fitted objects serve all interventions without changing parameters."""
    saved = book["weights"][str(weight)]
    return study.restore(weight, "basis", saved["basis"]), {
        m:study.restore(weight, m, saved[m]) for m in ao.MODES}


def calibrated(c: ao.Coordinates, current: torch.Tensor, goal: torch.Tensor,
               current_cls: torch.Tensor, goal_cls: torch.Tensor) -> dict:
    """Compute fixed inverse controls using no new observations before the goal."""
    diff = goal-current
    return dict(fixed_joint=diff @ c.joint, fixed_z=diff[:, :c.width] @ c.z_only,
                fixed_cls=((goal_cls-current_cls)/c.scale_cls) @ c.cls_only)


def fold_check(net: ao.ArrivalObserver, d: torch.Tensor, raw: torch.Tensor, b: torch.Tensor,
               v: torch.Tensor, last: torch.Tensor) -> tuple[float, float]:
    """First compare in float64. Then compare to the ordinary command implementation."""
    d, raw, b, v, last = (t.double() for t in (d, raw, b, v, last))
    weight, bias = net.folded()
    inputs = torch.cat((d, raw, b, v/5., last), -1)
    pre = (inputs @ weight.T)+bias
    e = raw-b @ net.observation.weight.double().T-net.observation.bias.double()
    original = torch.cat((d, e, b, v/5., last), -1)
    ordinary = original @ net.read.weight.double().T+net.read.bias.double()
    out = lambda x: 5.*torch.tanh(torch.tanh(x) @ net.output.weight.double().T)
    return float((pre-ordinary).abs().max()), float((out(pre)-out(ordinary)).abs().max())


def connections(net: ao.ArrivalObserver, c: ao.Coordinates, values: dict) -> dict:
    """Use the command loss alone. Isolate any path from the first imagined step."""
    for p in net.parameters():
        check(not p.requires_grad, "Unexpected trainable parameters")
    with torch.enable_grad():
        prefix = {k:v[:16].clone() for k, v in values.items()}
        previous = prefix["imagined"].requires_grad_()
        forecast, decision = study.outputs(net, c, prefix)
        objective = (decision.total-prefix["target"]).square().mean()
        inputs = (previous, forecast.correction) if net.mode == "ring" else (previous,)
        # Forecast-only removes every command gradient. Use a leaf loss so the
        # negative control remains defined even when no input participates.
        grad = torch.autograd.grad(objective+previous.sum()*0., inputs, allow_unused=True)
        first = float(grad[0][:, 0].norm())
        check(first > 0 if net.mode == "ring" else first == 0., "Command gradient path changed")
        sample = dict(first=first, frozen=not any(p.requires_grad for p in net.parameters()))
        if net.mode == "ring":
            sample["head"] = float(grad[1].norm())
            check(sample["head"] > 0, "Missing forecast effect")
        return sample


def observed(c: ao.Coordinates, original: torch.Tensor, cls: torch.Tensor, prefix: torch.Tensor,
             known: torch.Tensor) -> dict:
    """Only the three boundary images, their original rollout and first 25 actions."""
    if (original.shape != cls.shape or original.shape != (len(known), 3, c.width)
            or known.shape != (len(known), 5, 10) or prefix.shape != (len(known), 5, c.width)):
        raise ValueError("Expect only observed inputs at t0, t25 and the goal")
    return dict(visual=c.represent(original, cls), cls=cls, known=known,
                imagined=(prefix-c.center_z)/c.scale_z)


@torch.no_grad()
def submit(c: ao.Coordinates, nets: dict, x: dict) -> tuple[dict, dict]:
    """Make every forecast before exposing the measured and goal representations."""
    vis, u = x["visual"], x["known"]
    check(set(x) == {"visual", "known", "imagined", "cls"}
          and vis.shape == (len(u), 3, 2*c.width) and x["cls"].shape == (len(u), 3, c.width),
          "Only t0, measured boundary, goal and executed history are allowed")
    first = vis[:, 0].clone()
    prior, rows = {}, {}
    for name, case in BRANCHES.items():
        net = nets[case.mode]
        prediction = net.forecast(first, x["imagined"], u, case.method)
        boundary = net.boundary(c, first, prediction, u, case.method)
        prior[name] = (prediction, boundary)
        if case.method == "keep" or case.method in ("reset", "swap", "current"):
            rows[name+"_forecast"] = prediction.predicted
    measured, goal, last = vis[:, 1], vis[:, 2], u[:, 4]
    totals = calibrated(c, measured, goal, x["cls"][:, 1], x["cls"][:, 2])
    report = {}
    for name, case in BRANCHES.items():
        net = nets[case.mode]
        forecast, boundary = prior[name]
        proposal = net.arrive(c, boundary, measured, goal, last, case.method)
        totals[name] = proposal.total
        if name == "ring":
            diff = goal-measured
            values = fold_check(net, diff, measured-forecast.baseline[:, -1], boundary.code,
                                proposal.past_error, last)
            check(max(values) < 1.e-10, "Prediction cannot be folded into joint readout")
            report["fold"] = list(values)
            report["norm_error"] = float((forecast.states.norm(dim=-1)-net.initial.norm()).abs().max())
            check(report["norm_error"] < 1.e-4 and torch.equal(totals["fixed_joint"], proposal.nominal),
                  "Lost orthogonal invariant or changed fixed map")
            w, bias = net.folded()
            xfold = torch.cat((diff, measured-forecast.baseline[:, -1], boundary.code,
                               proposal.past_error/5., last), -1).double()
            hidden = torch.tanh(xfold @ w.T+bias)
            inc = 5.*torch.tanh(hidden @ net.output.weight.double().T)
            report["folded_float32"] = float((proposal.increment-inc).abs().max())
            check(report["folded_float32"] < 1.e-4, "Unexpected numerical discrepancy")
    check(tuple(totals) == ARMS, "Invalid branch order")
    for other in ("raw_only", "neither"):
        check(torch.equal(rows[other+"_forecast"], rows["forecast_only_forecast"]),
              "Different isolated observation heads")
    rows["total"] = torch.stack(list(totals.values()), dim=1)
    check(all(torch.isfinite(t).all() for t in rows.values()), "Nonfinite forecast or command")
    return {k:t.cpu().numpy() for k, t in rows.items()}, report


def run(verify: bool, pilot: bool) -> None:
    gpu = fit.bind()
    book = study.records()
    design, raw, manifest = study.inputs()
    check(gpu == book["gpu"], "Wrong GPU")
    report = dict(gpu=gpu, code=versions(), training=e1.sha256_file(study.OUT/"training.json"),
                  arms=list(ARMS), recipes={k:asdict(v) for k, v in BRANCHES.items()}, records={})
    for w in TRAIN:
        c, nets = networks(w, book)
        row = report["records"][str(w)] = {}
        support = study.features(w, "fit", raw, manifest, True)
        values = study.representation(c, {k:v[:16].to(fit.DEVICE) for k, v in support.items()})
        row["fit_checks"] = {m:connections(nets[m], c, values) for m in ("ring", "forecast_only")}
        for part in (("fit",) if pilot else ("probe", "evaluation")):
            x = study.features(w, part, raw, manifest, pilot)
            rgb = [x[k][:, [0, 5, 10]].contiguous().to(fit.DEVICE) for k in ("original", "cls")]
            inputs = observed(c, *rgb, x["prefix"].to(fit.DEVICE),
                              x["command"][:, :5].contiguous().to(fit.DEVICE))
            tensors, algebra = submit(c, nets, inputs)
            if pilot:
                print("Checked observer wiring", len(tensors), len(ARMS), flush=True)
                return
            signed = fit.retain(filename(w, part), tensors, verify)
            row[part] = dict(signatures=signed, algebra=algebra, source=digest(x["command"].numpy()))
            print("Submitted arrival predictions", w, part, flush=True)
        check(all(fit.hashes(net) == book["weights"][str(w)][m]["final"] for m, net in nets.items()),
              "Changed observer weights")
    clips.save(OUT, report, verify)
    print("Verified observer submissions", len(TRAIN), len(ARMS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot)
