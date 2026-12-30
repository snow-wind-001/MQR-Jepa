"""Submit forecasts on the withheld PushT clips without reading any state labels."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read, digest
from experiments import mqr_jepa_predictor_fusion as fit

pf, clips, tokens, e1 = fit.pf, fit.clips, fit.tokens, fit.e1
OUT = clips.OUT/"forecasts.json"
CACHE = clips.CACHE/"forecasts"
PROTOCOL = ROOT/"analysis/mqr_jepa_predictor_evaluation_protocol.md"


@dataclass(frozen=True)
class Variant:
    trained: str
    intervention: str = "keep"
    projector: bool = True
    stimulation: str = "actual"


VARIANTS = {
    "frozen": Variant("frozen"), "shrink": Variant("shrink"),
    **{m: Variant(m) for m in fit.RECIPES},
    **{"multi_ring_"+m: Variant("multi_ring", m) for m in ("swap", "reset", "current", "off")},
    **{f"project_{m}_reg_{kind}": Variant(f"project_{m}_reg",
                                         "off" if kind != "no_projection" else "keep",
                                         kind == "no_prediction")
       for kind in ("no_prediction", "no_projection", "both_off") for m in ("ring", "linear")},
    **{f"{net}_{cmd}": Variant(net, stimulation=cmd)
       for net in ("multi_ring", "frozen")
       for cmd in ("neutral", "mean", "reverse", "mismatch")},
}


def versions() -> dict:
    return {**fit.sources(), "protocol": e1.sha256_file(PROTOCOL),
            "forecast": e1.sha256_file(Path(__file__)), "weights": e1.sha256_file(fit.OUT)}


def training() -> tuple[dict, dict, dict]:
    """Require the complete training inventory. Do not select models on scores."""
    fitted = read(fit.OUT)
    source = clips.OUT/"fit_design.json"
    setup = read(source)
    design, raw = tokens.records()
    receipts = read(tokens.OUT)
    check(fitted["design"] == e1.sha256_file(source) and setup["code"] == fit.sources()
          and setup["tokens"] == e1.sha256_file(tokens.OUT)
          and setup["sources"] == design["windows"][:4096]
          and setup["recipes"] == {k: asdict(v) for k, v in fit.RECIPES.items()},
          "Training inputs changed")
    for w in TRAIN:
        data = fitted["report"][str(w)]
        check(set(data["methods"]) == set(fit.RECIPES)
              and data["weights"] == receipts["weights"][str(w)]["weights"], "Incomplete training")
        for name, expected in data["methods"].items():
            check(e1.sha256_file(clips.OUT/"fit"/f"{w}-{name}.json") == expected, "Changed fit receipt")
    return receipts, raw, design


def networks(weight: int) -> dict:
    original = {m: pf.PredictorFusion(m).to(fit.DEVICE).eval() for m in ("frozen", "shrink")}
    return {**original, **{m: fit.restore(weight, m, read(clips.OUT/"fit"/f"{weight}-{m}.json"))
                           for m in fit.RECIPES}}


def stimulate(a: torch.Tensor, mode: str, scale: dict) -> torch.Tensor:
    """Fixed diagnostic interventions. The rollout sees exactly the resulting sequence."""
    if mode == "actual":
        return a
    if mode == "mean":
        return torch.zeros_like(a)
    if mode == "neutral":
        zero = -a.new_tensor(scale["mean"])/a.new_tensor(scale["std"])
        return zero.repeat(a.shape[0], a.shape[1], 5)
    if mode == "reverse":
        return torch.cat((a[:, :5].flip(1), a[:, 5:]), 1)
    if mode == "mismatch":
        return torch.roll(a, 1, 0)
    raise ValueError("Unknown stimulus")


@torch.inference_mode()
def submit(model, net, spec: Variant, data: dict, scale: dict) -> dict:
    """Forecast in closed recurrence. All true post-start frames stay out of the predictor."""
    actions = stimulate(data["command"][:, :-1], spec.stimulation, scale)
    result = []
    for i in range(0, len(actions), fit.MICRO):
        group = slice(i, i+fit.MICRO)
        command = actions[group].to(fit.DEVICE)
        previous = data["previous"][group, 0].to(fit.DEVICE)
        cls = data["cls"][group].to(fit.DEVICE)
        # Use the very same frozen coordinates, including in the off interventions.
        old = data["original"][group].to(fit.DEVICE)
        project = net.projection is not None and spec.projector
        start = old[:, 0]+net.projection(cls[:, 0]) if project else old[:, 0]
        trajectory = net.imagine(model, start, command, spec.intervention)
        stored = {"roll": trajectory}
        if spec.stimulation == "actual":
            # Only the standard Direct plan receives the target image.
            goal = old[:, 5]+net.projection(cls[:, 5]) if project else old[:, 5]
            plan = net.plan(model, start, goal, previous, method=spec.intervention)
            replay = net.imagine(model, start, plan.actions, spec.intervention)
            check(torch.equal(plan.prediction, replay), "Incorrect closed plan recurrence")
            # Score actor queries after submitting the forecast. Never replace rollout states.
            actor = pf.response(model, trajectory[:, :4], goal, command[:, :4])
            actual = old+net.projection(cls) if project else old
            teacher = pf.response(model, actual[:, 1:5], goal, command[:, :4])
            stored.update(actor=actor, response=teacher, issued=plan.actions,
                          plan=plan.prediction, projected=actual)
        result.append({k: v.cpu().numpy() for k, v in stored.items()})
    return {k: np.concatenate([row[k] for row in result]) for k in result[0]}


def check_behavior(rows: dict) -> None:
    """Detect test leakage or an apparent gain introduced before the writer can act."""
    for name, data in rows.items():
        spec = VARIANTS[name]
        check(data["roll"].shape == (372, 7, 192) and all(np.isfinite(v).all() for v in data.values()),
              "Non-finite or incomplete forecast")
        if spec.stimulation != "actual":
            continue
        training = fit.RECIPES.get(spec.trained)
        if training is None or not training.projector or not spec.projector:
            check(np.array_equal(data["issued"][:, 0], rows["frozen"]["issued"][:, 0]),
                  "Predictions changed first action")
    for name in ("multi_ring_off", "project_ring_reg_both_off", "project_linear_reg_both_off"):
        check(all(np.array_equal(rows[name][k], v) for k, v in rows["frozen"].items()),
              "Prediction or projection disable does not recover Direct")
    a, b = rows["multi_ring"], rows["multi_ring_swap"]
    for k, length in (("issued", 3), ("plan", 2), ("roll", 2)):
        check(np.array_equal(a[k][:, :length], b[k][:, :length]), "Premature write intervention")


def run(verify: bool) -> None:
    from sdpa_policy import sdpa_kernel_context

    gpu = fit.bind()
    receipts, raw, design = training()
    output = dict(gpu=gpu, code=versions(), settings={k: asdict(v) for k, v in VARIANTS.items()},
                  sources=design["windows"][4480:], panels={})
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            inputs = receipts["weights"][str(weight)]
            model = fit.checkpoint(weight, inputs)
            nets = networks(weight)
            old = fit.hashes(model)
            frozen = {name: fit.hashes(net) for name, net in nets.items()}
            batch = fit.features(weight, "evaluation", inputs, raw)
            rows, panel = {}, {}
            for name, spec in VARIANTS.items():
                values = submit(model, nets[spec.trained], spec, batch, design["normalization"])
                rows[name] = values
                panel[name] = fit.retain(CACHE/f"{weight}-{name}.npz", values, verify)
                print("Committed forecast", weight, name, flush=True)
            check_behavior(rows)
            check(old == fit.hashes(model) and frozen == {k: fit.hashes(v) for k, v in nets.items()},
                  "Updated parameters on the evaluation set")
            output["panels"][str(weight)] = panel
            del model, nets, rows, batch
            gc.collect()
            torch.cuda.empty_cache()
    check(versions() == output["code"], "Forecast program changed")
    clips.save(OUT, output, verify)
    print("Verified forecasts", len(TRAIN)*len(VARIANTS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
