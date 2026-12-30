"""Check derivatives at actual released actor proposals, using only training inputs."""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_adjoint_control as audit
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_adjoint_control as study

fit, clips, e1, ctl = study.fit, study.clips, study.e1, study.ctl
DESTINATION = study.OUT/"finite_difference.json"
CHECKS = ("adjoint_frozen", study.PRIMARY)


class ExactAction(nn.Module):
    """Preserve the input dtype through the original pointwise convolution and embedding."""
    def __init__(self, reference: nn.Module):
        super().__init__()
        self.patch_embed = deepcopy(reference.patch_embed)
        self.embed = deepcopy(reference.embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(self.patch_embed(x.transpose(1, 2)).transpose(1, 2))


class Dynamics(nn.Module):
    """Independent copy of only the components used in open-loop prediction."""
    def __init__(self, reference: nn.Module):
        super().__init__()
        self.action_encoder = ExactAction(reference.action_encoder)
        self.predictor = deepcopy(reference.predictor)
        self.pred_proj = deepcopy(reference.pred_proj)
        self.predict_residual = reference.predict_residual


def masks(step: torch.Tensor, seed: int) -> dict[str, torch.Tensor]:
    """Four per-sample unit directions [B,5,A], including the realized update."""
    if step.ndim != 3 or step.shape[1] != 5 or not step.is_floating_point():
        raise ValueError("Expected a floating-point five-block step")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    d = torch.randn(step.shape, generator=gen, dtype=torch.float64).to(step.device)
    vectors = dict(random=d, first=d.clone(), last=d.clone(), step=step.double())
    vectors["first"][:, 1:] = 0.
    vectors["last"][:, :-1] = 0.
    result = {}
    for name, x in vectors.items():
        length = x.flatten(1).norm(dim=1)
        check(bool(torch.isfinite(length).all() and (length > 0.).all()), "Degenerate direction")
        result[name] = x/length[:, None, None]
    return result


@torch.no_grad()
def difference(model, net, start: torch.Tensor, target: torch.Tensor, commands: torch.Tensor,
               slope: torch.Tensor, directions: dict, radius: float = 1.e-5) -> dict:
    """Differentiate the terminal objective with command proposals held independent."""
    if (commands.dtype != torch.float64 or slope.shape != commands.shape or not 0. < radius < .1
            or slope.dtype != commands.dtype or not directions):
        raise ValueError("Incorrect derivative geometry")
    def value(x: torch.Tensor) -> torch.Tensor:
        end = net.imagine(model, start, x)[:, -1]
        return .5*(end-target).square().sum(-1)
    report = {}
    for name, vector in directions.items():
        check(vector.shape == commands.shape
              and torch.allclose(vector.flatten(1).norm(dim=1), torch.ones_like(target[:, 0]),
                                 rtol=0., atol=1.e-12), "Direction shape or length")
        analytic = (slope*vector).sum((1, 2))
        numeric = (value(commands+radius*vector)-value(commands-radius*vector))/(2*radius)
        error = abs(analytic-numeric)
        relative = error/(1.+abs(analytic))
        check(bool((relative < 1.e-5).all()), "Finite difference mismatch "+name)
        report[name] = dict(analytic=analytic.cpu().tolist(), numeric=numeric.cpu().tolist(),
                            max_error=float(error.max()), scaled=float(relative.max()))
    return report


def networks(weight: int) -> dict:
    """Load only the two alternatives, with no training or evaluation outputs."""
    path = clips.OUT/"fit"/f"{weight}-{study.NETWORK}.json"
    return dict(frozen=fit.pf.PredictorFusion("frozen").to(fit.DEVICE).eval(),
                multi_ring=fit.restore(weight, study.NETWORK, read(path)))


@torch.no_grad()
def validate(model, nets: dict, batch: dict, weight: int) -> dict:
    start, target = (batch["original"][:16, i].to(fit.DEVICE) for i in (0, 5))
    previous = batch["previous"][:16, 0].to(fit.DEVICE)
    check(len(start) == 16, "Wrong group")
    fp = Dynamics(model).eval().requires_grad_(False)
    dp = deepcopy(fp).double().eval()
    data = {}
    for name in CHECKS:
        key, rule = study.setting(name, 0)
        net = nets[key]
        plan = ctl.solve(model, net, start, target, previous, rule)
        predicted, g = audit.derivative(fp, net, start, target, plan.proposed, rule)
        check(torch.equal(predicted, plan.prediction)
              and torch.allclose(g, plan.gradient, atol=1.e-5, rtol=1.e-5), "Changed single precision")
        mirror = deepcopy(net).double()
        z, goal, commands = start.double(), target.double(), plan.proposed.double()
        pred64, grad64 = audit.derivative(dp, mirror, z, goal, commands, rule)
        dirs = masks(plan.step, 69021+weight)
        trials = difference(dp, mirror, z, goal, commands, grad64, dirs)
        scaled = abs(grad64-plan.gradient)/(1.+abs(grad64))
        check(torch.isfinite(scaled).all().item(), "Non-finite cross-precision slopes")
        for label, vector in dirs.items():
            y = (plan.gradient*vector).sum((1, 2))
            numeric = y.new_tensor(trials[label]["numeric"])
            trials[label].update(original=y.cpu().tolist(),
                                 single_scaled=float(((numeric-y).abs()/(1.+y.abs())).max()))
        data[name] = dict(n=len(z), plan=digest(plan.proposed.cpu().numpy()),
                          loss=digest(plan.loss.cpu().numpy()), gradient=digest(plan.gradient.cpu().numpy()),
                          derivative_gap=float(abs(plan.gradient-g).max()),
                          prediction_gap=float(abs(pred64-predicted).max()),
                          cross_scaled=float(scaled.max()), directions=trials)
    return data


def versions() -> dict:
    paths = (Path(__file__), Path(study.__file__), Path(ctl.__file__), Path(audit.__file__),
             Path(fit.pf.__file__), ROOT/"analysis/mqr_jepa_adjoint_protocol.md",
             ROOT/"test_mqr_jepa_adjoint_precision.py", fit.OUT, study.forecast.tokens.OUT)
    return {**e1.runtime_hashes(), **{str(f.relative_to(ROOT)):e1.sha256_file(f) for f in paths}}


def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context

    receipts, raw, design = study.forecast.training()
    result = dict(gpu=gpu, code=versions(), sources=design["windows"][:16], panels={})
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            row = receipts["weights"][str(weight)]
            model, nets = fit.checkpoint(weight, row), networks(weight)
            signatures = [fit.hashes(m) for m in (model, *nets.values())]
            batch = fit.features(weight, "fit", row, raw, pilot=True)
            result["panels"][str(weight)] = validate(model, nets, batch, weight)
            check(signatures == [fit.hashes(m) for m in (model, *nets.values())], "Changed weights")
            del model, nets, batch
            gc.collect()
            torch.cuda.empty_cache()
            print("Checked gradient", weight, flush=True)
    check(result["code"] == versions(), "Changed computation")
    clips.save(DESTINATION, result, verify)
    print("Verified directions", len(TRAIN)*16*len(CHECKS)*4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
