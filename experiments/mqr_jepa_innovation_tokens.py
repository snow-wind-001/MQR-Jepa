"""Cache two-segment PushT visual features and independently checked causal forecasts."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_visual_plans import solve
from experiments import mqr_jepa_innovation_clips as data
from experiments import mqr_jepa_predictor_fusion as fit
from mqr.jepa.predictor_fusion import PredictorFusion

clips, e1 = data.clips, fit.e1
MICRO = 4
OUT = data.OUT/"tokens.json"


def records() -> tuple[dict, dict]:
    """Validate the original 40-step windows, exclusions and group assignments."""
    import h5py
    import hdf5plugin  # noqa: F401

    design = read(data.OUT/"clips.json")
    raw = read(data.OUT/"raw.json")
    old = read(clips.OUT/"clips.json")
    check(design["original"] == e1.sha256_file(clips.OUT/"clips.json")
          and design["collector"] == e1.sha256_file(Path(data.__file__))
          and design["protocol"] == e1.sha256_file(data.PROTOCOL)
          and raw["design"] == e1.sha256_file(data.OUT/"clips.json")
          and set(raw["samples"]) == {k for k, _ in data.batches()}
          and design["normalization"] == old["normalization"], "Unbound input stage")
    with h5py.File(clips.SOURCE, "r") as f:
        sizes = f["ep_len"][:].ravel()
    lo, windows = 0, []
    for name, n in clips.PARTS.items():
        group = old["windows"][lo:lo+n]
        selected = [[e, min(t, int(sizes[e])-51)] for e, t in group if sizes[e] > 50]
        check([e for e, _ in group if sizes[e] < 51] == design["excluded"][name]
              and len(selected) == design["splits"][name] == data.PARTS[name]
              and sum(sizes[e] >= 51 and t+51 > sizes[e] for e, t in group) == design["moved"][name],
              "Changed temporal support")
        lo += n
        windows.extend(selected)
    check(windows == design["windows"] and len({e for e, _ in windows}) == len(windows) == 4827,
          "Source or window mismatch")
    return design, raw


def images(x: np.ndarray, pre, processor) -> torch.Tensor:
    """Match both upstream transforms on all eleven actual observations."""
    if x.shape[1:] != (11, 224, 224, 3) or x.dtype != np.uint8:
        raise ValueError("Expected 11 actual RGB frames per row")
    rgb = x.reshape(-1, 224, 224, 3)
    train = pre({"pixels": torch.from_numpy(rgb).permute(0, 3, 1, 2)})["pixels"]
    test = processor._prepare_info({"pixels": rgb[:, None]})["pixels"][:, 0]
    check(torch.equal(train, test), "Different image normalization")
    return test.contiguous().reshape(len(x), 11, 3, 224, 224)


@torch.inference_mode()
def encode(model, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the unmodified CLS from the input tensor of the deployed projector."""
    inputs = []
    hook = model.projector.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
    try:
        z = model.encode(dict(pixels=x))["emb"]
    finally:
        hook.remove()
    check(len(inputs) == 1 and z.shape == (len(x), 11, 192)
          and torch.equal(z, model.projector(inputs[0]).reshape_as(z)), "Changed image coordinates")
    return inputs[0].reshape_as(z), z


def causal_inputs(z: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Only z0, u0:25 can enter the first rollout. Replan uses z25, z50 and u20:25."""
    if z.shape != (len(z), 11, 192) or actions.shape != (len(z), 10, 10):
        raise ValueError("Expected observations through t50 and exactly 50 commands")
    return z[:, 0].clone(), actions[:, :5].clone(), z[:, 5].clone(), z[:, 10].clone(), actions[:, 4].clone()


@torch.inference_mode()
def forecast(model, start: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
    """Five recursive predictions under the commands actually paired with the frames."""
    if start.shape != (len(prefix), 192) or prefix.shape != (len(prefix), 5, 10):
        raise ValueError("No intermediate teacher frames or future commands allowed")
    z = start[:, None]
    a = torch.zeros_like(prefix[:, :1])
    for u in prefix.unbind(1):
        z, a = model.rollout_one_step(z, u, a, model.predictor.pos_embedding.size(1))
    check(torch.equal(prefix, a[:, :5]), "Shift in executed history")
    return z[:, 1:].contiguous()


@torch.inference_mode()
def decisions(model, z: torch.Tensor, a: torch.Tensor, reference: PredictorFusion) -> dict:
    z0, prefix, current, goal, previous = causal_inputs(z, a)
    first = forecast(model, z0, prefix)
    check(torch.equal(first, reference.imagine(model, z0, prefix)), "Recursive contexts changed")
    plan = reference.plan(model, current, goal, previous)
    path = np.zeros((len(z), 7, 192), dtype=np.float32)
    path[:, :2] = z[:, [5, 10]].cpu().numpy()
    issued, y = solve(model, path, previous[:, None].cpu().numpy())
    check(np.array_equal(plan.actions.cpu().numpy(), issued)
          and np.array_equal(plan.prediction.cpu().numpy(), y), "Replan differs from Direct")
    return dict(prefix=first.cpu().numpy(), direct=issued, dream=y)


@torch.inference_mode()
def check_pixels(model, x: torch.Tensor, a: torch.Tensor, plan: np.ndarray) -> dict:
    """Compare independently batched cached embeddings to original RGB get_action."""
    prior = a[:, 4:5].clone()
    rgb = dict(pixels=x[:, 5:6], goal=x[:, 10:11], action=prior)
    live = model.get_action(rgb, horizon=5).cpu().numpy()
    delta = float(np.abs(live-plan).max())
    check(delta < 1.e-4 and np.isfinite(delta), "Frozen full RGB command drift")
    return dict(rows=len(live), same=int((live == plan).all((1, 2)).sum()),
                delta=delta, original=digest(live), cached=digest(plan))


def run(verify: bool, pilot: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = fit.bind()
    design, raw = records()
    pre, processor = fit.tokens.preprocess()
    paths = (Path(__file__), Path(fit.__file__), Path(fit.tokens.__file__), Path(fit.pf.__file__),
             ROOT/"analysis/mqr_jepa_visual_plans.py", ROOT/"test_mqr_jepa_innovation_tokens.py")
    summary = dict(gpu=gpu, micro=MICRO, weights={}, raw=e1.sha256_file(data.OUT/"raw.json"),
                   code={**e1.runtime_hashes(), **{str(p.relative_to(ROOT)):e1.sha256_file(p) for p in paths}})
    frozen = PredictorFusion("frozen").eval()
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            policy = e1.checkpoint(clips.HOME, "pusht", weight)
            model = swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to(fit.DEVICE)
            panel = dict(weights=e1.sha256_file(clips.HOME/"checkpoints"/policy), samples={})
            commands = []
            for key, section in data.batches():
                src = raw["samples"][key]
                x, a = (clips.load(data.CACHE/k/(key+".npy"), src[k]) for k in ("pixels", "command"))
                commands.append(a)
                rows, live = [], None
                for j in range(0, len(x), MICRO):
                    rgb = images(x[j:j+MICRO], pre, processor).to(fit.DEVICE)
                    u = torch.from_numpy(a[j:j+MICRO]).to(fit.DEVICE)
                    cls, z = encode(model, rgb)
                    result = decisions(model, z, u, frozen)
                    if not j:
                        live = check_pixels(model, rgb, u, result["direct"])
                        # The first forecast cannot depend on any future images. Neither
                        # decision may use observations between endpoints or a future action.
                        altered = z.clone()
                        altered[:, 1:5] = altered[:, 6:10] = float("nan")
                        future = u.clone()
                        future[:, 5:] = float("nan")
                        replay = decisions(model, altered, future, frozen)
                        check(all(np.array_equal(result[k], replay[k]) for k in result),
                              "Teacher data leaked into the submitted decisions")
                    rows.append(dict(cls=cls.cpu().numpy(), original=z.cpu().numpy(), **result))
                arrays = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
                check(all(y.dtype == np.float32 and len(y) == section.stop-section.start
                          and np.isfinite(y).all() for y in arrays.values()), "Invalid cached values")
                if pilot:
                    print("Checked two-segment pilot", weight, key, live["delta"], flush=True)
                    return
                signed = fit.retain(data.CACHE/str(weight)/(key+".npz"), arrays, verify)
                panel["samples"][key] = dict(values=signed, live=live)
                print("Checked two-segment tokens", weight, key, flush=True)
            check(digest(np.concatenate(commands)) == design["actions"], "Changed command order")
            summary["weights"][str(weight)] = panel
            del model
            gc.collect()
            torch.cuda.empty_cache()
    clips.save(OUT, summary, verify)
    print("Verified arrival forecasts", len(summary["weights"]), len(design["windows"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot)
