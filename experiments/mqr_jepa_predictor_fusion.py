"""Fit frozen-encoder predictor and projector increments on 4096 disjoint PushT sources."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_predictor_clips as clips
from experiments import mqr_jepa_predictor_tokens as tokens
from experiments import mqr_jepa_intact_eval as e1
from mqr.jepa import predictor_fusion as pf

DEVICE = "cuda:0"
MICRO = 16
BATCH = 256
PROTOCOL = ROOT/"analysis/mqr_jepa_predictor_fusion_protocol.md"
OUT = clips.OUT/"training.json"
CACHE = clips.CACHE/"training"
SEED = 87491


@dataclass(frozen=True)
class Recipe:
    mode: str
    projector: bool = False
    regularized: bool = False
    multi: bool = False
    motion: bool = False
    actor: bool = False


MODES = (*pf.MEMORIES, "linear")
RECIPES = {
    **{"single_"+name: Recipe(name) for name in MODES},
    **{"project_"+mode+("_reg" if reg else "_plain"): Recipe(mode, True, reg)
       for mode in ("frozen", "linear", "ring") for reg in (False, True)},
    **{"multi_"+name: Recipe(name, multi=True, motion=True, actor=True) for name in MODES},
    "multi_no_actor": Recipe("ring", multi=True, motion=True),
    "multi_no_motion": Recipe("ring", multi=True, actor=True),
}


def bind() -> str:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    gpu = e1.bind_gpu()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return gpu


def sources() -> dict:
    files = (Path(__file__), Path(pf.__file__), Path(clips.__file__), Path(tokens.__file__),
             ROOT/"mqr/jepa/zero_fusion.py", ROOT/"test_mqr_jepa_predictor_fusion.py", PROTOCOL,
             e1.REFERENCE/"train.py", e1.REFERENCE/"config/train/intact_goal.yaml",
             e1.REFERENCE/"config/train/model/intact.yaml")
    return {**e1.runtime_hashes(), **{str(f.relative_to(ROOT)): e1.sha256_file(f) for f in files}}


def create(spec: Recipe, weight: int) -> pf.PredictorFusion:
    """Give the same module the same initial parameters across all loss variants."""
    torch.manual_seed(SEED+weight)
    net = pf.PredictorFusion(spec.mode, projection=spec.projector)
    if spec.projector:
        torch.manual_seed(SEED+weight+1)
        net.projection = pf.LinearDelta(192, 29)
    return net.to(DEVICE)


def state(module: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().numpy().copy() for k, v in module.state_dict().items()}


def hashes(module: torch.nn.Module) -> dict:
    return {k: digest(v.detach().cpu().numpy()) for k, v in module.state_dict().items()}


def retain(file: Path, values: dict, verify: bool) -> dict:
    signatures = {k: digest(v) for k, v in values.items()}
    if file.exists() or verify:
        retrieve(file, signatures)
    else:
        file.parent.mkdir(exist_ok=True, parents=True)
        temp = file.with_suffix(".pending")
        with temp.open("wb") as f:
            np.savez(f, **values)
        temp.rename(file)
    return signatures


def retrieve(file: Path, signatures: dict) -> dict:
    with np.load(file, allow_pickle=False) as f:
        values = {k: f[k] for k in f.files}
    check(signatures == {k: digest(v) for k, v in values.items()}, "Changed arrays "+str(file))
    return values


def restore(weight: int, name: str, receipt: dict) -> pf.PredictorFusion:
    """Restore an exact, frozen version. No state or test target is needed."""
    spec = RECIPES[name]
    check(receipt["recipe"] == asdict(spec), "Unexpected fit recipe")
    net = create(spec, weight)
    values = retrieve(CACHE/f"{weight}-{name}.npz", receipt["final"])
    net.load_state_dict({k: torch.from_numpy(v) for k, v in values.items()})
    check(hashes(net) == receipt["final"], "Changed model parameters")
    return net.requires_grad_(False).eval()


def features(weight: int, split: str, records: dict, raw: dict, pilot: bool = False) -> dict:
    """Load one source group. Simulation state never crosses this interface."""
    if split not in clips.PARTS or (pilot and split != "fit"):
        raise ValueError("Unexpected input partition")
    data = {k: [] for k in ("cls", "original", "command", "previous")}
    for key, section in clips.batches():
        if not key.startswith(split+"-"):
            continue
        for k in data:
            primitive = k in ("command", "previous")
            folder = clips.CACHE if primitive else clips.CACHE/str(weight)
            inputs = raw if primitive else records
            values = clips.load(folder/k/(key+".npy"), inputs["samples"][key][k])
            check(len(values) == section.stop-section.start and np.isfinite(values).all(),
                  "Malformed input batch")
            data[k].append(values)
        if pilot and len(data["cls"])*clips.BATCH >= BATCH:
            break
    x = {k: torch.from_numpy(np.concatenate(v)) for k, v in data.items()}
    n = BATCH if pilot else clips.PARTS[split]
    check(x["cls"].shape == x["original"].shape == (n, 8, 192)
          and x["command"].shape == x["previous"].shape == (n, 8, 10)
          and torch.equal(x["command"][:, :-1], x["previous"][:, 1:]), "Invalid time alignment")
    return x


def checkpoint(weight: int, panel: dict):
    import stable_worldmodel as swm

    file = e1.checkpoint(clips.HOME, "pusht", weight)
    check(e1.sha256_file(clips.HOME/"checkpoints"/file) == panel["weights"], "Wrong checkpoint")
    model = swm.wm.utils.load_pretrained(file).eval().requires_grad_(False).to(DEVICE)
    check(not model.predict_residual and model.intent_mode == "goal_displacement"
          and model.predictor.pos_embedding.shape[1] == 3 and not any(p.requires_grad for p in model.parameters()),
          "Unexpected base network")
    return model


def reference_cfg():
    """Only the two public NLL weights are read by paired_intent_action_loss."""
    return SimpleNamespace(loss=SimpleNamespace(intent=SimpleNamespace(local_weight=.1, goal_weight=.05)))


def full_sigreg(reg, z: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate the exact per-time SIGReg gradient using all B rows and shared directions.

    Processing one time slice keeps the B x 1024 x 17 working tensor small.
    The loss is additive over time, NOT over separate examples.
    """
    grad = torch.empty_like(z)
    loss = z.new_zeros(())
    for j in range(z.size(1)):
        torch.cuda.manual_seed(seed)
        x = z[:, j].detach().requires_grad_(True)
        value = reg(x[None])/z.size(1)
        grad[:, j], = torch.autograd.grad(value, (x,))
        loss += value.detach()
    return loss, grad


def batch_step(model, net: pf.PredictorFusion, reg, spec: Recipe, batch: dict,
               optimizer: torch.optim.Optimizer, seed: int) -> tuple[dict, dict]:
    """Compute all predictions with the old weights and take precisely one optimizer step."""
    from train import paired_intent_action_loss

    check(len(batch["cls"]) == BATCH and BATCH % MICRO == 0, "Incomplete update")
    optimizer.zero_grad(set_to_none=True)
    groups = [slice(i, i+MICRO) for i in range(0, BATCH, MICRO)]
    means, submissions = {}, {}
    regularization = None
    if spec.regularized:
        with torch.no_grad():
            z = torch.cat([net.project(model, batch["cls"][part]) for part in groups])
        penalty, regularization = full_sigreg(reg, z, seed)
        means["sigreg"] = penalty
    for part in groups:
        commands = batch["command"][part]
        z = net.project(model, batch["cls"][part]) if spec.projector else batch["original"][part]
        prediction = net.adjacent(model, z, commands)
        loss = (prediction-z[:, 1:]).square().mean()
        terms = dict(adjacent=loss, fixed=(prediction.detach()-batch["original"][part, 1:]).square().mean())
        submitted = {"adjacent": prediction}
        if spec.projector:
            intent = paired_intent_action_loss(model, z, batch["previous"][part, :-1], commands[:, :-1],
                                               reference_cfg())
            terms.update(local=intent["local_nll"], goal=intent["goal_nll"])
            loss = loss+intent["intent_loss"]
            submitted["projector"] = z
        if spec.multi:
            forecast = net.imagine(model, z[:, 0], commands[:, :-1])
            extra = pf.rollout_losses(model, z, commands, forecast)
            terms.update(extra)
            loss = loss+extra["roll"]
            if spec.motion:
                loss = loss+.5*extra["motion"]
            if spec.actor:
                loss = loss+extra["actor"]
            submitted["roll"] = forecast
        for k, value in submitted.items():
            submissions.setdefault(k, []).append(value.detach())
        for k, value in terms.items():
            means[k] = means.get(k, 0.)+value.detach()/len(groups)
        loss = loss/len(groups)
        if regularization is not None:
            # grad already includes the time and whole-batch means.
            loss = loss+.02*(regularization[part]*z).sum()
        loss.backward()

    report = {k: digest(torch.cat(v).cpu().numpy()) for k, v in submissions.items()}
    means["grad_norm"] = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True,
                                                       foreach=False)
    values = {k: float(v) for k, v in means.items()}
    check(np.isfinite(list(values.values())).all(), "Non-finite training loss")
    optimizer.step()
    return values, report


def wiring(model, weight: int, reg, batch: dict) -> dict:
    """Check against literal upstream calls before the first update of any arm."""
    import train as reference
    from analysis.mqr_jepa_visual_plans import solve

    check(Path(reference.__file__).resolve() == e1.REFERENCE/"train.py", "Wrong reference")
    x, old, a, p = (batch[k][:MICRO] for k in ("cls", "original", "command", "previous"))
    net = create(RECIPES["project_ring_reg"], weight)
    with torch.no_grad():
        z = net.project(model, x)
        projection = float((old-z).abs().max())
        check(projection < 2.e-5, "Changed frozen projector")
        base = reference.predict_adjacent_latents(model, z, model.action_encoder(a), 3)
        same = net.adjacent(model, z, a)
        check(torch.equal(same, base), "Upstream adjacent training path differs")
        ua = reference.paired_intent_action_loss(model, z, p[:, :-1], a[:, :-1], reference_cfg())
        check(torch.equal(ua["intent_loss"], .1*ua["local_nll"]+.05*ua["goal_nll"]), "NLL weights")
        path = np.zeros((len(z), 7, 192), dtype=np.float32)
        path[:, :2] = z[:, [0, 5]].cpu().numpy()
        issued, forecasts = solve(model, path, p[:, :1].cpu().numpy())
        solution = net.plan(model, z[:, 0], z[:, 5], p[:, 0])
        check(np.array_equal(issued, solution.actions.cpu().numpy())
              and np.array_equal(forecasts, solution.prediction.cpu().numpy()), "Changed frozen plan")
        replay = net.imagine(model, z[:, 0], solution.actions)
        check(torch.equal(replay, solution.prediction), "Policy and replay histories disagree")

    seed = SEED+weight+303
    x = z.detach().requires_grad_(True)
    torch.cuda.manual_seed(seed)
    loss = reg(x.transpose(0, 1))
    target, = torch.autograd.grad(loss, x)
    calc, grad = full_sigreg(reg, x, seed)
    check(torch.allclose(calc, loss.detach(), atol=2.e-6, rtol=2.e-6)
          and torch.allclose(grad, target, atol=1.e-7, rtol=1.e-5), "Different SIGReg gradient")
    return dict(projection=projection, adjacent=digest(same.cpu().numpy()),
                issued=digest(issued), forecasts=digest(forecasts),
                penalty_error=abs(float(calc-loss.detach())), gradient_error=float((grad-target).abs().max()))


def method(model, weight: int, name: str, data: dict, reg, verify: bool, pilot: bool) -> dict:
    spec = RECIPES[name]
    net = create(spec, weight)
    initial = hashes(net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=5.e-4, weight_decay=.001, foreach=False)
    steps = []
    for i in range(len(data["cls"])//BATCH):
        part = slice(i*BATCH, (i+1)*BATCH)
        batch = {k: v[part].to(DEVICE) for k, v in data.items()}
        prior = hashes(net)
        values, submitted = batch_step(model, net, reg, spec, batch, optimizer, SEED+weight+121+i)
        after = hashes(net)
        check(prior != after, "Update had no effect")
        steps.append(dict(batch=i, before=prior, predictions=submitted, losses=values, after=after))
        if i == 0:
            with torch.no_grad():
                x0 = batch["original"][:MICRO]
                x = net.project(model, batch["cls"][:MICRO]) if spec.projector else x0
                u = batch["command"][:MICRO]
                previous = batch["previous"][:MICRO, 0]
                for layer in (net.head, net.linear, net.projection):
                    if layer is not None:
                        bridge = layer.feedback if isinstance(layer, pf.CausalHead) else layer.up
                        check(bool(torch.count_nonzero(bridge.weight)), "Zero bridge after first update")
                forecast = net.imagine(model, x[:, 0], u[:, :-1])
                u2 = u.clone()
                u2[:, 4:] = -u2[:, 4:]
                check(torch.equal(net.imagine(model, x[:, 0], u2[:, :-1])[:, :4], forecast[:, :4]),
                      "Post-update commands changed a prefix")
                q = net.plan(model, x[:, 0], x[:, 5], previous)
                reference = net.plan(model, x0[:, 0], x0[:, 5], previous, method="off")
                check(not torch.equal(q.actions, reference.actions)
                      and (spec.projector or torch.equal(q.actions[:, 0], reference.actions[:, 0])),
                      "First update has no effect or changes the wrong action")
                check(torch.equal(q.prediction, net.imagine(model, x[:, 0], q.actions)),
                      "Closed-loop recurrence differs")
    final = hashes(net) if pilot else retain(CACHE/f"{weight}-{name}.npz", state(net), verify)
    check(len(steps) == (1 if pilot else 16) and final == steps[-1]["after"], "Wrong fit budget")
    return dict(steps=steps, recipe=asdict(spec), parameters=sum(p.numel() for p in net.parameters()),
                initial=initial, final=final)


def run(verify: bool, pilot: bool) -> None:
    gpu = bind()
    from module import SIGReg
    from sdpa_policy import sdpa_kernel_context

    design, raw = tokens.records()
    receipt = read(tokens.OUT)
    check(receipt["raw"] == e1.sha256_file(clips.OUT/"raw.json") and receipt["gpu"] == gpu
          and receipt["code"]["collection"] == e1.sha256_file(Path(tokens.__file__))
          and all(receipt["code"][k] == v for k, v in e1.runtime_hashes().items()), "Invalid pixel inputs")
    reg = SIGReg(knots=17, num_proj=1024).eval().to(DEVICE)
    statement = dict(code=sources(), gpu=gpu, seed=SEED, batch=BATCH, micro=MICRO, sources=design["windows"][:4096],
                     tokens=e1.sha256_file(tokens.OUT), optimizer=dict(name="AdamW", lr=.0005, wd=.001, clip=1.),
                     recipes={k: asdict(v) for k, v in RECIPES.items()})
    if not pilot:
        clips.save(clips.OUT/"fit_design.json", statement, verify)
    report = {}
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            panel = receipt["weights"][str(weight)]
            model = checkpoint(weight, panel)
            base = hashes(model)
            data = features(weight, "fit", panel, raw, pilot)
            test = wiring(model, weight, reg, {k: v[:MICRO].to(DEVICE) for k, v in data.items()})
            print("Checked original predictor", weight, flush=True)
            methods = {}
            subset = ("multi_ring", "multi_gru", "project_ring_reg") if pilot else RECIPES
            for name in subset:
                file = clips.OUT/"fit"/f"{weight}-{name}.json"
                # Do not allow a partial restart to mix versions: all methods
                # are run again, after comparing the complete design above.
                arm = method(model, weight, name, data, reg, verify, pilot)
                check(hashes(model) == base and all(p.grad is None for p in model.parameters()),
                      "Base model changed")
                if not pilot:
                    clips.save(file, arm, verify)
                    methods[name] = e1.sha256_file(file)
                print("Checked fitted predictor", weight, name, "peak_MB",
                      int(torch.cuda.max_memory_allocated()//2**20), flush=True)
            if pilot:
                return
            report[str(weight)] = dict(reference=test, methods=methods, weights=panel["weights"])
            del data, model
            gc.collect()
            torch.cuda.empty_cache()
    check(sources() == statement["code"], "Fit code changed during training")
    clips.save(OUT, dict(design=e1.sha256_file(clips.OUT/"fit_design.json"), report=report), verify)
    print("Verified predictor fits", len(TRAIN)*len(RECIPES), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot)
