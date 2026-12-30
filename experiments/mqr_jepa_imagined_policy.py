"""Learn the residual of a Direct actor through its own five-block JEPA imagination."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_predictor_forecasts as parent
from mqr.jepa import imagined_policy as actor
from mqr.jepa import intact_imagined_policy as live

fit, clips, e1 = parent.fit, parent.clips, parent.e1
CACHE = clips.CACHE/"policy"
OUT = clips.OUT/"policy"
PROTOCOL = ROOT/"analysis/mqr_jepa_imagined_policy_protocol.md"
SPECS = {**{"policy_"+m: (m, "main") for m in actor.MODES},
         **{"policy_"+v: ("ring", v) for v in actor.OBJECTIVES[1:]}}
MAIN = "policy_ring"
BATCH, MICRO, SEED = 64, 16, 86291


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(actor.__file__), Path(live.__file__),
             ROOT/"mqr/jepa/intact_predictor.py", ROOT/"test_mqr_jepa_imagined_policy.py",
             ROOT/"test_mqr_jepa_predictor_control.py", ROOT/"test_mqr_jepa_predictor_fusion.py")
    return {**parent.versions(), **{str(f.relative_to(ROOT)): e1.sha256_file(f) for f in files}}


def make(weight: int, name: str) -> actor.ImaginedPolicy:
    torch.manual_seed(weight+SEED)
    return actor.ImaginedPolicy(SPECS[name][0]).to(fit.DEVICE)


def design(windows: list, gpu: str) -> dict:
    return dict(gpu=gpu, code=versions(), sources=windows[:4096], specification={k: list(v) for k,v in SPECS.items()},
                primary=MAIN, seed=SEED, tokens=e1.sha256_file(parent.tokens.OUT), weights=list(TRAIN),
                fit=dict(batch=BATCH, micro=MICRO, updates=64, lr=.001, decay=.001, clip=1., optimizer="AdamW"))


def receipt(weight: int, name: str) -> Path:
    return OUT/"fit"/f"{weight}-{name}.json"


def stored(weight: int, name: str) -> Path:
    return CACHE/"fit"/f"{weight}-{name}.npz"


def inventory(gpu: str) -> tuple[dict, dict, dict]:
    panels, raw, manifest = parent.training()
    expected = design(manifest["windows"], gpu)
    statement = OUT/"training.json"
    results = read(statement)
    check(read(OUT/"design.json") == expected and results["design"] == e1.sha256_file(OUT/"design.json")
          and set(results["weights"]) == set(map(str, TRAIN)), "Unknown training artifacts")
    for weight in TRAIN:
        src = results["weights"][str(weight)]
        check(src["checkpoint"] == panels["weights"][str(weight)]["weights"]
              and src["results"] == {k: e1.sha256_file(receipt(weight, k)) for k in SPECS},
              "Wrong release or missing weights")
    return panels, raw, manifest


def restore(weight: int, name: str) -> actor.ImaginedPolicy:
    info = read(receipt(weight, name))
    log = info["steps"]
    check(info["configuration"] == list(SPECS[name]) and len(log) == 64
          and [q["batch"] for q in log] == list(range(64)) and info["final"] == log[-1]["after"]
          and all(a["after"] == b["before"] for a,b in zip(log, log[1:])), "Broken update sequence")
    net = make(weight, name)
    check(fit.hashes(net) == log[0]["before"], "Different initial parameters")
    values = fit.retrieve(stored(weight, name), info["final"])
    net.load_state_dict({k: torch.from_numpy(v) for k, v in values.items()})
    check(fit.hashes(net) == info["final"], "Different fitted weights")
    return net.eval().requires_grad_(False)


def wiring(model, net, x: torch.Tensor, b: torch.Tensor) -> dict:
    """Prove the terminal loss has a derivative through all five proposed blocks."""
    base = parent.pf.PredictorFusion("frozen").to(fit.DEVICE).eval()
    with torch.no_grad():
        y = base.plan(model, x[:, 0], x[:, 5], b)
    shifts = []
    old = net.step

    def trace(*args, **kwargs):
        delta, state = old(*args, **kwargs)
        shifts.append(delta)
        return delta, state

    with patch.object(net, "step", trace):
        plan = net.plan(model, x[:, 0], x[:, 5], b)
    check(torch.equal(plan.prediction, y.prediction) and torch.equal(plan.actions, y.actions)
          and not plan.adjustment.count_nonzero(), "Zero bridge disturbed the base")
    terminal = (plan.prediction[:, -1]-x[:, 5]).square().mean()
    grads = torch.autograd.grad(terminal, shifts)
    check(len(grads) == 5 and all(g.isfinite().all() and g.norm() > 0. for g in grads),
          "Missing JEPA gradient to the action prefix")
    return dict(actions=digest(y.actions.cpu().numpy()), prediction=digest(y.prediction.cpu().numpy()),
                gradients=[float(g.norm()) for g in grads])


def step(model, net, optimizer, batch: dict, kind: str, check_history: bool = False) -> tuple:
    optimizer.zero_grad(set_to_none=True)
    reports, submitted = {}, {}
    carry, original = [], net.step

    def monitor(*args, **kwargs):
        delta, memory = original(*args, **kwargs)
        if memory.count < 5 and memory.h.requires_grad:
            # Clone *after* the same-step readout. Gradients on this node
            # can only arrive via later uses of the recurrent state.
            h = memory.h.clone()
            h.retain_grad()
            carry.append(h)
            return delta, replace(memory, h=h)
        return delta, memory

    for a in range(0, BATCH, MICRO):
        s = slice(a, a+MICRO)
        z = batch["original"][s, :6]
        b = batch["previous"][s, 0]
        capture = check_history and not a and net.mode in ("ring", "commuting", "gru", "sum")
        with patch.object(net, "step", monitor) if capture else nullcontext():
            predicted = net.plan(model, z[:, 0], z[:, 5], b, detach_prediction=kind == "detached")
        for key, val in predicted._asdict().items():
            submitted.setdefault(key, []).append(val.detach())
        labels = batch["command"][s, :5] if kind in ("clone", "detached") else None
        losses = actor.loss(predicted, z[:, 1:], kind, labels)
        for k, term in losses.items():
            reports[k] = reports.get(k, 0.)+term.detach()*(MICRO/BATCH)
        (losses["total"]*(MICRO/BATCH)).backward()
    if check_history and net.mode in ("ring", "commuting", "gru", "sum"):
        check(len(carry) == 4 and all(v.grad is not None and v.grad.norm() > 0 for v in carry),
              "No later gradient through the state")
        reports.update({f"carry_{j+1}": v.grad.norm() for j,v in enumerate(carry)})
    for name, layer in net.named_children():
        reports[name+"_gradient"] = torch.stack([p.grad.square().sum() for p in layer.parameters()]).sum().sqrt()
    reports["norm"] = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True, foreach=False)
    summaries = {k: digest(torch.cat(v).cpu().numpy()) for k,v in submitted.items()}
    values = {k: float(v) for k,v in reports.items()}
    check(np.isfinite(list(values.values())).all() and values["norm"] > 0., "Invalid training step")
    optimizer.step()
    return values, summaries


def train(model, name: str, weight: int, data: dict, pilot: bool, verify: bool) -> dict:
    net = make(weight, name)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001, foreach=False)
    kind = SPECS[name][1]
    steps = []
    n = 2 if pilot else 64
    for j in range(n):
        s = slice(j*BATCH, (j+1)*BATCH)
        batch = dict(original=data["original"][s, :6].clone().to(fit.DEVICE),
                     previous=data["previous"][s, :1].clone().to(fit.DEVICE))
        if kind in ("clone", "detached"):
            batch["command"] = data["command"][s, :5].clone().to(fit.DEVICE)
        check(len(batch["original"]) == BATCH, "Incomplete update")
        if j == 0:
            wiring_test = wiring(model, net, batch["original"][:MICRO], batch["previous"][:MICRO, 0])
        before = fit.hashes(net)
        losses, record = step(model, net, optimizer, batch, kind, check_history=(j == 1))
        after = fit.hashes(net)
        check(before != after and (j == 0 or steps[-1]["after"] == before),
              "Unrecorded or absent parameter update")
        check(losses["readout_gradient"] > 0., "Inactive action bridge")
        if j <= 1:
            for k in ("encoder_gradient", "cell_gradient"):
                if k in losses:
                    check((losses[k] > 0.) == bool(j), "Incorrect zero-to-active gradient transition")
        steps.append(dict(batch=j, before=before, submitted=record, losses=losses, after=after))
    final = fit.hashes(net) if pilot else fit.retain(stored(weight, name), fit.state(net), verify)
    check(final == steps[-1]["after"], "Different final parameters")
    return dict(steps=steps, configuration=list(SPECS[name]), final=final, wiring=wiring_test,
                parameters=sum(p.numel() for p in net.parameters()))


def gradient_pair(model, weight: int, data: dict) -> dict:
    """Check that cutting the visual backward path changes gradients at identical actions."""
    z = data["original"][:MICRO, :6].clone().to(fit.DEVICE)
    previous = data["previous"][:MICRO, 0].clone().to(fit.DEVICE)
    target = data["command"][:MICRO, :5].clone().to(fit.DEVICE)
    net = make(weight, "policy_clone")
    results = []
    for detach in (False, True):
        plan = net.plan(model, z[:, 0], z[:, 5], previous, detach_prediction=detach)
        loss = actor.loss(plan, z[:, 1:], "detached" if detach else "clone", target)["total"]
        grad, = torch.autograd.grad(loss, net.readout.weight)
        check(plan.prediction.requires_grad != detach, "Wrong gradient path")
        results.append((plan, loss, grad))
    a, b = results
    check(all(torch.equal(x, y) for x,y in zip(a[0], b[0], strict=True))
          and torch.equal(a[1], b[1]) and not torch.equal(a[2], b[2]), "Unmatched detach ablation")
    return dict(same_forward=True, difference=float((a[2]-b[2]).norm()),
                actions=digest(a[0].actions.detach().cpu().numpy()))


def run(verify: bool, pilot: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    panels, raw, manifest = parent.training()
    spec = design(manifest["windows"], gpu)
    if not pilot:
        clips.save(OUT/"design.json", spec, verify)
    book = {}
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            panel = panels["weights"][str(weight)]
            model = fit.checkpoint(weight, panel)
            frozen = fit.hashes(model)
            data = fit.features(weight, "fit", panel, raw, pilot)
            gradients = gradient_pair(model, weight, data)
            rolls, receipts = {}, {}
            group = ("policy_ring", "policy_fifo", "policy_gru", "policy_detached") if pilot else SPECS
            for name in group:
                trial = train(model, name, weight, data, pilot, verify)
                check(frozen == fit.hashes(model) and all(p.grad is None for p in model.parameters()),
                      "An original JEPA parameter was modified")
                rolls[name] = trial["steps"][0]["submitted"]
                if not pilot:
                    clips.save(receipt(weight, name), trial, verify)
                    receipts[name] = e1.sha256_file(receipt(weight, name))
                print("Checked policy fit", weight, name, "peak_MB",
                      int(torch.cuda.max_memory_allocated()//2**20), flush=True)
            check(all(v == rolls[MAIN] for v in rolls.values()), "Different initial predictions")
            if pilot:
                return
            book[str(weight)] = dict(results=receipts, checkpoint=panel["weights"], detach=gradients)
            del data, model
            gc.collect()
            torch.cuda.empty_cache()
    check(spec["code"] == versions(), "Changed policy logic")
    clips.save(OUT/"training.json", dict(weights=book, design=e1.sha256_file(OUT/"design.json")), verify)
    inventory(gpu)
    print("Verified trained policies", len(SPECS)*len(TRAIN))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot)
