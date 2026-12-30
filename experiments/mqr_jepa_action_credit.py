"""Train memory through the next demonstrated action without updating the E1 actor."""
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
from experiments import mqr_jepa_motion_content as prior
from experiments import mqr_jepa_rgb_content as verified
from mqr.jepa import action_credit as credit

old, sha = prior.train, prior.sha
fit, clips, pm = old.fit, old.clips, old.pm
OUT, CACHE = clips.OUT / "action_credit", clips.CACHE / "action_credit"
RECIPES = {**{k:(k, "nll") for k in ("ring", "gru", "instant", "plane", "sum")},
           **{"stop_"+k:(k, "stop") for k in ("ring", "gru", "instant")},
           **{k:("ring", k) for k in ("wrong_goal", "mean_only", "teacher_mean", "fixed_scale")}}
PRIMARY = "ring"


def design(gpu: str) -> dict:
    files = [Path(__file__), Path(credit.__file__), Path(verified.__file__), Path(prior.__file__),
             ROOT/"analysis/mqr_jepa_action_credit.py", ROOT/"test_mqr_jepa_action_credit.py",
             ROOT/"analysis/mqr_jepa_action_credit_protocol.md", old.OUT/"training.json",
             prior.checked.OUT, clips.OUT/"raw.json"]
    return dict(code={str(p.relative_to(ROOT)):sha(p) for p in files}, gpu=gpu, base=old.design(),
                names={k:list(v) for k,v in RECIPES.items()}, primary=PRIMARY,
                weight=credit.WEIGHT, horizon=5, training_samples=4096)


def inputs(gpu: str) -> tuple:
    """Only signed training and token metadata. Do not access reserved archive rows."""
    plan, raw = verified.registered(gpu)
    inventory = read(fit.tokens.OUT)
    approved = prior.trained(gpu)
    check(inventory["gpu"] == gpu and len(RECIPES) == 12
          and all(inventory["weights"][str(w)]["weights"] == approved["weights"][str(w)]["upstream"]
                  for w in TRAIN), "Wrong coordinate system")
    return inventory, raw, plan, approved


def update(model, net, z: torch.Tensor, u: torch.Tensor, movement: torch.Tensor,
           mode: str, optimizer: torch.optim.Optimizer, audit: dict | None = None) -> dict:
    optimizer.zero_grad(set_to_none=True)
    p = net.imagine(model, z[:,0], u[:,:7])
    base, parts = pm.objective(model, z, u, p, movement, auxiliary=True)
    old_grad, = torch.autograd.grad(base, p, retain_graph=True)
    alt = credit.next_action(model, p[:,:4], u[:,:5], z[:,1:6], mode)
    total = base + alt.loss
    total.backward()
    check(alt.inputs.grad is not None and all(v.grad is not None for v in net.parameters()),
          "Missing actor or memory gradient")
    align = credit.alignment(old_grad[:,:4], alt.inputs.grad)
    check(min(align["per_time"]) > 0, "Silent next-action loss")
    gradients = torch.stack([v.grad.norm() for v in net.parameters()]).tolist()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True, foreach=False)
    scale = alt.log_std.detach()
    actor = model.intent_actor
    info = dict(parts, loss=base, total=total, norm=norm, extra=alt.loss, nll=alt.nll, mse=alt.mse,
                teacher=alt.teacher, log_std=scale.mean(), lower=(scale == actor.min_log_std).float().mean(),
                upper=(scale == actor.max_log_std).float().mean())
    record = {k:float(v.detach()) for k,v in info.items()}
    check(np.isfinite(list(record.values())).all(), "Invalid training signal")
    record.update(submitted=digest(p.detach().cpu().numpy()), align=align,
                  gradients=dict(zip(dict(net.named_parameters()), gradients, strict=True)))
    if audit is not None:
        for key, x in dict(p=p, credit=alt.inputs.grad, base=old_grad[:,:4], mean=alt.mean,
                           log_std=alt.log_std).items():
            audit[key] = x.detach().cpu().numpy().copy()
    optimizer.step()
    return record


def blocked(record: dict, original: dict) -> None:
    """All frozen-gradient parameters, batch predictions and gradient norms must match."""
    check(record["objective"] == "stop" and record["kind"] == original["kind"] and
          all(record[k] == original[k] for k in ("before","after","initial","final","history_gradient")),
          "Blocked branch changed prior fit")
    for row, prev in zip(record["trace"], original["trace"], strict=True):
        check(all(row[k] == v for k,v in prev.items()), "Blocked gradient changed update "+row["order"])


def train(w: int, name: str, model, z: torch.Tensor, u: torch.Tensor, movement: torch.Tensor,
          ids: list, expected: torch.Tensor, verify: bool, pilot: bool) -> dict:
    kind, mode = RECIPES[name]
    net = old.build(w, kind, fit.DEVICE)
    initial = fit.hashes(net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001, foreach=False)
    before = old.wiring(model, net, z[:64], u[:64], expected)
    check(before["same"], "Initial actor outputs changed")
    trace, evidence = [], {}
    for i, sample in enumerate(ids):
        loc = sample.to(z.device)
        proof = {} if i == 0 or (i+1) % 64 == 0 else None
        item = update(model, net, z[loc], u[loc], movement[loc], mode, optimizer, proof)
        if proof is not None:
            evidence.update({f"{i}_{key}":v for key,v in proof.items()})
        item["order"] = digest(sample.numpy())
        trace.append(item)
        if (i+1) % 64 == 0:
            print("Checked credit updates", w, name, i+1, flush=True)
    after = old.wiring(model, net, z[:64], u[:64], expected)
    final = fit.hashes(net)
    check(not after["same"] and all((initial[k] == v) == k.endswith(".initial") for k,v in final.items()),
          "Changed buffer or inactive memory")
    history = old.history_gradient(model, net, z[:64], u[:64])
    check(history is not None and (history > 0.) == (kind != "instant"), "Wrong history dependence")
    result = dict(weight=w, name=name, kind=kind, objective=mode, auxiliary=True,
                  parameters=sum(v.numel() for v in net.parameters()), initial=initial, final=final,
                  history_gradient=history, before=before, after=after, trace=trace)
    if pilot:
        from analysis.mqr_jepa_action_credit import proof
        part = {k.removeprefix("0_"):v for k,v in evidence.items()}
        loc = ids[0].to(z.device)
        proof(model, trace[0], part, mode, z[loc], u[loc], movement[loc])
    else:
        result["evidence"] = fit.retain(CACHE / f"{w}-{name}-audit.npz", evidence, verify)
        check(fit.retain(CACHE / f"{w}-{name}.npz", fit.state(net), verify) == final, "State mismatch")
    return result


def parameters(w: int, name: str, book: dict) -> tuple:
    path = OUT / "fits" / f"{w}-{name}.json"
    check(name in RECIPES and book["weights"][str(w)]["fits"][name] == sha(path), "Changed fit receipt")
    record = read(path)
    check((record["kind"], record["objective"]) == RECIPES[name] and record["weight"] == w
          and record["name"] == name, "Switched trained memory")
    return record, fit.retrieve(CACHE / f"{w}-{name}.npz", record["final"])


def restore(w: int, name: str, book: dict) -> pm.MotionMemory:
    record, arrays = parameters(w, name, book)
    net = old.build(w, record["kind"], fit.DEVICE)
    net.load_state_dict({k:torch.from_numpy(v) for k,v in arrays.items()}, strict=True)
    check(fit.hashes(net) == record["final"], "Wrong restored parameters")
    return net.eval().requires_grad_(False)


def training(gpu: str) -> dict:
    manifest = verified.verified(OUT / "training.json")
    check(manifest["design"] == sha(OUT / "design.json") and read(OUT/"design.json") == design(gpu)
          and manifest["weights"].keys() == set(map(str, TRAIN))
          and all(v["fits"].keys() == RECIPES.keys() for v in manifest["weights"].values()),
          "Unverified training")
    return manifest


def fit_population(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    inventory, raw, _, prior_book = inputs(gpu)
    spec = design(gpu)
    if not args.pilot:
        clips.save(OUT / "design.json", spec, args.verify or args.resume)
        print("Locked actor supervision", sha(OUT/"design.json"), flush=True)
    book = dict(design=None if args.pilot else sha(OUT / "design.json"), weights={})
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            panel = inventory["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            original = fit.hashes(model)
            z,u,_ = old.samples(w, "fit", panel, raw, args.pilot, fit.DEVICE)
            ids = old.batches(w, args.pilot)
            coeff = pm.action_fit(z,u[:,:7])
            movement = pm.motion(u[:,:7], coeff)
            expected = old.original_roll(model, z[:64,0], u[:64,:7])
            info = book["weights"][str(w)] = dict(upstream=panel["weights"], fits={},
                order=digest(torch.cat(ids).numpy()), actions=digest(u.cpu().numpy()),
                projected=digest(z.cpu().numpy()), reference=digest(movement.cpu().numpy()),
                coefficients=digest(coeff.cpu().numpy()))
            if not args.pilot:
                check(all(prior_book["weights"][str(w)][k] == v for k,v in info.items() if k != "fits"),
                      "Training coordinates or data changed")
            for name,(kind,mode) in RECIPES.items():
                path = OUT / "fits" / f"{w}-{name}.json"
                stamp = path.with_suffix(".verified.json" if args.verify else ".submitted.json")
                if args.resume and stamp.is_file():
                    done = read(stamp)
                    check(done == dict(record=sha(path),design=book["design"]), "Changed recovery receipt")
                    info["fits"][name] = done["record"]
                    item, _ = parameters(w, name, book)
                    fit.retrieve(CACHE / f"{w}-{name}-audit.npz", item["evidence"])
                    print("Resumed actor supervision", w, name, flush=True)
                    continue
                record = train(w, name, model, z, u, movement, ids, expected, args.verify, args.pilot)
                check(fit.hashes(model) == original and all(v.grad is None for v in model.parameters()),
                      "Changed base model")
                if mode == "stop":
                    baseline = (old.train(w, kind, model, z, u, movement, ids, expected, False, True)
                                if args.pilot else old.parameters(w, kind, prior_book)[0])
                    blocked(record, baseline)
                if not args.pilot:
                    clips.save(path, record, args.verify)
                    info["fits"][name] = sha(path)
                    clips.save(stamp,dict(record=sha(path),design=book["design"]),False)
                print("Checked actor supervision", w, name, flush=True)
            if args.pilot:
                print("Verified credit pilot", w, len(RECIPES), torch.cuda.max_memory_reserved(),flush=True)
                return
            del model,z,u,coeff,movement,expected
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == design(gpu) and prior_book == prior.trained(gpu), "Changed training inputs")
    verified.seal(OUT / "training.json", book, args.verify)
    print("Verified credit training",len(TRAIN),len(RECIPES),flush=True)


def options(doc: str):
    parser = argparse.ArgumentParser(description=doc)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--verify", action="store_true")
    flags.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    check(not args.resume or not args.pilot, "Cannot resume a wiring test")
    return args


if __name__ == "__main__":
    fit_population(options(__doc__))
