"""Generate causal, closed-loop-compatible second plans before any physical forks."""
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
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_actor_control as budget
from experiments import mqr_jepa_learned_history as train

lh, enc, e1, frames = train.lh, train.enc, train.e1, train.frames
CACHE = enc.HOME/"cache/pusht-learned-control"
OUTPUT = frames.OUT/"learned_plans.json"
ARMS = (*train.ARMS, "first_only")
DEVICE = "cuda:0"


def versions() -> dict:
    paths = (Path(__file__), Path(budget.__file__), train.OUTPUT, ROOT/"analysis/mqr_jepa_intact_guarded.py")
    return {**train.versions(), **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}}


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as handle:
        result = {k: handle[k] for k in handle.files}
    check({k: digest(v) for k, v in result.items()} == hashes, "Changed second-stage plan")
    return result


def retain(first: lh.Plan, arm: str, net: lh.HistoryNetwork | None) -> lh.Prior | None:
    return net.retain(first, arm in ("swap_first", "frozen_swap")) if net and arm != "erase_both" else None


@torch.inference_mode()
def decide(model, nets: dict, first: lh.Plan, slots: torch.Tensor, z: torch.Tensor, goal: torch.Tensor,
           previous: torch.Tensor) -> tuple[dict, dict]:
    """Only original first-plan tensors and the live second solve are available."""
    rows, work, stored = [], None, {}
    history_size = model.predictor.pos_embedding.size(1)
    for arm in ARMS:
        net = nets.get(train.branch(arm)[0])
        held = retain(first, arm, net)
        stored[arm] = held.nbytes if held is not None else 0
        if held is not None:
            held = held.select(slots)
            if arm == "erase_error":
                held = lh.Prior(held.state, z)
            if arm == "erase_memory":
                held = lh.Prior(torch.zeros_like(held.state), held.endpoint)
        states, hist = z[:, None], previous[:, None]
        sent, actor_input, residual = [], [], []
        calls, hooks = budget.budget(model)
        try:
            for step in range(5):
                current = states[:, -1]
                extra = torch.zeros_like(previous)
                if step > 0 and (arm != "first_only" or step == 1):
                    prefix = lh.Plan(z, goal, states[:, 1:], torch.stack(sent, 1))
                    proposal, delta = train.predict(prefix, arm, net, held)
                    current, extra = proposal[:, -1], delta[:, -1]
                embedding = model.action_encoder(hist[:, -1:])[:, -1]
                intent = model.goal_intent(current, goal, 5-step)
                actor = model.intent_actor.action_mean(current, intent, embedding)
                chosen = actor+extra if arm in lh.ACTION_HEADS and step else actor
                sent.append(chosen)
                actor_input.append(current)
                residual.append(extra)
                states, hist = model.rollout_one_step(states, chosen, hist, history_size)
        finally:
            for handle in hooks:
                handle.remove()
        check(tuple(map(len, calls.values())) == (0, 5, 5, 10) and (work is None or work == calls),
              "Inconsistent backbone query budget")
        work = calls
        rows.append((torch.stack(sent, 1), torch.stack(actor_input, 1), torch.stack(residual, 1), states[:, 1:]))
    arrays = {name: torch.stack([r[i] for r in rows]).cpu().numpy()
              for i, name in enumerate(("commands", "input", "delta", "path"))}
    return arrays, dict(calls=work, retained=stored)


def cell(model, nets: dict, key: str, meta: dict) -> tuple[dict, dict]:
    with np.load(enc.CACHE/(key+".npz"), allow_pickle=False) as source:
        parts = {}
        for k in ("start", "goal", "path", "commands", "slots", "previous"):
            x = source[k]
            check(digest(x) == meta["sha256"][k], "Unverified initial data")
            parts[k] = x[:100] if k in ("path", "commands") else x
    first = lh.Plan(*(torch.as_tensor(parts[k][:100], device=DEVICE)
                      for k in ("start", "goal", "path", "commands")))
    slots = parts["slots"][100:]
    inputs = [torch.as_tensor(parts[k][100:], device=DEVICE) for k in ("slots", "start", "goal", "previous")]
    plans, costs = decide(model, nets, first, *inputs)
    base = train.visible(key, meta)
    cmd = plans["commands"]
    check(np.array_equal(cmd[0], base["commands"][100:]) and np.array_equal(plans["path"][0], base["path"][100:])
          and np.all(cmd[:, :, 0] == cmd[0, :, 0]) and np.all(plans["input"][:, :, 0] == parts["start"][100:]),
          "Different Direct or changed first block")
    plans["physical"] = inverse_transform(cmd, np.asarray(meta["scaler"]))
    plans["slots"] = slots
    check(all(np.isfinite(v).all() for v in plans.values()), "Nonfinite proposed plans")
    return plans, costs


def generate(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    fitted = read(train.OUTPUT)
    panels, parent = train.prior.inputs()
    check(fitted["code"] == train.versions() and fitted["gpu"] == gpu and fitted["parent"] == parent,
          "Unverified fitted controllers")
    CACHE.mkdir(parents=True, exist_ok=True)
    report = dict(code=versions(), arms=list(ARMS), gpu=gpu, panels={})
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", weight)
            sha = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(DEVICE)
            nets = train.restore(weight, fitted["weights"][str(weight)])
            for key in sorted(fitted["evaluation"]):
                meta = panels[key]
                if meta["weight"] != weight:
                    continue
                check(meta["checkpoint"] == sha and meta["panel"] in ("validation", "replication"),
                      "Wrong development checkpoint or input")
                arrays, costs = cell(model, nets, key, meta)
                hashes = {k: digest(v) for k, v in arrays.items()}
                if verify or (CACHE/(key+".npz")).exists():
                    load(key, hashes)
                else:
                    with (CACHE/(key+".npz")).open("xb") as h:
                        np.savez(h, **arrays)
                report["panels"][key] = dict(panel=meta["panel"], weight=weight, draw=meta["draw"],
                                             arrays=hashes, replanned=len(arrays["slots"]), **costs)
                print("Committed control", key, flush=True)
            check(train.snapshot(nets) == fitted["weights"][str(weight)]["weights"], "Test-time change")
            del nets, model
            gc.collect()
            torch.cuda.empty_cache()
    check(len(report["panels"]) == 36 and report["code"] == versions(), "Missing commitments")
    frames.save(OUTPUT, report, verify)
    print("Verified learned control", len(report["panels"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    generate(parser.parse_args().verify)
