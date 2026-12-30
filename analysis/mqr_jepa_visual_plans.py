"""Recover complete Direct second plans from the development identity trace.

The actor never sees which commands actually ran after the replanning boundary.
Unsent commands are recoverable only if the entire standardized plan digest
and all the actually issued float32 physical commands agree.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_visual_rescues as measured
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, executed, paired, read
from analysis.mqr_jepa_intact_conditioning import initial_blocks
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_eval as e1


def statistics(kind: str, home: Path):
    """Fit on the shared split already independently checked in the source audit."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    prefix, draws = (("progress", measured.progress.DRAWS) if kind == "selection"
                     else ("temporal", measured.temporal.run.DRAWS))
    groups = [read(home/"cache"/f"{prefix}-pusht-{d}.json")["splits"]["train"] for d in draws]
    check(all(t == groups[0] for t in groups), "Inconsistent normalization sets")
    with h5py.File(home/"datasets/pusht_expert_train.h5", "r") as f:
        ids = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].ravel()
        actions = f["action"][:][np.isin(ids, groups[0])]
    return StandardScaler().fit(actions[np.isfinite(actions).all(1)])


@torch.inference_mode()
def solve(model, path: np.ndarray, previous: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same [B,5,10] policy recurrence as upstream given z25, target, previous block."""
    check(path.shape == (len(previous), 7, 192) and previous.shape == (len(path), 1, 10),
          "Wrong live tensor shape")
    device = next(model.parameters()).device
    current = torch.as_tensor(path[:, 0:1].copy(), dtype=torch.float32, device=device)
    goal = torch.as_tensor(path[:, 1].copy(), dtype=torch.float32, device=device)
    history = torch.as_tensor(previous, dtype=torch.float32, device=device)
    actions = []
    for k in range(5):
        z = current[:, -1]
        intent = model.goal_intent(z, goal, 5-k)
        prev = model.action_encoder(history[:, -1:])[:, -1]
        u = model.intent_actor.action_mean(z, intent, prev)
        actions.append(u)
        current, history = model.rollout_one_step(current, u, history, model.predictor.pos_embedding.size(1))
    return torch.stack(actions, dim=1).cpu().numpy(), current[:, 1:].cpu().numpy()


def cell(model, direct: dict, identity: dict, scaler) -> dict:
    check(direct["task"] == "pusht" and direct["split"] == "dev"
          and direct["actuator"] == "nominal" and identity["mode"] == "identity",
          "Requires paired nominal development commands")
    paired(direct, identity)
    trace = identity["trace"]
    call = trace["solver_calls"][1]
    slots = call["slots"]
    path = unpack(trace["identity_latents"][1], len(slots))
    sent = executed(direct)
    stats = np.stack([scaler.mean_, scaler.scale_])
    check(digest(stats) == trace["action_statistics_sha256"], "Scaler drift")
    first = inverse_transform(initial_blocks(identity), stats)
    check(np.array_equal(first[slots], sent[:25, slots].transpose(1, 0, 2)), "First plan drift")
    prior = scaler.transform(first[slots, -5:].reshape(-1, 2)).reshape(len(slots), 1, 10)
    check(digest(prior) == call["inputs"]["action"], "Different normalized previous action")
    plan, predictions = solve(model, path, prior)
    check(digest(plan) == call["plan_sha256"] and [digest(p) for p in plan] == call["per_slot_sha256"]
          and np.array_equal(predictions, path[:, 2:]), "Direct solve did not reproduce exactly")
    commands = inverse_transform(plan, stats)
    for ix, i in enumerate(slots):
        t = trace["live_steps"][i]
        check(commands[ix, :t-25].tobytes() == sent[25:t, i].tobytes(), "Issued action changed")
    return dict(slots=slots, plan=plan.tolist(), plan_sha256=digest(plan), predictions=digest(predictions),
                history=digest(prior), commands=digest(commands), consumed=sum(trace["live_steps"][i]-25
                                                                                for i in slots))


def report(kind: str) -> dict:
    gpu = e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context
    import stable_worldmodel as swm

    home = e1.DEFAULT_HOME
    folder = measured.WORK / measured.CASES[kind]
    source = folder / "measured_rescues.json"
    check(measured.report(kind) == read(source), "Unverified input panel")
    scaler = statistics(kind, home)
    rows = {}
    for weight in TRAIN:
        policy = e1.checkpoint(home, "pusht", weight)
        model = swm.wm.utils.load_pretrained(policy).eval().requires_grad_(False).to("cuda")
        for path in sorted(folder.glob(f"dev-pusht-s{weight}-e*-identity.json")):
            identity = read(path)
            check(identity["physical_gpu_uuid"] == gpu, "Different CUDA device")
            key = path.stem.removesuffix("-identity")
            with sdpa_kernel_context("math"):
                rows[key] = cell(model, read(folder/f"{key}-direct.json"), identity, scaler)
            print(key, len(rows[key]["slots"]), "plans matched", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    check(len(rows) == 18, "Incomplete panel")
    return dict(scope="development_frozen_reconstruction", gpu=gpu, kind=kind, parent=e1.sha256_file(source),
                stats=np.stack([scaler.mean_, scaler.scale_]).tolist(), cells=rows,
                sources={**e1.runtime_hashes(), "replay": e1.sha256_file(Path(__file__))})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=measured.CASES)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = report(args.kind)
    target = measured.WORK / measured.CASES[args.kind] / "complete_plans.json"
    if args.verify or target.exists():
        check(read(target) == data, "Plan reconstruction changed")
    else:
        e1.write_json(target, data)


if __name__ == "__main__":
    main()
