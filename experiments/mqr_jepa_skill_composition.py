"""Test the frozen reuse bank on a disjoint paired panel with lateral reversals.

No action head is refitted. Recover longitudinal centres only from prior support
probes. The controller receives no identity, hidden parameters or test outcomes.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from experiments import mqr_jepa_action_skills as a
from experiments import mqr_jepa_route_a_p1 as p1
from experiments import mqr_jepa_skill_forks as f
from experiments import mqr_jepa_skill_reuse as r
from mqr.jepa.action_skill import BASE, Library
from mqr.jepa.drive_frame import fallback_frame, lateral_response, majority_frame
from mqr.jepa.local_skill import LocalLibrary


OFFSETS, SIZE = {"compose": 100, "check": 200}, 24
ARCHIVE = r.ARCHIVE.parent / "reuse"


@torch.no_grad()
def prefix(model: p1.BidirectionalMQRJEPAWorldModel, eps: list) -> dict:
    """Use only the first three x commands and four observations for matching."""
    obs = np.stack([ep.obs_seq[:4] for ep in eps])
    u = np.stack([ep.hist_actions[:3] for ep in eps])
    if obs.shape[1:] != (4, 16) or u.shape[1:] != (3, 2) or np.any(u[:, :, 1]):
        raise ValueError("Expected a pure x probe")
    state = model.reset_online_state(len(eps))
    _, _, state, _ = model.step_online_rings(obs[:, 0], np.zeros_like(u[:, 0]), state)
    errors = []
    for i in range(3):
        _, _, state, info = model.step_online_rings(obs[:, i+1], u[:, i], state)
        errors.append(info["delta_jepa"].numpy())
    return dict(jepa=np.concatenate(errors, axis=1), velocity=obs[:, 1:, 2].copy())


def direction(eps: list) -> np.ndarray:
    return lateral_response(np.stack([ep.obs_seq[:10] for ep in eps]),
                            np.stack([ep.hist_actions[:9] for ep in eps]))


def recover(model: p1.BidirectionalMQRJEPAWorldModel, env: p1.PushCubeV4Env,
            row: dict, arm: str) -> tuple[LocalLibrary, int, dict]:
    """Reload only the admitted heads, retaining forward-compatible responses."""
    seed = row["seed"]
    live = LocalLibrary.unpack(json.dumps(row["policies"][arm]).encode())
    reference = [f.episode(env, seed, "nominal", i, split="support") for i in range(12)]
    source = majority_frame(direction(reference))
    if not source:
        raise ValueError("Ambiguous reference frame")
    lookup = {k: LocalLibrary.from_reference(x) for k, x in prefix(model, reference).items()}
    check = LocalLibrary.from_reference(a.keys(model, reference, "ring"))
    for j, step in enumerate(row["adaptation"], 1):
        ver = step[arm]["version"]
        if step[arm]["decision"]["winner"] == "keep":
            continue
        support = [f.episode(env, seed, step["setting"], j*100+i, split="support")
                   for i in range(a.BATCH*a.ROUNDS)]
        head = live.heads[ver]
        check = check.extend(a.keys(model, support, "ring"), head)
        if majority_frame(direction(support)) == source:
            lookup = {k: lookup[k].extend(x, head) for k, x in prefix(model, support).items()}
    if check.pack() != live.pack():
        raise ValueError("Support reconstruction differs from the frozen bank")
    return live, source, lookup


def propose(model: p1.BidirectionalMQRJEPAWorldModel, eps: list, banks: dict) -> tuple[dict, dict]:
    """Lock head choices and frame changes before any navigation rollout."""
    signs, early = direction(eps), prefix(model, eps)
    full = a.keys(model, eps, "ring")
    direct = np.ones(len(eps), int)
    proposals = {"base": ((BASE,)*len(eps), direct)}
    diagnostics = dict(positive=int((signs > 0).sum()), negative=int((signs < 0).sum()),
                       ambiguous=int((signs == 0).sum()))
    for name, (live, reference, lookup) in banks.items():
        idx = live.route(full)
        frame = fallback_frame(idx, signs, reference)
        before = tuple(live.heads[i] for i in idx)
        if name == "selected":
            proposals["prior"] = (before, direct)
            proposals["sign_only"] = (before, frame)
            unbounded = Library(live.keys, live.heads).route(full)
            proposals["unbounded"] = (tuple(live.heads[i] for i in unbounded), direct)
            diagnostics["reversed"] = int((frame < 0).sum())
        for key, lib in lookup.items():
            if name != "selected" and key != "jepa":
                continue
            matched = lib.route(early[key])
            choice = tuple(lib.heads[j] if change < 0 else old for j, change, old in
                           zip(matched, frame, before, strict=True))
            method = key if name == "selected" else "static_guard"
            proposals[method] = (choice, frame)
            diagnostics[method] = np.bincount(matched[frame < 0], minlength=len(lib.heads)).tolist()
            if method == "jepa":
                proposals["skill_only"] = (choice, direct)
                # Only switch frames when a trained correction can be reused.
                proposals["matched"] = (choice, np.where(matched != 0, frame, 1))
    return proposals, diagnostics


def evaluate(model: p1.BidirectionalMQRJEPAWorldModel, eps: list, banks: dict) -> dict:
    proposals, diagnostics = propose(model, eps, banks)
    outputs, cache = {}, {}
    for name, (heads, signs) in proposals.items():
        pair = heads, tuple(signs)
        if pair not in cache:
            cache[pair] = a.execute(model, eps, list(heads), lateral_sign=signs)
        outputs[name] = cache[pair]
    return dict(routes=diagnostics, methods={k: a.paired(outputs["base"], v) for k, v in outputs.items()},
                matched_vs_prior=a.paired(outputs["prior"], outputs["matched"]),
                vs={k: a.paired(v, outputs["jepa"]) for k, v in outputs.items() if k != "jepa"})


def run(seed: int, cache: Path, panel: str = "compose") -> dict:
    offset = OFFSETS[panel]
    model, source = f.source(seed, cache)
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    row = json.loads((ARCHIVE / f"{seed}.json").read_text())
    if row["source"] != source or row["seed"] != seed:
        raise ValueError("Incorrect archive")
    banks = {arm: recover(model, env, row, arm) for arm in ("selected", "static_guard")}
    old = [f.start_id(ep) for ep in r.transfer_panel(env, seed, "nominal", a.TEST)]
    if sha256("".join(old).encode()).hexdigest() != row["start_digest"]:
        raise ValueError("Wrong transfer split")
    if panel == "check":
        old.extend(f.start_id(e) for e in r.transfer_panel(
            env, seed, "nominal", SIZE, offset=OFFSETS["compose"]))
    results, starts = {}, None
    for name in r.PANELS:
        eps = r.transfer_panel(env, seed, name, SIZE, offset=offset)
        ids = [f.start_id(e) for e in eps]
        if len(set(ids)) != SIZE or set(old).intersection(ids) or (starts and ids != starts):
            raise ValueError("Overlapping or unpaired transfer starts")
        starts = ids
        results[name] = evaluate(model, eps, banks)
        print(seed, name, {k: v["success"] for k, v in results[name]["methods"].items()}, flush=True)
    return dict(seed=seed, source=source, offset=offset, test_per_setting=SIZE,
                start_digest=sha256("".join(starts).encode()).hexdigest(), settings=results,
                lookup={k: dict(reference=sgn, **{m: json.loads(v.pack()) for m, v in keys.items()})
                        for k, (_, sgn, keys) in banks.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".external/jepa-study/cache/p1"))
    parser.add_argument("--seed", type=int, choices=p1.DEV_SEEDS, required=True)
    parser.add_argument("--panel", choices=tuple(OFFSETS), default="compose")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    f.emit(run(args.seed, args.cache, args.panel), args.out, args.verify)


if __name__ == "__main__":
    main()
