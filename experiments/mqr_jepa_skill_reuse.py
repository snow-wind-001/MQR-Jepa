"""Local admission and delayed, no-update skill reuse on paired PushCube starts.

Recreate the exact development support of skills-02-online. After all decisions,
test on a new transfer split shared across physics. Keep the unbounded archive
as a frozen comparator. Never adapt to transfer outcomes.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from experiments import mqr_jepa_action_skills as a
from experiments import mqr_jepa_route_a_p1 as p1
from experiments import mqr_jepa_skill_forks as f
from mqr.jepa.action_skill import BASE, Head, Library
from mqr.jepa.local_skill import LocalLibrary
from mqr.jepa.skill_lifecycle import SkillBank, Trial


ARCHIVE = Path(__file__).resolve().parents[1] / "analysis" / "skill_checkpoints" / "actions"
COMBOS = ("slippery_light_reverse", "heavy_sticky_reverse")
PANELS = (*p1.ALL_REGIMES, *COMBOS)


def transfer_panel(env: p1.PushCubeV4Env, seed: int, name: str, n: int, *, offset: int = 0) -> list:
    """Identical starts, goals and jitter draws. Change only y gear for combinations."""
    if (name not in PANELS or seed not in p1.DEV_SEEDS or not 1 <= n <= 100
            or not 0 <= offset <= 1000-n):
        raise ValueError("Unknown transfer panel")
    episodes = []
    for i in range(offset, offset+n):
        if name in COMBOS:
            pair = np.random.SeedSequence([20270101, seed, 4, i]).generate_state(2, np.uint64)
            ep = p1._build_probe_dynamics_episode(
                env, regime_name=name.removesuffix("_reverse"), geom_seed=int(pair[0]),
                phys_jitter_seed=int(pair[1]), shift_split="heldout_unseen",
                custom_phys_override={"gear_ratio_y": -1.})
        else:
            ep = f.episode(env, seed, name, i, split="transfer")
        episodes.append(ep)
    return episodes


def admit(model: p1.BidirectionalMQRJEPAWorldModel, bank: SkillBank,
          samples: np.ndarray, heads: dict[str, Head], reference: list, support: list,
          validation: list, old: list) -> dict:
    """Re-evaluate every contender with the current bank and the same anchor rules."""
    prior = LocalLibrary.unpack(bank.active.payload)
    ops = dict(zip(a.MODES, a.OPS, strict=True))
    menu = {"keep": ("keep", prior.pack())}
    for name, head in heads.items():
        menu[name] = (ops[name], prior.extend(samples, head).pack())
    bank.stage(menu, support_ids=map(f.start_id, reference + support),
               target_ids=map(f.start_id, validation), old_ids=map(f.start_id, old))
    trials = []
    for name, (op, data) in menu.items():
        lib = LocalLibrary.unpack(data)
        target = a.outcomes(validation, a.routed(model, lib, validation)[0])
        anchors = a.outcomes(old, a.routed(model, lib, old)[0])
        trials.append(Trial(name, op, target, anchors, data))
    decision = bank.commit(trials, min_gain=2)
    return dict(decision=asdict(decision), version=bank.active.version,
                digest=sha256(bank.active.payload).hexdigest())


def evaluate(model: p1.BidirectionalMQRJEPAWorldModel, eps: list,
             policies: dict[str, LocalLibrary | Library], earlier: LocalLibrary | None) -> dict:
    """Reuse a physical result only for identical per-row heads on these starts."""
    probes = {k: a.keys(model, eps, k) for k in ("ring", "mean")}
    live = policies["selected"]
    methods = {}
    actions = {}

    def execute(heads: tuple[Head, ...]) -> dict:
        if heads not in actions:
            actions[heads] = a.execute(model, eps, list(heads))
        return actions[heads]

    base = execute((BASE,)*len(eps))
    methods["base"] = a.paired(base, base)
    if earlier is not None:
        policies = {**policies, "at_stage_end": earlier}
    routes, outcomes = {}, {}
    for name, lib in policies.items():
        indices = lib.route(probes["mean" if name == "mean_key" else "ring"])
        routes[name] = np.bincount(indices, minlength=len(lib.heads)).tolist()
        result = execute(tuple(lib.heads[i] for i in indices))
        methods[name] = a.paired(base, result)
        outcomes[name] = result
    # Mask older responses *after* routing. No refit or forced switch to the latest.
    idx = live.route(probes["ring"])
    latest = execute(tuple(live.heads[i] if i == len(live.heads)-1 else BASE for i in idx))
    methods["latest_only"] = a.paired(base, latest)
    result = dict(methods=methods, routes=routes, vs_latest=a.paired(latest, outcomes["selected"]))
    if earlier is not None:
        prev = outcomes["at_stage_end"]
        final = outcomes["selected"]
        result["retention"] = dict(**a.paired(prev, final), new_walls=int(
            (final["collision"] & ~prev["collision"]).sum()))
    return result


def run(seed: int, cache: Path) -> dict:
    model, source = f.source(seed, cache)
    original = json.loads((ARCHIVE / f"{seed}.json").read_text())
    if source != original["source"] or seed != original["seed"]:
        raise ValueError("Unexpected source archive")
    frozen = Library.unpack(json.dumps(original["policy"]).encode())
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    seen = set()

    def panel(setting: str, split: str, n: int, offset: int) -> list:
        eps = [f.episode(env, seed, setting, offset+i, split=split) for i in range(n)]
        ids = {f.start_id(e) for e in eps}
        if len(ids) != n or ids & seen:
            raise ValueError("Repeated development geometry")
        seen.update(ids)
        return eps

    reference = panel("nominal", "support", 12, 0)
    old = panel("nominal", "anchor", a.ANCHOR, 0)
    initial = LocalLibrary.from_reference(a.keys(model, reference, "ring"))
    bank, static = SkillBank(initial.pack()), SkillBank(initial.pack())
    snapshots = {"nominal": initial}
    all_static = Library(initial.keys, initial.heads)
    average = LocalLibrary.from_reference(a.keys(model, reference, "mean"))
    logs = []
    order = np.random.default_rng(seed).permutation(p1.TARGET_REGIMES).tolist()
    for j, name in enumerate(order, 1):
        support = panel(name, "support", a.BATCH*a.ROUNDS, j*100)
        val = panel(name, "validation", a.VALID, j*100)
        heads, trace = a.fit(model, support, seed*10+j)
        baseline = original["adaptation"][j-1]
        if name != baseline["setting"] or trace != baseline["rounds"]:
            raise ValueError("Support feedback does not match the prior experiment")
        samples = a.keys(model, support, "ring")
        full = admit(model, bank, samples, heads, reference, support, val, old)
        simple = admit(model, static, samples, {"static": heads["static"]}, reference, support, val, old)
        snapshots[name] = LocalLibrary.unpack(bank.active.payload)
        all_static = all_static.extend(samples.mean(0), heads["static"])
        winner = full["decision"]["winner"]
        if winner != "keep":
            average = average.extend(a.keys(model, support, "mean"), heads[winner])
        logs.append(dict(setting=name, selected=full, static_guard=simple))
        print(seed, name, winner, simple["decision"]["winner"], flush=True)
        if j < len(order):
            old += panel(name, "anchor", a.ANCHOR, j*100)

    final = LocalLibrary.unpack(bank.active.payload)
    if final.heads != average.heads:
        raise RuntimeError("Mismatched routing ablation")
    policies = dict(selected=final, static_guard=LocalLibrary.unpack(static.active.payload),
                    all_static=all_static, prior=frozen, mean_key=average,
                    unbounded=Library(final.keys, final.heads))
    # Exclude the full earlier test split as well as every support and validation ID.
    for k, name in enumerate(p1.ALL_REGIMES):
        panel(name, "test", a.TEST, k*100)
    results, starts = {}, None
    for name in PANELS:
        eps = transfer_panel(env, seed, name, a.TEST)
        ids = [f.start_id(e) for e in eps]
        if len(set(ids)) != a.TEST or seen.intersection(ids) or (starts and ids != starts):
            raise ValueError("Overlapping or unmatched transfer starts")
        starts = ids
        r = evaluate(model, eps, policies, snapshots.get(name))
        results[name] = r
        print(seed, name, {k: v["success"] for k, v in r["methods"].items()}, flush=True)
    return dict(seed=seed, source=source, adaptation=logs, settings=results,
                test_per_setting=a.TEST, development_starts=len(seen),
                start_digest=sha256("".join(starts).encode()).hexdigest(),
                policies={k: json.loads(lib.pack()) for k, lib in policies.items()
                          if k not in ("prior", "unbounded")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".external/jepa-study/cache/p1"))
    parser.add_argument("--seed", type=int, choices=p1.DEV_SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    f.emit(run(args.seed, args.cache), args.out, args.verify)


if __name__ == "__main__":
    main()
