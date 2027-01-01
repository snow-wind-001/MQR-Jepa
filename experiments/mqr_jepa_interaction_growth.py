"""Grow an interaction-dependent P1 memory on the frozen skills-04 policy.

The fitted increment feeds the original JEPA predictor, actor and value head
inside every MPC call. Fit on a common set of completed rollouts. Compare
all estimators on the same untouched trajectories and in new physical runs.
"""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments import mqr_jepa_skill_composition as c
from experiments import mqr_jepa_skill_forks as f
from experiments import mqr_jepa_route_a_p1 as p1
from mqr.jepa.action_skill import ActionBatch
from mqr.jepa.interaction_ring import GrowingMemory, MemoryBranch

MODES = ("ring", "instant", "gru", "cache")
SETTINGS = ("nominal", "light", "heavy", "slippery_light", "heavy_sticky", "aniso_lateral_skew")
# Two body-only interventions. Lock the nominal pusher gear and damping.
BODY = {"light": {"cube_mass": .24, "floor_friction": .09},
        "heavy": {"cube_mass": 1.55, "floor_friction": .80}}


def episode(env: p1.PushCubeV4Env, seed: int, setting: str, i: int, split: int):
    """A disjoint start per index, shared across interventions in the same split."""
    if seed not in p1.DEV_SEEDS or setting not in SETTINGS or i < 0 or split < 0:
        raise ValueError("Invalid development episode")
    rng = np.random.SeedSequence([20270105, seed, split, i])
    geom, jitter = rng.generate_state(2, np.uint64)
    return p1._build_probe_dynamics_episode(
        env, regime_name="nominal" if setting in BODY else setting, geom_seed=int(geom),
        phys_jitter_seed=int(jitter), shift_split="nominal" if setting == "nominal" else "heldout_unseen",
        custom_phys_override=BODY.get(setting))


def prepare(seed: int, cache: Path) -> tuple:
    model, source = f.source(seed, cache)
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    old = json.loads((c.ARCHIVE / f"{seed}.json").read_text())
    if source != old["source"] or seed != old["seed"]:
        raise ValueError("Unexpected P1 source")
    return model, source, env, {"selected": c.recover(model, env, old, "selected")}


def token(delta: torch.Tensor, prev: torch.Tensor, obs: np.ndarray) -> torch.Tensor:
    """After-transition innovation, canonical command and four visible velocities."""
    return torch.cat((delta, prev, torch.as_tensor(obs[:, [2, 3, 6, 7]])), -1)


@torch.no_grad()
def rollout(model, eps: list, plan: tuple, branches: tuple = (), *, probe_reset: bool = False) -> dict:
    """Real navigation. Returned outcomes never enter this episode's policy."""
    n = len(eps)
    heads, sign = plan
    if model.training or n == 0 or len(heads) != n or sign.shape != (n,) or not np.isin(sign, [-1, 1]).all():
        raise ValueError("Frozen controller and one motor frame per episode required")
    act = ActionBatch(list(heads))
    frame = np.column_stack((np.ones(n), sign)).astype(np.float32)
    envs = [p1.PushCubeV4Env(p1.make_p1_env_config()) for _ in eps]
    for env, ep in zip(envs, eps, strict=True):
        obs0 = env.reset(goal_xy=ep.goal_xy, qpos=ep.init_qpos, qvel=ep.init_qvel, env_params=ep.env_params)
        p1._stationary_reading(obs0, ep.obs_seq[-1])
    observed = np.stack([ep.obs_seq for ep in eps])
    commands = np.stack([ep.hist_actions for ep in eps])*frame[:, None]
    goal = model.encode(torch.tensor(np.stack([ep.goal_obs for ep in eps])))[1]
    state = model.reset_online_state(n)
    prev = torch.zeros(n, 2)
    tokens = []
    for t in range(p1.STAGE_STEPS):
        _, _, state, info = model.step_online_rings(observed[:, t], prev, state)
        if 1 <= t <= 10:
            tokens.append(token(info["delta_jepa"], prev, observed[:, t]))
        prev = torch.from_numpy(commands[:, t])
    hidden = [b.initial(n) for b in branches]
    if not probe_reset:
        for x in tokens:
            hidden = [b.write(x, h) for b, h in zip(branches, hidden, strict=True)]
    current = observed[:, -1].copy()
    mpc = p1.CandidateMPCController(model)
    wins, walls = np.zeros((2, n), bool)
    steps = np.zeros(n, int)
    traces = [sha256() for _ in eps]
    records = {k: [] for k in ("z", "memory", "action", "nominal")}
    for t in range(p1.MAX_NAV_STEPS):
        _, z, state, info = model.step_online_rings(current, prev, state)
        if t:
            x = token(info["delta_jepa"], prev, current)
            tokens.append(x)
            hidden = [b.write(x, h) for b, h in zip(branches, hidden, strict=True)]
        memory = state.m_t
        for b, h in zip(branches, hidden, strict=True):
            memory = memory + b.read(h)
        nominal, _ = mpc.evaluate_candidates(z, memory, goal, prev, ring_readouts=state.ring_readouts)
        prev = torch.from_numpy(act.step(nominal.numpy(), current))
        sent = prev.numpy()*frame
        records["z"].append(z)
        records["memory"].append(state.m_t)
        records["action"].append(prev)
        records["nominal"].append(nominal)
        for i in np.flatnonzero(~(wins | walls)):
            current[i], wins[i], walls[i] = f.advance(envs[i], sent[i])
            steps[i] += 1
            traces[i].update(sent[i].tobytes())
        if (wins | walls).all():
            break
    records["z"].append(model.encode(torch.from_numpy(current))[1])
    records["tokens"] = tokens
    result = {k: torch.stack(v, 1) for k, v in records.items()}
    result.update(goal=goal, success=torch.from_numpy(wins), wall=torch.from_numpy(walls),
                  steps=torch.from_numpy(steps), commands=np.array([x.hexdigest() for x in traces]))
    return result


def losses(model, row: dict, memory: torch.Tensor, origins: tuple) -> tuple:
    """Score real continuations only. No reset, padding or post-terminal labels."""
    i, t = origins
    z, m, g = row["z"][i, t], memory[i, t], row["goal"][i]
    action = row["action"][i, t]
    v = model.predict_value_outcomes(z, m, g, action)[0].flatten()
    prev = row["action"][i, (t-1).clamp_min(0)] * (t > 0)[:, None]
    actor = model.propose_action(z, m, g, prev)
    ok = row["success"][i].float()
    values = {"brier": (v-ok).square().mean(),
              "actor": ((actor-row["nominal"][i, t]).square().mean(1)*ok).sum()/ok.sum().clamp_min(1)}
    p = z
    for k in range(5):
        u = row["action"][i, (t+k).clamp_max(row["action"].shape[1]-1)]
        p = model.predict_next(p, m, u)
        if k in (0, 2, 4):
            valid = t+k < row["steps"][i]
            target = row["z"][i, (t+k+1).clamp_max(row["z"].shape[1]-1)]
            values[f"mse{k+1}"] = ((p-target).square().mean(1)*valid).sum()/valid.sum().clamp_min(1)
    return values, (actor, v)


def objective(values: dict) -> torch.Tensor:
    return (values["mse1"] + .5*values["mse3"] + .25*values["mse5"]
            + .1*values["brier"] + .2*values["actor"])


def valid_origins(row: dict) -> tuple:
    pos = torch.arange(row["memory"].shape[1], device=row["steps"].device)
    return (pos[None] < row["steps"][:, None]).nonzero(as_tuple=True)


def tensor_data(row: dict, device) -> dict:
    return {k: x.to(device) for k, x in row.items() if torch.is_tensor(x)}


def fit(model, data: dict, branch: MemoryBranch, steps: int, seed: int, *, readout=False) -> MemoryBranch:
    """Train from frozen logged transitions, never from a candidate's test returns."""
    device = data["tokens"].device
    branch.to(device).requires_grad_(not readout)
    branch.projection.requires_grad_(True)
    optim = torch.optim.Adam([p for p in branch.parameters() if p.requires_grad], lr=.014)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    ids = valid_origins(data)
    for _ in range(steps):
        idx = torch.randint(len(ids[0]), (256,), generator=rng).to(device)
        memory = data["memory"] + branch(data["tokens"])
        values, _ = losses(model, data, memory, (ids[0][idx], ids[1][idx]))
        loss = objective(values) + .002*branch.projection.weight.square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(branch.parameters(), 1., error_if_nonfinite=True)
        optim.step()
    return branch.cpu().requires_grad_(False).eval()


@torch.no_grad()
def metrics(model, row: dict, branch: MemoryBranch | None = None) -> dict:
    m = row["memory"]
    ids = valid_origins(row)
    base, (act, val) = losses(model, row, m, ids)
    if branch is not None:
        m = m + branch(row["tokens"])
    vs, (a, v) = losses(model, row, m, ids)
    return {**{k: float(x) for k, x in vs.items()}, "objective": float(objective(vs)),
            "action_change": float((a-act).abs().mean()), "value_change": float((v-val).abs().mean()),
            "memory_change": float((m-row["memory"])[ids].abs().mean())}


def paired(ref: dict, row: dict, select: slice = slice(None)) -> dict:
    x, y = ref["success"][select], row["success"][select]
    commands = row["commands"][select]
    return dict(n=len(x), success=int(y.sum()), collisions=int(row["wall"][select].sum()),
                saved=int((y & ~x).sum()), lost=int((x & ~y).sum()),
                changed=int((commands != ref["commands"][select]).sum()),
                digest=sha256(commands.tobytes()+y.numpy().tobytes()
                              +row["wall"][select].numpy().tobytes()).hexdigest())


def configure() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    p1.validate_compute_device("cuda:0", 1)


def run(seed: int, cache: Path) -> dict:
    model, source, env, banks = prepare(seed, cache)
    def data(split, count):
        eps = [episode(env, seed, k, i, split) for k in SETTINGS for i in range(count)]
        ids = [f.start_id(e) for e in eps]
        if len(set(ids)) != count or ids != ids[:count]*len(SETTINGS):
            raise ValueError("Mismatched physical starts")
        return eps, set(ids), c.propose(model, eps, banks)[0]["jepa"]

    support, train_ids, train_plan = data(0, 8)
    test, test_ids, plan = data(1, 12)
    if train_ids & test_ids:
        raise ValueError("Support/test overlap")
    fixed_slot = MemoryBranch("ring", seed)
    training = tensor_data(rollout(model, support, train_plan), "cuda:0")
    frozen = copy.deepcopy(model).to("cuda:0")
    reference = rollout(model, test, plan)
    original = c.a.execute(model, test, list(plan[0]), lateral_sign=plan[1])
    if (not np.array_equal(reference["commands"], original["commands"])
            or not np.array_equal(reference["success"].numpy(), original["success"])
            or not np.array_equal(reference["wall"].numpy(), original["collision"])):
        raise RuntimeError("Disabled growth did not reproduce skills-04")
    rows = {}
    def record(name, result, branch=None):
        rows[name] = dict(paired=paired(reference, result),
                          by_setting={s: paired(reference, result, slice(i*12, (i+1)*12))
                                      for i, s in enumerate(SETTINGS)},
                          parameters=sum(p.numel() for p in branch.parameters()) if branch else 0)
        if name != "probe_reset":
            rows[name]["matched"] = metrics(model, reference, branch)
        print(seed, name, rows[name]["paired"]["success"], flush=True)

    record("skills04", reference)
    weights = {}
    for mode in MODES:
        bank = GrowingMemory()
        new = bank.grow(mode, seed)
        learned = fit(frozen, training, new, 24, seed)
        record(mode, rollout(model, test, plan, (learned,)), learned)
        if mode == "ring":
            record("probe_reset", rollout(model, test, plan, (learned,), probe_reset=True), learned)
            fixed_slot.load_state_dict(learned.state_dict())
            record("preallocated", rollout(model, test, plan, (fixed_slot,)), fixed_slot)
            if rows[mode] != rows["preallocated"]:
                raise RuntimeError("Storage timing changed an equal-weight controller")
            weights = {k: v.tolist() for k, v in learned.state_dict().items()}
    return dict(seed=seed, source=source, support_n=len(support), support_steps=int(training["steps"].sum()),
                test_n=len(test), training_steps=24, methods=rows, learned_ring=weights)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=p1.DEV_SEEDS, required=True)
    p.add_argument("--cache", type=Path, default=Path(".external/jepa-study/cache/p1"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    configure()
    f.emit(run(args.seed, args.cache), args.out, args.verify)


if __name__ == "__main__":
    main()
