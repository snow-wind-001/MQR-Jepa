"""Run matched public LeWM PushT controls through the original World and CEMSolver."""
from __future__ import annotations

import argparse
from importlib import import_module, util
from importlib.metadata import version
from pathlib import Path
import sys
from unittest.mock import patch

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_real_lewm as released
from mqr.jepa import command_spectrum as motor


REFERENCE = ROOT / "UsedCode/JEPA/le-wm"
HOME = released.visual.HOME
DATA = HOME / "datasets/pusht_expert_train.h5"
CACHE, OUT = HOME / "cache/lewm_push", released.BASE / "lewm_push"
SEEDS = dict(pilot=744191, dev=744190, public=42)
COUNT = dict(pilot=2, dev=50, public=50)
archive, seal = released.archive, released.seal


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", choices=SEEDS, required=True)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check((args.part == "pilot") == bool(args.pilot) and args.pilot >= 0, "Use an isolated wiring trial")
    return args


def paths(args) -> tuple[Path, Path]:
    if args.pilot:
        p = CACHE / f"trial{args.pilot}"
        return p, p / "arrays"
    return OUT / args.part, CACHE / args.part


def source():
    spec = util.spec_from_file_location("released_eval", REFERENCE / "eval.py")
    evaluator = util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    return evaluator


def config(part: str):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(version_base=None, config_dir=str(REFERENCE / "config/eval")):
        cfg = compose(config_name="pusht", overrides=[f"cache_dir={HOME}",
                      f"policy={released.WEIGHTS/'weights.pt'}", f"seed={SEEDS[part]}",
                      f"eval.num_eval={COUNT[part]}"])
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    check((cfg.plan_config.horizon, cfg.plan_config.receding_horizon, cfg.plan_config.action_block,
           cfg.eval.goal_offset_steps, cfg.eval.eval_budget, cfg.eval.img_size, cfg.world.env_name,
           cfg.solver.batch_size, cfg.solver.num_samples, cfg.solver.n_steps, cfg.solver.topk,
           cfg.solver.var_scale, cfg.solver.seed) ==
          (5, 5, 5, 25, 50, 224, "swm/PushT-v1", 1, 300, 30, 30, 1., SEEDS[part]),
          "Unexpected release configuration")
    return cfg


def selection(ep: np.ndarray, step: np.ndarray, lengths: np.ndarray, held: np.ndarray) -> dict:
    """Keep the precise exclusive endpoint used by the published eval.py."""
    eligible = np.flatnonzero(step <= lengths[ep] - 26)
    groups = {}
    occupied = held.copy()
    for key in ("public", "pilot", "dev"):
        pool = eligible if key == "public" else eligible[~np.isin(ep[eligible], occupied)]
        select = np.random.default_rng(SEEDS[key]).choice(len(pool)-1, size=COUNT[key], replace=False)
        indices = np.sort(pool[select])
        check(not np.isin(ep[indices], occupied).any(), "Previously reserved source")
        groups[key] = np.stack((indices, ep[indices], step[indices]), 1)
        occupied = np.union1d(ep[indices], occupied)
    return groups


def restrictions() -> tuple:
    """Only use the existing partition IDs, never open a reserved start or image."""
    prior = released.BASE / "e1_development/pusht-predictor/clips.json"
    check(sha(prior) == "38440db43e78968fb061f547f42e153db919cecbf27d2977d2db39539ca9c028",
          "Changed training split")
    training = np.asarray(read(prior)["windows"])[:4096, 0]
    held = np.array([e for i in range(36, 48) for e in read(
        HOME / "cache" / f"local-split-pusht-{56001+101*i}.json")["splits"]["test"]])
    check(len(np.unique(training)) == 4096 and len(np.unique(held)) == 1200
          and not np.intersect1d(training, held).size, "Incorrect historical split")
    return training, held


def inputs(args):
    from sklearn.preprocessing import StandardScaler
    from omegaconf import OmegaConf
    gpu = released.visual.setup()
    torch.cuda.set_per_process_memory_fraction(.35, 0)
    upstream, cfg = source(), config(args.part)
    dataset = upstream.get_dataset(cfg, cfg.eval.dataset_name)
    with h5py.File(DATA, "r", swmr=True) as f:
        ep, step, action = (dataset.get_col_data(k) for k in ("episode_idx", "step_idx", "action"))
        lengths, offsets = f["ep_len"][:].astype(np.int64), f["ep_offset"][:]
        check(len(lengths) == 18685 and len(action) == 2336736 and np.isfinite(action).all()
              and np.array_equal(offsets[ep]+step, np.arange(len(ep)))
              and np.array_equal(action, f["action"][:]) and "seed" not in f, "Wrong training data")
    training, held = restrictions()
    groups = selection(ep, step, lengths, held)
    reserved = np.unique(np.concatenate([x[:, 1] for x in groups.values()]))
    support = np.setdiff1d(training, reserved)
    ids = motor.temporal_rows(ep, offsets, lengths, np.setdiff1d(np.arange(len(lengths)), support))
    scale = StandardScaler().fit(action)
    x = torch.as_tensor(scale.transform(action), device="cuda:0")
    power = motor.logged_power(x, torch.as_tensor(ids, device=x.device))
    extra = ("stable_worldmodel.world.world", "stable_worldmodel.world.env_pool", "stable_worldmodel.policy",
             "stable_worldmodel.wrapper.default", "stable_worldmodel.envs.pusht.env")
    libraries = {**released.libs(), **{name: sha(Path(import_module(name).__file__)) for name in extra}}
    files = [Path(__file__), Path(motor.__file__), Path(released.__file__),
             ROOT / "analysis/mqr_jepa_lewm_pusht.py", ROOT / "test_mqr_jepa_lewm_pusht.py",
             ROOT / "analysis/mqr_jepa_lewm_pusht_protocol.md",
             REFERENCE / "eval.py", REFERENCE / "config/eval/pusht.yaml", REFERENCE / "config/eval/solver/cem.yaml"]
    common = dict(release=released.release(), gpu=gpu, libs=libraries,
                  packages={k: version(k) for k in ("stable-worldmodel", "torch", "pymunk", "scikit-learn")},
                  code={str(f.relative_to(ROOT)): sha(f) for f in files}, modes=list(motor.BASIS),
                  archive=dict(bytes=DATA.stat().st_size, commands=digest(action), lengths=digest(lengths)),
                  scales=np.stack((scale.mean_, scale.scale_)).tolist(), training=digest(ids), n=len(ids),
                  power=power.cpu().tolist(), groups={k: digest(x) for k, x in groups.items()},
                  omitted=digest(held), fit=digest(support), videos=len(support))
    details = dict(part=args.part, pilot=args.pilot, selection=groups[args.part].tolist(),
                   common=common, config=OmegaConf.to_container(cfg, resolve=True))
    return upstream, cfg, dataset, scale, power, details


def images_only(info: dict) -> dict:
    """Block both current/future demonstration commands and simulator metadata."""
    n = len(info["pixels"])
    observation = {k: info[k] for k in ("pixels", "goal", "terminated", "_needs_flush") if k in info}
    # get_cost removes 'action' from its goal copy. rollout replaces it with sampled commands.
    observation["action"] = np.zeros((n, 1, 2), np.float32)
    return observation


class Recorder(motor.Coordinates):
    """The last 30 elite forecasts are diagnostics, not forecasts at the executed mean."""

    def __init__(self, net, mode, power):
        super().__init__(net, mode, power)
        self.count = 0
        self.records = []

    def get_cost(self, info: dict, candidates: torch.Tensor) -> torch.Tensor:
        check(candidates.shape == (1, 300, 5, 10), "Changed batch or action layout")
        if not self.count % 30:
            check("emb" not in info and "goal_emb" not in info, "Reused an earlier image code")
        costs = super().get_cost(info, candidates)
        self.count += 1
        if not self.count % 30:
            indices = costs.topk(30, dim=1, largest=False).indices[0]
            history = info["predicted_emb"][0, indices]
            check(history.shape == (30, 6, 192), "Unexpected LeWM horizon")
            check(info["goal_emb"].shape == (1, 1, 192), "Expected one shared image goal")
            self.records.append(torch.cat((info["goal_emb"][0], history.mean(0)), 0).cpu().numpy())
        return costs


def make_solver(upstream, cfg, model, stages: list):
    from stable_worldmodel.solver.cem import CEMSolver

    class Solver(CEMSolver):
        def solve(self, info_dict, init_action=None):
            check(init_action is None and not ({"state", "goal_state", "goal_action", "proprio"} &
                                                set(info_dict)), "Unexpected inputs")
            size = len(info_dict["pixels"])
            before = self.torch_gen.get_state().numpy().copy()
            start = len(model.records)
            out = super().solve(info_dict, init_action)
            latent = out["actions"].to("cuda:0")
            result = model.physical(latent).cpu()
            check(len(model.records) == start+size and model.count == 30*(start+size),
                  "Wrong number of planning calls")
            stages.append(dict(innovations=latent.cpu().numpy(), command=result.numpy().copy(),
                               std=out["var"][-1].numpy(), cost=np.asarray(out["costs"]),
                               rng=before, path=np.stack(model.records[start:])))
            out["actions"] = result
            return out

    return Solver(model, batch_size=cfg.solver.batch_size, num_samples=cfg.solver.num_samples,
                  var_scale=cfg.solver.var_scale, n_steps=cfg.solver.n_steps, topk=cfg.solver.topk,
                  device=cfg.solver.device, seed=cfg.solver.seed)


def replay_world(upstream, cfg, dataset, details, actor):
    """Expose actual action vectors and camera frames; results remain on the evaluator side."""
    from omegaconf import OmegaConf

    class World(upstream.swm.World):
        def reset(self, seed=None, options=None):
            check(seed is None, "HDF5 unexpectedly supplied reset seeds")
            return super().reset(seed=cfg.seed, options=options)

    world = World(**cfg.world, image_shape=(224, 224))
    track = []
    selection = np.array(details["selection"])
    frames = []
    original_step = world.envs.step

    def step(action, mask=None):
        enabled = np.ones(len(action), bool) if mask is None else mask.copy()
        record = action.copy()
        record[~enabled] = 0.
        result = original_step(action, mask=mask)
        check(not result[3].any() and np.isfinite(record).all(), "Early timeout or invalid commands")
        track.append((enabled, record, result[2].copy()))
        if len(track) % 5 == 0:
            frames.append(result[4]["pixels"][:, -1].copy())
        return result

    try:
        world.set_policy(actor)
        with patch.object(world.envs, "step", step):
            scores = world.evaluate(dataset=dataset, episodes_idx=selection[:, 1].tolist(),
                      start_steps=selection[:, 2].tolist(), goal_offset=cfg.eval.goal_offset_steps,
                      eval_budget=cfg.eval.eval_budget, callables=OmegaConf.to_container(cfg.eval.callables,
                      resolve=True), video=None)
    finally:
        world.close()
    alive, sent, hit = map(np.stack, zip(*track))
    success = scores["episode_successes"]
    check(np.array_equal(success, hit.any(0)) and len(hit) <= 50 and
          np.isclose(scores["success_rate"], success.mean()*100.), "Different upstream score")
    obs = np.stack(frames) if frames else np.empty((0, len(selection), 224, 224, 3), np.uint8)
    return dict(alive=alive, sent=sent, hit=hit, success=success, cameras=obs)


def policy(upstream, cfg, scale, solver, initial):
    class Images(upstream.swm.policy.WorldModelPolicy):
        def get_action(self, info_dict, **kwargs):
            if not initial:
                initial.update(pixels=info_dict["pixels"][:, -1].copy(), goal=info_dict["goal"][:, -1].copy())
            return super().get_action(images_only(info_dict), **kwargs)

    return Images(solver=solver, config=upstream.swm.PlanConfig(**cfg.plan_config),
                  process={"action": scale}, transform={k: upstream.img_transform(cfg) for k in ("pixels", "goal")})


@torch.inference_mode()
def collect(upstream, cfg, dataset, scaler, details, controller) -> dict:
    trace, initial = [], {}
    solver = make_solver(upstream, cfg, controller, trace)
    actor = policy(upstream, cfg, scaler, solver, initial)
    data = replay_world(upstream, cfg, dataset, details, actor)
    data.update(initial)
    check(len(trace) == 1 + int(len(data["hit"]) > 25), "Wrong number of planning phases")
    for j, entry in enumerate(trace):
        check(len(entry["command"]) == data["alive"][25*j].sum(), "Unexpected solver population")
        for k, value in entry.items():
            data[str(j)+"_"+k] = value
    return data


def validate_parent(args, details) -> None:
    if args.part == "public":
        audit = signed(OUT / "dev/audit.json")
        dev = read(OUT / "dev/design.json")
        check(dev["common"] == details["common"] and audit["submitted"] == sha(OUT / "dev/submitted.json")
              and signed(OUT / "dev/submitted.json")["design"] == sha(OUT / "dev/design.json"),
              "Missing locked development audit")


def main() -> None:
    args = options()
    upstream, cfg, dataset, scale, power, details = inputs(args)
    folder, cache = paths(args)
    validate_parent(args, details)
    seal(folder / "design.json", details, False)
    model = upstream.swm.wm.utils.load_pretrained(cfg.policy).requires_grad_(False).eval().to("cuda:0")
    model.interpolate_pos_encoding = True
    records = {}
    for mode in motor.BASIS:
        controller = Recorder(model, mode, power)
        data = collect(upstream, cfg, dataset, scale, details, controller)
        records[mode] = archive.retain(cache / (mode+".npz"), data, args.verify)
        print("Submitted native LeWM", args.part, mode, flush=True)
    seal(folder / "submitted.json", dict(design=sha(folder / "design.json"), records=records), args.verify)


if __name__ == "__main__":
    main()
