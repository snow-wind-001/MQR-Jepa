"""Use released PushT planning with extra predictions fitted on separate initial scenes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_bridge as bridge
from experiments import mqr_jepa_scene_motion as training
from mqr.jepa import scene_control as sc

base = training.data.base
archive, seal = training.archive, training.seal
TRIAL = ("ring", "gru", "pusher", "offline")


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", required=True, choices=("pilot", "dev", "public"))
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--foreground", action="store_true", help="Use the separately qualified patch reader")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    check(a.pilot >= 0 and (a.part == "pilot") == bool(a.pilot), "Isolated pilot required")
    return a


def paths(args) -> tuple[Path, Path]:
    family = "scene_foreground" if args.foreground else "scene_control"
    if args.pilot:
        folder = base.CACHE/family/f"trial{args.pilot}"
        return folder, folder/"arrays"
    return base.OUT/family/args.part, base.CACHE/family/args.part


def reference(part: str) -> tuple[Path, Path]:
    if part == "pilot":
        p = base.CACHE/"trial3"
        return p, p/"arrays"
    return base.OUT/part, base.CACHE/part


def load_weights(trial: int, *, foreground: bool = False, gpu: str = "") -> tuple:
    model_root, cache = training.paths(trial)
    receipt, audit = (signed(model_root/(k+".json")) for k in ("submitted", "audit"))
    spec = read(model_root/"design.json")
    check(audit["submitted"] == sha(model_root/"submitted.json")
          and receipt["design"] == sha(model_root/"design.json")
          and all(sha(ROOT/k) == v for k, v in spec["files"].items()), "Model changed")
    heads, probes = training.sensor.paths(trial)
    check(sha(heads/"audit.json") == spec["reader"] and
          signed(heads/"audit.json")["submitted"] == sha(heads/"submitted.json"), "Reader changed")
    if foreground:
        root, _ = bridge.paths(trial)
        cfg, _, params, source = bridge.sources(trial, gpu)
        evidence = signed(root/"audit.json")
        check(cfg == read(root/"design.json") and source == receipt and
              evidence["submitted"] == sha(root/"submitted.json") and
              signed(root/"submitted.json")["design"] == sha(root/"design.json"),
              "Changed forecast or foreground readout")
        readout = sc.VisibleHead.load(params)
        gates = evidence["eligible"]
        identity = sha(root/"audit.json")
    else:
        image_file = signed(heads/"submitted.json")["arrays"]["heads"]
        readout = training.sensor.head(archive.retrieve(probes/"heads.npz", image_file), "late")
        gates = audit["eligible"]
        identity = sha(model_root/"audit.json")
    if trial:
        gates = {k: True for k in gates}
    rules = sc.recipes(gates)
    if trial:
        rules = {k: rules[k] for k in TRIAL}
    weights = {}
    for kind in sorted({r.variant for r in rules.values()}):
        key = "0-"+kind
        file = model_root/"models"/(key+".json")
        item = signed(file)
        check(item["design"] == receipt["design"] and item["arm"] == kind and item["seed"] == 0
              and sha(file) == receipt["models"][key], "Incorrect initialization")
        weights[kind] = archive.retrieve(cache/key/"weights.npz", item["weights"])
    return rules, weights, readout, receipt, identity


def setup(args) -> tuple:
    from omegaconf import OmegaConf
    from sklearn.preprocessing import StandardScaler
    gpu = training.data.lewm.visual.setup()
    upstream, cfg = base.source(), base.config(args.part)
    parent, _ = reference(args.part)
    old, baseline = read(parent/"design.json"), signed(parent/"submitted.json")
    common = old["common"]
    check(signed(parent/"audit.json")["submitted"] == sha(parent/"submitted.json") and
          baseline["design"] == sha(parent/"design.json") and old["part"] == args.part and
          old["config"] == OmegaConf.to_container(cfg, resolve=True) and common["gpu"] == gpu
          and all(sha(Path(import_module(k).__file__)) == v for k, v in common["libs"].items())
          and common["release"] == training.data.lewm.release(), "Changed official configuration")
    scale = StandardScaler()
    scale.mean_, scale.scale_ = np.asarray(common["scales"])
    scale.n_features_in_ = 2
    dataset = upstream.get_dataset(cfg, cfg.eval.dataset_name)
    layout = signed(training.data.manifest.OUT/"submitted.json")
    episodes = np.array(old["selection"])[:, 1]
    check(not set(episodes).intersection(base.restrictions()[1]), "Reserved clip")
    group = {e: j for e, j, n in layout["inventory"]}
    families = np.array([group[i] for i in episodes])
    check(set(families).issubset(layout["roles"]["excluded"])
          and not set(families).intersection(layout["roles"]["fit"]), "Shared fitted family")
    with h5py.File(base.DATA, "r", swmr=True) as f:
        for j, e, t in old["selection"]:
            check(f["ep_offset"][e]+t == j and f["ep_len"][e] > t+25, "No legal target")
    rules, weights, reader, fit, identity = load_weights(int(bool(args.pilot)),
                                                        foreground=args.foreground, gpu=gpu)
    files = [Path(__file__), Path(sc.__file__), Path(sc.sm.__file__), Path(base.__file__),
             Path(sc.reader.__file__), Path(training.__file__), ROOT/"analysis/mqr_jepa_scene_control.py",
             ROOT/"analysis/mqr_jepa_scene_control_protocol.md", ROOT/"test_mqr_jepa_scene_control.py",
             ROOT/"analysis/mqr_jepa_scene_motion.py", ROOT/"analysis/mqr_jepa_lewm_pusht.py"]
    if args.foreground:
        files.extend([Path(bridge.__file__), Path(bridge.vision.sr.__file__),
                      ROOT/"analysis/mqr_jepa_scene_bridge_protocol.md", ROOT/"analysis/mqr_jepa_scene_reader.py"])
    details = dict(pilot=args.pilot, foreground=args.foreground, part=args.part,
                   selection=old["selection"], groups=families.tolist(),
                   parent=sha(parent/"audit.json"), fit=identity, config=old["config"],
                   rules={k: asdict(v) for k, v in rules.items()}, gpu=gpu,
                   source={str(k.relative_to(ROOT)): sha(k) for k in files})
    return upstream, cfg, dataset, scale, details, weights, reader, fit


def predictor(rule: sc.Rule, params: dict, fit: dict):
    if rule.name == "pusher":
        return None
    net = sc.sm.ScenePredictor(rule.variant, fit["rms"], torch.tensor(fit["scale"]))
    net.load_state_dict({k: torch.tensor(v) for k, v in params.items()})
    return net.eval().requires_grad_(False).cuda()


class Synchronous:
    """Only relay images at t=0,25 and the last executed command to each active slot."""

    def __init__(self, policy, score: sc.SceneCost):
        self.policy, self.score = policy, score
        self.type = "world_model"

    def set_env(self, env):
        self.env = env
        self.policy.set_env(env)
        self.score.reset()
        self.t = 0
        self.previous = np.zeros((env.num_envs, 2), np.float32)
        self.active = np.ones(env.num_envs, bool)
        self.initial = {}

    def get_action(self, info, **kwargs):
        n = len(self.active)
        obs = {k: info[k] for k in ("terminated", "_needs_flush") if k in info}
        active = ~np.asarray(obs.get("terminated", np.zeros(n, bool)), bool).reshape(n)
        if (np.any(active & ~self.active) or (self.t and np.any(obs.get("_needs_flush", False)))
                or self.t >= 50 or not active.any()):
            raise RuntimeError("Episode restarted or dispatch outside native budget")
        self.active = active
        before = self.score.count
        if self.t in (0, 25):
            self.score.begin(np.flatnonzero(active), self.previous[active])
            obs = base.images_only(info)
            if not self.t:
                self.initial = {k: obs[k][:, -1].copy() for k in ("pixels", "goal")}
        actual = self.policy.get_action(obs, **kwargs)
        expected = 30*int(active.sum()) if self.t in (0, 25) else 0
        check(self.score.count == before+expected and np.isfinite(actual[active]).all(),
              "Unexpected solving or active rows")
        self.previous[active] = actual[active]
        self.t += 1
        return actual


def collect(upstream, cfg, dataset, scale, details, cost: sc.SceneCost) -> tuple[dict, dict]:
    stages = []
    solver = base.make_solver(upstream, cfg, cost, stages)
    policy = upstream.swm.policy.WorldModelPolicy(solver=solver, config=upstream.swm.PlanConfig(**cfg.plan_config),
               process={"action": scale}, transform={k: upstream.img_transform(cfg) for k in ("pixels", "goal")})
    actor = Synchronous(policy, cost)
    raw = base.replay_world(upstream, cfg, dataset, details, actor)
    raw.update(actor.initial)
    check(len(stages) == 1+int(len(raw["alive"]) > 25)
          and len(cost.traces) == sum(int(x.sum()) for x in raw["alive"][::25]), "Wrong number of solves")
    for i, stage in enumerate(stages):
        raw.update({f"{i}_{k}": v for k, v in stage.items()})
    final = {k: np.stack([row[k] for row in cost.traces]) for k in cost.traces[0]}
    return raw, final


@torch.inference_mode()
def main() -> None:
    import cv2
    cv2.setNumThreads(1)
    args = options()
    upstream, cfg, dataset, scale, details, weights, head, fit = setup(args)
    root, cache = paths(args)
    seal(root/"design.json", details, False)
    source = sha(root/"design.json")
    release = training.data.lewm.model()
    motion = sc.sm.Motion(*fit["response"])
    records = {}
    for name, recipe in details["rules"].items():
        path = root/"runs"/(name+".json")
        ready = path.with_suffix(".verified.json") if args.verify else path
        if not (args.resume and ready.exists()):
            rule = sc.Rule(**recipe)
            net = predictor(rule, weights[rule.variant], fit)
            ctl = sc.SceneCost(release, net, rule, head, motion, np.array([scale.mean_, scale.scale_]),
                               diagnostics=True)
            raw, traces = collect(upstream, cfg, dataset, scale, details, ctl)
            records_world = archive.retain(cache/(name+".npz"), raw, args.verify)
            records_inference = archive.retain(cache/(name+"-candidates.npz"), traces, args.verify)
            seal(path, dict(design=source, name=name, runs=records_world, extra=records_inference,
                            calls=ctl.count), args.verify)
            del raw, traces, ctl, net
            print("Submitted scene controller", name, flush=True)
        record = signed(path) if args.verify else read(path)
        check(record["design"] == source and record["name"] == name, "Changed model or panel")
        records[name] = sha(path)
    seal(root/"submitted.json", dict(design=source, items=records), args.verify)


if __name__ == "__main__":
    main()
