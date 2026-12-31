"""Reuse only the committed first PushT plan, then learn from its real camera response."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_lewm_pusht as base
from mqr.jepa import push_adapt as online

OUT, CACHE = base.OUT / "response", base.CACHE / "response"
seal, archive = base.seal, base.archive


class First(NamedTuple):
    """Only the actions and predicted path available after the first CEM solve."""
    commands: np.ndarray
    paths: np.ndarray


def paths(args) -> tuple[Path, Path]:
    if args.pilot:
        d = CACHE / f"trial{args.pilot}"
        return d, d / "arrays"
    return OUT / args.part, CACHE / args.part


def inputs(args):
    upstream, cfg, dataset, scale, power, details = base.inputs(args)
    trial = type(args)(part="pilot", pilot=3, verify=False) if args.pilot else args
    parent, cache = base.paths(trial)
    audit, original = signed(parent / "audit.json"), signed(parent / "submitted.json")
    expected = {**details, "pilot": trial.pilot}
    check(read(parent / "design.json") == expected and audit["submitted"] == sha(parent / "submitted.json")
          and original["design"] == sha(parent / "design.json"), "Not a verified native first plan")
    if args.pilot:
        selected = ["original", "spectrum"]
    else:
        dev = signed(base.OUT / "dev/audit.json")
        selected = ["original"] + (["spectrum"] if dev["contrasts"]["original"]["delta"] >= 0 else [])
    files = [Path(__file__), Path(online.__file__), ROOT / "mqr/jepa/erasure_memory.py",
             ROOT / "analysis/mqr_jepa_push_adapt.py", ROOT / "test_mqr_jepa_push_adapt.py",
             ROOT / "analysis/mqr_jepa_push_adapt_protocol.md"]
    spec = dict(part=args.part, pilot=args.pilot, first=sha(parent / "audit.json"),
                sources=details["selection"], bases=selected, methods=list(online.METHODS),
                gpu=details["common"]["gpu"], code={str(k.relative_to(ROOT)): sha(k) for k in files})
    if args.part == "public":
        dev = read(OUT / "dev/design.json")
        check(dev["code"] == spec["code"] and dev["bases"] == selected
              and signed(OUT / "dev/audit.json")["submitted"] == sha(OUT / "dev/submitted.json"),
              "Changed public adaptation protocol")
    raw = {k: archive.retrieve(cache / (k+".npz"), original["records"][k]) for k in selected}
    return upstream, cfg, dataset, scale, power, details, spec, raw


def advance(generator: torch.Generator, total: int) -> None:
    """Consume exactly the random variates of a previously verified initial plan."""
    for _ in range(total * 30):
        torch.randn(1, 300, 5, 10, generator=generator, device="cuda:0")


class Objective(base.Recorder):
    """Score each imagined path with a private copy of its true first-segment memory."""

    def __init__(self, net, basis: str, power: torch.Tensor, method: str):
        super().__init__(net, basis, power)
        self.method = method
        self.history = None

    def get_cost(self, info: dict, candidates: torch.Tensor) -> torch.Tensor:
        check(candidates.shape == (1, 300, 5, 10) and self.history is not None,
              "Replanning without feedback")
        if self.count % 30 == 0:
            check("emb" not in info and "goal_emb" not in info, "Stale state")
        cmd = self.physical(candidates)
        uncorrected = self.world.get_cost(info, cmd)
        predicted = info["predicted_emb"][0]
        j = self.count // 30
        memory = self.history.subset(slice(j, j+1))
        terminal = online.endpoint(memory, cmd[0], predicted, self.method)
        cost = (terminal - info["goal_emb"][0]).square().sum(-1)[None]
        if self.method == "unchanged":
            check(torch.equal(cost, uncorrected), "Cost comparison against release failed")
        self.count += 1
        if self.count % 30 == 0:
            ids = torch.topk(cost, 30, largest=False, dim=1).indices[0]
            self.records.append(torch.cat((info["goal_emb"][0], predicted[ids].mean(0),
                                terminal[ids].mean(0, keepdim=True)), 0).cpu().numpy())
        return cost


def create_actor(upstream, cfg, scale, solver, controller, first: First, events: dict):
    class Adaptive(upstream.swm.policy.WorldModelPolicy):
        at = 0

        def get_action(self, info_dict, **kwargs):
            i = self.at
            self.at += 1
            if i and i <= 25 and i % 5 == 0:
                frames.append(info_dict["pixels"][:, -1].copy())
            if i < 25:
                return first.commands[i].copy()
            if i == 25:
                active = np.flatnonzero(~np.asarray(info_dict["terminated"], dtype=bool).ravel())
                check(len(active) > 0 and len(frames) == 5, "Invalid replanning population")
                observed = np.stack(frames, 1)[active].reshape(-1, 224, 224, 3)
                live = np.concatenate([base.released.visual.encode(controller.world, observed[j:j+128])
                                       for j in range(0, len(observed), 128)]).reshape(len(active), 5, 192)
                commands = scale.transform(first.commands[:, active].reshape(-1, 2))
                u = commands.reshape(25, len(active), 2).transpose(1, 0, 2).reshape(len(active), 5, 10)
                x = first.paths[active]
                controller.history = online.calibrate(*(torch.as_tensor(v, device="cuda:0")
                    for v in (u, x, live)), controller.method)
                events.update(visible=live, commands=u, slots=active,
                              **{k: v.cpu().numpy() for k, v in controller.history._asdict().items()})
            return super().get_action(base.images_only(info_dict), **kwargs)

    frames = []
    return Adaptive(solver=solver, config=upstream.swm.PlanConfig(**cfg.plan_config),
                    process={"action": scale}, transform={k: upstream.img_transform(cfg)
                                                         for k in ("pixels", "goal")})


@torch.inference_mode()
def collect(upstream, cfg, dataset, scale, details, controller, first: First) -> tuple:
    stages, events = [], {}
    solver = base.make_solver(upstream, cfg, controller, stages)
    advance(solver.torch_gen, len(first.paths))
    actor = create_actor(upstream, cfg, scale, solver, controller, first, events)
    data = base.replay_world(upstream, cfg, dataset, details, actor)
    check(len(stages) == int(len(data["sent"]) > 25), "Wrong second solve count")
    if stages:
        data.update(events)
        data.update({"1_"+k: v for k, v in stages[0].items()})
    return data


def verify_prefix(x: dict, raw: dict, method: str) -> None:
    for key in ("sent", "alive", "hit"):
        check(np.array_equal(x[key][:25], raw[key][:25]), "Different first motion")
    check(np.array_equal(x["cameras"][:5], raw["cameras"][:5]), "Different replan pictures")
    if len(x["sent"]) > 25:
        check(np.array_equal(x["slots"], np.flatnonzero(raw["alive"][25])) and
              np.array_equal(x["1_rng"], raw["1_rng"]), "Replan RNG or active slot changed")
    if method == "unchanged":
        for k in ("sent", "alive", "hit", "success", "cameras", "1_innovations", "1_command", "1_cost", "1_std"):
            if k in raw:
                check(np.array_equal(x[k], raw[k]), "Disabled update changed baseline "+k)


def main() -> None:
    args = base.options()
    upstream, cfg, dataset, scale, power, details, spec, raw = inputs(args)
    folder, cache = paths(args)
    seal(folder / "design.json", spec, False)
    net = base.released.model()
    methods = {}
    for basis in spec["bases"]:
        first = First(raw[basis]["sent"][:25].copy(), raw[basis]["0_path"][:, 1:].copy())
        check(first.paths.shape == (len(details["selection"]), 6, 192), "Wrong elite history")
        methods[basis] = {}
        for method in online.METHODS:
            controller = Objective(net, basis, power, method)
            data = collect(upstream, cfg, dataset, scale, details, controller, first)
            verify_prefix(data, raw[basis], method)
            methods[basis][method] = archive.retain(cache / basis / (method+".npz"), data, args.verify)
            print("Submitted online control", basis, method, flush=True)
    seal(folder / "submitted.json", dict(design=sha(folder / "design.json"), methods=methods), args.verify)


if __name__ == "__main__":
    main()
