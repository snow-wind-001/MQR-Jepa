"""Fit causal PushT history calibrators on the six original development batches.

Commit predictions before revealing any image measured in that batch. Validation
and replication use the same frozen states. All GPU work uses physical GPU 0.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_arrival_memory as prior
from mqr.jepa import learned_history as lh

e1, enc, frames = prior.e1, prior.enc, prior.frames
DEVICE = "cuda:0"
SEED = 61483
UPDATES = 12
PROTOCOL = ROOT/"analysis/mqr_jepa_learned_history_protocol.md"
CACHE = enc.HOME/"cache/pusht-learned-history"
OUTPUT = frames.OUT/"learned_history.json"
INTERVENTIONS = ("frozen_swap", "swap_first", "swap_current", "erase_memory", "erase_error",
                 "erase_both", "unprotected", "first_only")
COMMON = ("frozen", *lh.TRAINED, *(m for m in INTERVENTIONS if m != "first_only"), "shrink")
ARMS = (*COMMON, "one_batch", "offline")


def versions() -> dict:
    paths = (Path(__file__), Path(lh.__file__), PROTOCOL, ROOT/"mqr/jepa/trajectory_guard.py",
             ROOT/"mqr/jepa/zero_fusion.py", ROOT/"test_mqr_jepa_learned_history.py", enc.OUTPUT)
    return {str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}


def bind() -> str:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    gpu = e1.bind_gpu()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return gpu


def create(method: str, weight: int) -> lh.HistoryNetwork:
    torch.manual_seed(SEED+weight)
    return lh.HistoryNetwork(method).to(DEVICE)


def optimizer(module: lh.HistoryNetwork) -> torch.optim.Optimizer:
    return torch.optim.AdamW(module.parameters(), lr=.003, weight_decay=.001, foreach=False)


def store(name: str, arrays: dict, verify: bool) -> dict:
    hashes = {k: digest(v) for k, v in arrays.items()}
    path = CACHE/(name+".npz")
    if verify or path.exists():
        load(name, hashes)
    else:
        with path.open("xb") as handle:
            np.savez(handle, **arrays)
    return hashes


def load(name: str, hashes: dict) -> dict:
    with np.load(CACHE/(name+".npz"), allow_pickle=False) as handle:
        arrays = {k: handle[k] for k in handle.files}
    check({k: digest(v) for k, v in arrays.items()} == hashes, "Mismatched learned-history data "+name)
    return arrays


def visible(key: str, meta: dict) -> dict:
    """Do not even deserialize the measured image and contact rows before commitment."""
    with np.load(enc.CACHE/(key+".npz"), allow_pickle=False) as files:
        data = {k: files[k] for k in ("start", "goal", "path", "commands", "slots")}
    check(all(digest(v) == meta["sha256"][k] for k, v in data.items()), "Modified solver input")
    return data


def state(net: lh.HistoryNetwork) -> dict:
    return {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}


def snapshot(nets: dict) -> dict:
    return {k: {key: digest(arr) for key, arr in state(net).items()} for k, net in nets.items()}


def restore(weight: int, record: dict) -> dict:
    nets = {}
    for name, hashes in record["weights"].items():
        net = create(name if name in lh.TRAINED else "ring", weight)
        arrays = load(f"model-{weight}-{name}", hashes)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()})
        nets[name] = net.requires_grad_(False).eval()
    check(snapshot(nets) == record["weights"], "Checkpoint changed")
    return nets


def branch(name: str) -> tuple[str, bool, bool]:
    model = "ring" if name in INTERVENTIONS else name
    return model, name in ("frozen_swap", "swap_current"), name != "unprotected" and name not in lh.ACTION_HEADS


def retained(name: str, module: lh.HistoryNetwork | None, first: lh.Plan,
             slots: torch.Tensor, current: torch.Tensor) -> lh.Prior | None:
    """Keep weights fixed for individual first-plan interventions."""
    if module is None or name == "erase_both":
        return None
    history = module.retain(first, name in ("frozen_swap", "swap_first"))
    if history is None:
        return None
    previous = history.select(slots)
    if name == "erase_memory":
        return lh.Prior(torch.zeros_like(previous.state), previous.endpoint)
    if name == "erase_error":
        return lh.Prior(previous.state, current)
    return previous


def predict(plan: lh.Plan, name: str, net: lh.HistoryNetwork | None, previous: lh.Prior | None,
            training: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    if name == "frozen":
        return plan.path, torch.zeros_like(plan.commands)
    if name == "shrink":
        z = plan.start[:, None]
        return z+.95*(plan.path-z), torch.zeros_like(plan.commands)
    _, swap, guard = branch(name)
    output = net(plan, previous, swap=swap, guard=guard and not training)
    return output.forecast, output.action_delta


def subset(plan: lh.Plan, rows: slice) -> lh.Plan:
    return lh.Plan(*(x[rows] for x in (plan.start, plan.goal, plan.path, plan.commands)))


@dataclass
class Inputs:
    """The learner sees no physical outcomes, source identities or termination mask."""

    plan: lh.Plan
    replan: torch.Tensor

    @classmethod
    def collect(cls, data: dict) -> Inputs:
        arrays = [torch.as_tensor(data[x], device=DEVICE) for x in ("start", "goal", "path", "commands")]
        plan = lh.Plan(*arrays)
        slots = torch.as_tensor(data["slots"][100:], device=DEVICE)
        check(len(plan.start) == 100+len(slots) and 0 < len(slots) <= 100
              and slots.tolist() == sorted(set(slots.tolist())) and int(slots.min()) >= 0 and int(slots.max()) < 100,
              "Invalid replan cohort")
        return cls(plan, slots)

    def proposal(self, name: str, nets: dict, training: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        key, _, _ = branch(name)
        module = nets.get(key)
        p1 = subset(self.plan, slice(100))
        p2 = subset(self.plan, slice(100, None))
        first_name = {"swap_current": "ring", "swap_first": "frozen_swap"}.get(name, name)
        first = predict(p1, first_name, module, None, training)
        previous = retained(name, module, p1, self.replan, p2.start)
        second = predict(p2, name, module, previous, training)
        return tuple(torch.cat(pair) for pair in zip(first, second, strict=True))


@dataclass
class Actor:
    model: torch.nn.Module
    goal: torch.Tensor
    previous: torch.Tensor

    @classmethod
    @torch.no_grad()
    def build(cls, model, plan: lh.Plan) -> Actor:
        check(model.intent_mode == "goal_displacement" and not model.training
              and not any(p.requires_grad for p in model.parameters()), "Unexpected actor")
        prev = model.action_encoder(plan.commands[:, :4].reshape(-1, 1, 10))[:, -1]
        return cls(model, plan.goal[:, None].expand(-1, 4, -1).reshape(len(prev), -1), prev)

    def __call__(self, forecast: torch.Tensor) -> torch.Tensor:
        x = forecast[:, :4].reshape(len(self.goal), -1)
        y = self.model.intent_actor.action_mean(x, self.goal-x, self.previous)
        return y.reshape(len(forecast), 4, 10)


@dataclass
class Completed:
    inputs: Inputs
    actor: Actor
    observed: torch.Tensor
    target: torch.Tensor
    reached: torch.Tensor
    live: torch.Tensor

    @classmethod
    @torch.no_grad()
    def reveal(cls, query: Inputs, actor: Actor, data: dict, key: str, meta: dict) -> Completed:
        row = read(frames.DEV/frames.PANELS[meta["panel"]][0]/(key+"-identity.json"))
        reached, live = prior.masks(np.asarray(row["trace"]["live_steps"]), data["plan"], data["slots"])
        check(np.array_equal(reached, data["valid"]), "Unobserved measurement")
        obs = torch.as_tensor(data["observed"], device=DEVICE)
        valid = torch.as_tensor(reached, device=DEVICE)
        active = torch.as_tensor(live[:, :4], device=DEVICE)
        labels = torch.where(active[:, :, None], actor(obs), 0.)
        return cls(query, actor, obs, labels, valid, active)

    def update(self, key: str, net: lh.HistoryNetwork, opt: torch.optim.Optimizer) -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        p, d = self.inputs.proposal(key, {key: net}, training=True)
        a = self.actor(p) + d[:, :4]
        terms = lh.loss_terms(self.inputs.plan, p, a, self.observed, self.target, self.reached, self.live, 100)
        loss = lh.objective(key, terms)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True, foreach=False)
        opt.step()
        return torch.stack((loss.detach(), norm.detach(), *(v.detach() for v in terms.values())))


@torch.no_grad()
def commit(query: Inputs, actor: Actor, nets: dict, arms: tuple[str, ...]) -> dict:
    forecasts, actions = [], []
    for name in arms:
        p, d = query.proposal(name, nets)
        a = actor(p) + d[:, :4]
        forecasts.append(p)
        actions.append(a)
    check(torch.equal(forecasts[0], query.plan.path)
          and (actions[0]-query.plan.commands[:, 1:]).abs().max() < 1.e-4, "Invalid nominal teacher")
    return dict(forecast=torch.stack(forecasts, 2).cpu().numpy(), action=torch.stack(actions, 2).cpu().numpy())


def support_batches(weight: int, table: dict, model, verify: bool) -> tuple[dict, dict]:
    nets = {m: create(m, weight) for m in lh.TRAINED}
    opts = {k: optimizer(v) for k, v in nets.items()}
    history, support = {}, []
    sizes = {k: sum(p.numel() for p in v.parameters()) for k, v in nets.items()}
    initial = snapshot(nets)
    one = None
    for key, meta in sorted(table.items(), key=lambda r: r[1]["draw"]):
        if meta["panel"] != "source" or meta["weight"] != weight:
            continue
        before = snapshot(nets)
        query = Inputs.collect(visible(key, meta))
        actor = Actor.build(model, query.plan)
        arrays = commit(query, actor, nets, COMMON)
        pending = store(key, arrays, verify)
        check(snapshot(nets) == before, "Weights changed before the complete batch")
        batch = Completed.reveal(query, actor, enc.load(key, meta), key, meta)
        support.append(batch)
        objectives = {}
        for m, net in nets.items():
            updates = torch.stack([batch.update(m, net, opts[m]) for _ in range(UPDATES)])
            objectives[m] = digest(updates.cpu().numpy())
        after = snapshot(nets)
        check(all(before[m] != after[m] for m in nets), "Inactive learner")
        history[key] = dict(before=before, after=after, losses=objectives, predictions=pending)
        if one is None:
            one = copy.deepcopy(nets["ring"])
        print("Submitted then learned", key, flush=True)
    check(len(support) == 6, "Only six support batches may be used")
    shuffled = create("ring", weight)
    opt = optimizer(shuffled)
    rng = np.random.default_rng(SEED)
    order = np.concatenate([rng.permutation(6) for _ in range(UPDATES)])
    other = torch.stack([support[i].update("ring", shuffled, opt) for i in order])
    nets.update(one_batch=one, offline=shuffled)
    weights = {}
    for m, net in nets.items():
        net.requires_grad_(False).eval()
        weights[m] = store(f"model-{weight}-{m}", state(net), verify)
    result = dict(weights=weights, initial=initial, parameters=sizes, history=history, order=order.tolist(),
                  shuffled_loss=digest(other.cpu().numpy()))
    return nets, result


def run(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = bind()
    panels, parent = prior.inputs()
    check(read(prior.OUTPUT)["inputs"] == parent, "Different arrival evidence")
    CACHE.mkdir(parents=True, exist_ok=True)
    summary = dict(code=versions(), parent=parent, gpu=gpu, weights={}, evaluation={},
                   arms=list(ARMS), support=list(COMMON), seed=SEED, steps=UPDATES)
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", weight)
            sha = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            table = {k: v for k, v in panels.items() if v["weight"] == weight}
            check(len(table) == 18 and all(v["checkpoint"] == sha for v in table.values()), "Changed model")
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(DEVICE)
            trained, progress = support_batches(weight, table, model, verify)
            nets = restore(weight, progress)
            check(snapshot(trained) == snapshot(nets), "Wrong saved models")
            summary["weights"][str(weight)] = progress
            for key, meta in sorted(table.items(), key=lambda r: r[1]["draw"]):
                if meta["panel"] == "source":
                    continue
                query = Inputs.collect(visible(key, meta))
                actor = Actor.build(model, query.plan)
                arrays = commit(query, actor, nets, ARMS)
                submitted = store(key, arrays, verify)
                check(snapshot(nets) == progress["weights"], "Test-time parameter change")
                summary["evaluation"][key] = dict(panel=meta["panel"], weight=weight, arrays=submitted)
                print("Submitted frozen test", key, flush=True)
            del model, nets, actor, trained
            gc.collect()
            torch.cuda.empty_cache()
    check(len(summary["evaluation"]) == 36 and summary["code"] == versions(), "Incomplete training")
    frames.save(OUTPUT, summary, verify)
    print("Verified learned histories", len(summary["evaluation"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
