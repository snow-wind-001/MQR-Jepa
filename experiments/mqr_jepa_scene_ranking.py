"""Commit scores on a common, unmodified final CEM population before any physical branches."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_control as control

sc, base, archive, seal = control.sc, control.base, control.archive, control.seal


def paths(args) -> tuple[Path, Path]:
    if args.pilot:
        trial = base.CACHE/"scene_ranking"/f"trial{args.pilot}"
        return trial, trial/"arrays"
    return base.OUT/"scene_ranking"/args.part, base.CACHE/"scene_ranking"/args.part


def inputs(args) -> tuple:
    check(args.foreground, "The failed linear probe is excluded")
    upstream, cfg, dataset, scale, spec, weights, head, fit = control.setup(args)
    parent, folder = control.reference(args.part)
    meta = signed(parent/"submitted.json")["records"]["original"]
    original = archive.retrieve(folder/"original.npz", meta)
    # Only the first observation pair and the original search certificate are required here.
    baseline = {k: original[k] for k in ("pixels", "goal", "0_command", "0_std", "0_cost", "0_path")}
    files = (Path(__file__), ROOT/"analysis/mqr_jepa_scene_ranking_protocol.md",
             ROOT/"analysis/mqr_jepa_scene_ranking.py", ROOT/"test_mqr_jepa_scene_ranking.py")
    extra = {str(p.relative_to(ROOT)): sha(p) for p in files}
    arms = ["original", *spec["rules"], "smooth", "wrong_goal"]
    return (dict(**spec, extra=extra, methods=arms, stage=0), baseline, weights, head,
            fit, scale, cfg, upstream)


class Population(torch.nn.Module):
    """Observe one native solve without altering any scores, images or commands."""
    def __init__(self, world: torch.nn.Module) -> None:
        super().__init__()
        self.world = world
        self.calls = 0
        self.tokens = []
        self.last = {}

    def get_cost(self, info: dict, u: torch.Tensor) -> torch.Tensor:
        check(u.shape == (1, 300, 5, 10) and self.calls < 30, "Wrong population or extra calls")
        if not self.calls:
            def hook(_, args, result):
                self.tokens.append(result.last_hidden_state[0, 1:].half().detach().clone())
            h = self.world.encoder.register_forward_hook(hook)
            try:
                score = self.world.get_cost(info, u)
            finally:
                h.remove()
        else:
            score = self.world.get_cost(info, u)
        self.calls += 1
        if self.calls == 30:
            check(len(self.tokens) == 2, "Expected goal and start at the initial evaluation only")
            self.last = dict(features=torch.stack(self.tokens), goal=info["goal_emb"][0],
                             path=info["predicted_emb"][0], commands=u[0], raw=score[0])
        return score


def proposal(learner, cfg, upstream, original: dict, index: int, state: torch.Tensor) -> dict:
    from gymnasium.spaces import Box
    from stable_worldmodel.solver.cem import CEMSolver

    recorder = Population(learner)
    solver = CEMSolver(recorder, batch_size=1, num_samples=300, var_scale=1., n_steps=30,
                       topk=30, device="cuda:0", seed=cfg.seed)
    solver.configure(action_space=Box(-1., 1., (1, 2), dtype=np.float32), n_envs=1,
                     config=upstream.swm.PlanConfig(**cfg.plan_config))
    solver.torch_gen.set_state(state)
    transform = upstream.img_transform(cfg)
    obs = {k: transform(torch.from_numpy(original[k][index]).permute(2, 0, 1))[None, None]
           for k in ("pixels", "goal")}
    obs["action"] = torch.zeros(1, 1, 2)
    result = solver.solve(obs)
    q = recorder.last
    best = q["raw"].topk(30, largest=False).indices
    path = torch.cat((q["goal"], q["path"][best].mean(0)), 0)
    check(recorder.calls == 30 and result["costs"][0] == original["0_cost"][index]
          and np.array_equal(result["actions"][0].numpy(), original["0_command"][index])
          and np.array_equal(result["var"][-1][0].numpy(), original["0_std"][index])
          and np.array_equal(path.cpu().numpy(), original["0_path"][index]), "Changed original CEM")
    return {k: t.detach().cpu().numpy() for k, t in q.items()}


def ranks(scores: torch.Tensor, actions: torch.Tensor, scale: torch.Tensor) -> dict:
    """Re-fit one elite mean independently for each row of [methods,300] costs."""
    if (scores.ndim != 2 or scores.shape[1] != 300 or actions.shape != (300, 5, 10)
            or not torch.isfinite(scores).all() or not torch.isfinite(actions).all()):
        raise ValueError("Invalid fixed population")
    idx = scores.topk(30, largest=False, dim=1).indices
    means = torch.stack([actions[v].mean(0) for v in idx])
    return dict(elite=idx, means=means, queues=sc.requests(means, scale).float())


def evaluate(q: dict, wrong: dict, specs: dict, models: dict, reader, motion, scale: torch.Tensor) -> dict:
    """Scores and predictions are independent of all future outcomes and simulated branches."""
    device = scale.device
    u, raw, path, target = [torch.as_tensor(q[k], device=device)
                            for k in ("commands", "raw", "path", "goal")]
    commands = sc.requests(u, scale)
    scores, forecasts = [raw], [path[:, -1]]

    def calculate(name, goal, other, reference):
        recipe = sc.Rule(**specs[name])
        frame = np.stack((other, q["features"][1]))
        pose = reader.decode(frame)
        if not pose.valid.all():
            return reference, path[:, -1]
        m = sc.sm.as_image(torch.as_tensor(pose.values, device=device), torch.as_tensor(pose.valid, device=device))
        view = sc.View(m[1:], m[:1], m.new_zeros(1, 2), None)
        pred = sc.score(models[name], view, recipe, motion, commands, path, goal, reference)
        return pred.scores, pred.output.codes[:, -1] if recipe.code else path[:, -1]

    for name in specs:
        cost, end = calculate(name, target, q["features"][0], raw)
        scores.append(cost)
        forecasts.append(end)
    scores.append(commands.diff(dim=1).square().sum((1, 2)).float())
    forecasts.append(path[:, -1])
    other_goal = torch.as_tensor(wrong["goal"], device=device)
    base_cost = (path[:, -1]-other_goal).square().sum(-1)
    wrong_score, wrong_end = calculate("ring", other_goal, wrong["features"][0], base_cost)
    scores.append(wrong_score)
    forecasts.append(wrong_end)
    costs = torch.stack(scores)
    values = dict(scores=costs, forecasts=torch.stack(forecasts), physical=commands.float(),
                  **ranks(costs, u, scale))
    return {k: a.cpu().numpy() for k, a in values.items()}


@torch.inference_mode()
def main() -> None:
    import cv2
    cv2.setNumThreads(1)
    args = control.options()
    spec, original, weights, head, fit, scale, cfg, upstream = inputs(args)
    root, cache = paths(args)
    seal(root/"design.json", spec, False)
    identity = sha(root/"design.json")
    release = control.training.data.lewm.model()
    motion = sc.sm.Motion(*fit["response"])
    models = {k: control.predictor(sc.Rule(**v), weights[v["variant"]], fit) for k, v in spec["rules"].items()}
    unit = torch.as_tensor(np.stack((scale.mean_, scale.scale_)), dtype=torch.double, device="cuda:0")
    gen = torch.Generator(device="cuda:0").manual_seed(cfg.seed)
    proposals = []
    stamps = {}
    for i in range(len(spec["selection"])):
        label = f"{i:03d}"
        file = root/"pools"/(label+".json")
        ready = file.with_suffix(".verified.json") if args.verify else file
        if not (args.resume and ready.exists()):
            last = proposal(release, cfg, upstream, original, i, gen.get_state())
            arrays = archive.retain(cache/(label+"-last.npz"), last, args.verify)
            seal(file, dict(design=identity, slot=i, arrays=arrays), args.verify)
            print("Recorded unmodified CEM batch", i, flush=True)
        for j in range(30):
            torch.randn(1, 300, 5, 10, device="cuda:0", generator=gen)
        saved = signed(file) if args.verify else read(file)
        check(saved["design"] == identity and saved["slot"] == i, "Wrong batch")
        proposals.append(archive.retrieve(cache/(label+"-last.npz"), saved["arrays"]))
        stamps[label] = sha(file)
    records = {}
    for i, q in enumerate(proposals):
        label = f"{i:03d}"
        output = evaluate(q, proposals[i-1], spec["rules"], models, head, motion, unit)
        check(np.array_equal(output["means"][0], original["0_command"][i]), "Original mean differs")
        records[label] = archive.retain(cache/(label+"-scored.npz"), output, args.verify)
    seal(root/"submitted.json", dict(design=identity, pools=stamps, scores=records), args.verify)
    print("Submitted fixed-population scores", len(proposals), flush=True)


if __name__ == "__main__":
    main()
