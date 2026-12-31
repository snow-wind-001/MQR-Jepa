"""Re-solve every published Reacher decision with a bare, continuous upstream CEM."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_reacher_live as live
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed

run = live.run


@torch.inference_mode()
def replay(raw: dict, cfg, model, upstream, scale) -> dict:
    """No wrapper on the released model or solver, no manual RNG restoration."""
    from gymnasium.spaces import Box
    from stable_worldmodel.solver.cem import CEMSolver

    solver = CEMSolver(model=model, batch_size=1, num_samples=300, var_scale=1., n_steps=30,
                       topk=30, device="cuda:0", seed=cfg.seed)
    solver.configure(action_space=Box(-1., 1., (1, 2), dtype=np.float32), n_envs=1,
                     config=upstream.swm.PlanConfig(**cfg.plan_config))
    preprocess = upstream.img_transform(cfg)
    n, sent, solves = len(raw["pixels"]), np.zeros_like(raw["sent"]), []
    for j, begin in enumerate(range(0, len(sent), 25)):
        ids = np.flatnonzero(raw["alive"][begin])
        check(np.array_equal(solver.torch_gen.get_state().numpy(), raw[f"{j}_rng"]), "CEM stream changed")
        images = raw["pixels"] if j == 0 else raw["cameras"][4]
        answers = []
        for i in ids:
            info = {k: preprocess(torch.from_numpy(v[i]).permute(2, 0, 1))[None, None]
                    for k, v in (("pixels", images), ("goal", raw["goal"]))}
            info["action"] = torch.zeros(1, 1, 2)
            answers.append(solver.solve(info))
        control = np.stack([a["actions"][0].numpy() for a in answers])
        spread = np.stack([a["var"][-1][0].numpy() for a in answers])
        costs = np.array([a["costs"][0] for a in answers])
        check(np.array_equal(control, raw[f"{j}_innovations"])
              and np.array_equal(control, raw[f"{j}_command"])
              and np.array_equal(spread, raw[f"{j}_std"])
              and np.array_equal(costs, raw[f"{j}_cost"]), "Mismatch in raw CEM output")
        u = scale.inverse_transform(control.reshape(-1, 2)).reshape(len(ids), 25, 2)
        end = min(begin+25, len(sent))
        sent[begin:end, ids] = u[:, :end-begin].transpose(1, 0, 2)
        solves.append(dict(n=len(ids), mean=digest(control), std=digest(spread), cost=digest(costs)))
    active = sent[raw["alive"]]
    check(np.array_equal(active, raw["sent"][raw["alive"]]), "Different motor requests")
    return dict(rows=n, solves=solves, requests=len(active), active=digest(active))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("public", "dev", "repeat", "pilot"), default="public")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    pilot = int(args.panel == "pilot")
    upstream, template, dataset, scale, cfg = run.inputs(pilot)
    del dataset
    keys = [str(i) for i in range(10)] if args.panel == "repeat" else [args.panel]
    folder = run.paths(pilot)[0].parent/"bare"/args.panel if not pilot else run.native.CACHE/"bare"/"pilot"
    model = upstream.swm.wm.utils.load_pretrained(template.policy).eval().requires_grad_(False).cuda()
    model.interpolate_pos_encoding = True
    design = dict(keys=keys, source=sha(Path(__file__)), reference=sha(Path(live.__file__)),
                  groups={k: cfg["groups"][k] for k in keys}, common=cfg["common"])
    run.seal(folder/"design.json", design, False)
    parent = sha(folder/"design.json")
    cells = {}
    for k in keys:
        path = folder/(k+".json")
        group = cfg["groups"][k]
        ready = path.with_suffix(".verified.json") if args.verify else path
        if not (args.resume and ready.exists()):
            world = live.previous(k, group, cfg["common"])[0]
            local, _ = run.study.local(template, group)
            result = replay(world, local, model, upstream, scale)
            run.seal(path, dict(parent=parent, group=k, **result), args.verify)
        row = signed(path) if args.verify else read(path)
        check(row["parent"] == parent and row["group"] == k, "Stale panel")
        cells[k] = sha(path)
        print("Replayed upstream CEM", k, sum(r["n"] for r in row["solves"]), flush=True)
    run.seal(folder/"audit.json", dict(design=parent, groups=cells), args.verify)


if __name__ == "__main__":
    main()
