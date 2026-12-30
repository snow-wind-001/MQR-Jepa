"""Measure second-plan conditional errors using committed development Direct commands.

Only observe the already executed nominal actions, never replan. Even if a
counterfactual predictor changes the estimated trajectory, the predicted
commands stay fixed. Success, termination and late images are audit-only.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, digest, executed, paired, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_secant import HORIZONS, predict
from analysis.mqr_jepa_intact_transport import plan
from experiments import mqr_jepa_intact_eval as e1
from experiments.mqr_jepa_intact_observations import RecordedPolicy, prepare
from experiments.mqr_jepa_intact_world import close_world


def replay(context: tuple, direct: dict) -> dict:
    """Require every live step, command and success time to reproduce exactly."""
    from omegaconf import OmegaConf

    upstream,cfg,data,_,_ = context
    actions = executed(direct)
    steps = np.array(direct["trace"]["live_steps"])
    success = np.array(direct["episode_successes"], dtype=bool)
    policy = RecordedPolicy(actions, steps.tolist())
    targets = {}
    world = upstream.swm.World(**cfg.world, image_shape=(224,224))
    step = world.envs.step
    observed = np.zeros(len(steps), dtype=int)
    def capture(command, mask=None):
        t = policy.step
        live = np.flatnonzero(steps>=t)
        active = np.arange(len(steps)) if mask is None else np.flatnonzero(mask)
        check(np.array_equal(active,live) and np.array_equal(actions[t-1,live],command[live]),
              "Wrong control trajectory")
        output = step(command, mask=mask)
        _,_,term,trunc,info = output
        check(not trunc.any() and np.array_equal(term, success & (steps == t)), "Diverged terminal flag")
        observed[live] += 1
        if t in (25,30,40,50):
            targets[t] = (live, info["pixels"][live,-1].copy())
        return output
    try:
        world.set_policy(policy)
        with patch.object(world.envs, "step", capture):
            scores = world.evaluate(dataset=data, episodes_idx=[s[0] for s in direct["starts"]],
                                    start_steps=[s[1] for s in direct["starts"]], goal_offset=25,
                                    eval_budget=50, video=None,
                                    callables=OmegaConf.to_container(cfg.eval.callables, resolve=True))
        check(np.array_equal(observed, steps) and np.array_equal(scores["episode_successes"],success),
              "Direct outcomes changed")
    finally:
        close_world(world)
    return targets


@torch.inference_mode()
def evaluate(context: tuple, base: dict, identity: dict, anchor: dict) -> dict:
    """Issue every second solve prediction before restoring any future targets."""
    model,proc = context[-2:]
    paired(base,identity)
    paired(base,anchor)
    trace = identity["trace"]
    calls = trace["solver_calls"]
    n = base["n_eval"]
    slots = calls[1]["slots"] if len(calls)>1 else []
    report = {"n_started":n, "replanned":len(slots), "slots":slots, "horizons":{}}
    if not slots:
        return report
    stats = np.array(anchor["trace"]["primitive_mean_scale"])
    check(digest(stats)==trace["action_statistics_sha256"], "Scale mismatch")
    controls = plan(trace["initial_blocks"], calls[0])[slots]
    second = plan(anchor["trace"]["plans"][1]["unmodified_plan"], calls[1])
    issued = np.concatenate((controls,second), 1)
    steps = np.array(trace["live_steps"])
    sent = executed(base)
    for i,j in enumerate(slots):
        check(np.allclose(issued[i,:steps[j]]*stats[1]+stats[0],sent[:steps[j],j],rtol=3e-6,atol=2e-6),
              "Plan differs from an executed command")
    first = unpack(trace["identity_latents"][0], n)[slots]
    follow = unpack(trace["identity_latents"][1], len(slots))
    inp = (first[:,0], follow[:,0], issued.reshape(len(slots),10,-1), stats)
    forecasts, diag = predict(model, *(torch.tensor(v,device="cuda",dtype=torch.float32) for v in inp))
    check(np.allclose(follow[:,2:],forecasts["frozen"].cpu().numpy(),atol=1e-5,rtol=2e-5),
          "Nominal second-plan forecasts changed")
    report["correction"] = diag
    captures = replay(context,base)
    def encode(rgb):
        x = proc._prepare_info({"pixels":rgb[:,None]})["pixels"].to("cuda")
        return model.encode({"pixels":x})["emb"][:,-1].cpu().numpy()
    restored,rgb = captures[25]
    rgb = rgb[steps[restored]>25]
    check(np.array_equal(restored[steps[restored]>25],slots)
          and np.allclose(encode(rgb), follow[:,0],rtol=2e-5,atol=2e-5), "Second input changed")
    for h in HORIZONS:
        t = 25+5*h
        visible = np.flatnonzero(steps>=t)
        if not len(visible):
            check(t not in captures, "Unexpected target after termination")
            report["horizons"][str(h)] = {"slots":[], "mse":{}, "n":0}
            continue
        observed,pixels = captures[t]
        check(np.array_equal(observed,visible), "Mismatched survivors")
        selection = [slots.index(i) for i in visible]
        y = encode(pixels)
        errors = {k:np.square(p[selection,h-1].cpu().numpy().astype(np.float64)-y).mean(1)
                  for k,p in forecasts.items()}
        report["horizons"][str(h)] = {
            "slots":visible.tolist(), "n":len(visible),
            "terminal_at_horizon":int(((steps==t) & np.asarray(base["episode_successes"],dtype=bool)).sum()),
            "actual":e1.packed_array(y), "pixels_sha256":digest(pixels),
            "errors":{k:v.tolist() for k,v in errors.items()},
            "mse":{k:float(v.mean()) for k,v in errors.items()}}
    return report


def collect(folder: Path, home: Path) -> dict:
    spec = read(folder/"summary.json")
    check(spec["split"] == "dev" and spec["actuator"] == "nominal" and len(spec["tasks"]) == 1
          and spec["tasks"][0] in ("tworoom","pusht"), "Use only nominal development")
    check(audit(folder, home) == spec, "Unverified controls")
    gpu = e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context

    task = spec["tasks"][0]
    cells = {}
    for seed in spec["train_seeds"]:
        context = prepare(home,task,seed,spec["n_eval"])
        for draw in spec["eval_seeds"]:
            key = f"dev-{task}-s{seed}-e{draw}"
            data = [read(folder/f"{key}-{m}.json") for m in ("direct","identity","frame_ring")]
            with sdpa_kernel_context("math"):
                cells[key] = evaluate(context,*data)
        del context
    scripts = [Path(__file__), ROOT/"analysis/mqr_jepa_intact_secant.py", ROOT/"mqr/jepa/intact_secant.py",
               ROOT/"experiments/mqr_jepa_intact_observations.py"]
    return {"task":task,"scope":"development_second_plan_fixed_commands","gpu":gpu,"cells":cells,
            "sources":{p.name:e1.sha256_file(p) for p in scripts},
            "summary_sha256":e1.sha256_file(folder/"summary.json")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--home",type=Path,default=e1.DEFAULT_HOME)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    result = collect(args.folder,args.home)
    dest = args.folder/"continuation.json"
    if args.verify or dest.exists():
        check(read(dest) == result,"Changed future replay")
    else:
        e1.write_json(dest,result)
    for k,row in result["cells"].items():
        for h,v in row["horizons"].items():
            print(k,h,v["n"],{n:round(val,6) for n,val in v["mse"].items()})


if __name__ == "__main__":
    main()
