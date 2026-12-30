"""Test one transition of self-supervised calibration on recorded actions.

This is a conditional, fixed-action forecast. It neither queries the actor nor
provides a policy with future actions, rewards or intermediate observations.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, read
from analysis.mqr_jepa_intact_conditioning import replay
from analysis.mqr_jepa_intact_history import BATCH, HORIZONS, IDX, N, TARGETS, inputs, load_checked
from analysis.mqr_jepa_intact_response import retrieval
from experiments import mqr_jepa_intact_eval as e1
from mqr.jepa.intact_secant import SECANTS, BoundedSecant, two_view_update


@torch.inference_mode()
def rollout(model, z: torch.Tensor, actions: torch.Tensor, correction: BoundedSecant | torch.Tensor) -> torch.Tensor:
    """Use the corrected embedding as context for the next original predictor call."""
    obs = z[:, None]
    commands = torch.zeros_like(actions[:, :1])
    for block in actions.unbind(1):
        forecast, commands = model.rollout_one_step(obs, block, commands, 3)
        current = obs[:, -1]
        y = forecast[:, -1]
        if isinstance(correction, BoundedSecant):
            out = current+correction.apply(y-current)
        else:
            out = y+correction
        obs = torch.cat((obs, out[:,None]), 1)
    return obs[:, 1:]


@torch.inference_mode()
def predict(model, z0: torch.Tensor, z25: torch.Tensor, blocks: torch.Tensor,
            statistics: torch.Tensor) -> tuple[dict,dict]:
    """Only two encoded views and the recorded commands are accepted."""
    first = replay(model, z0, blocks[:, :5])
    second = replay(model, z25, blocks[:, 5:])
    axes = 2 if statistics.size(1) == 2 else 3
    prim = blocks[:, :5].reshape(len(z0),5,5,-1)*statistics[1]+statistics[0]
    means = prim[:, :, :, :axes].mean(2)
    update = {k:two_view_update(z0,first,means,z25,k) for k in SECANTS}
    results = {"frozen":second}
    diagnostics = {}
    for name,response in update.items():
        magnitude = response.magnitude()
        dx = first[:, -1]-z0
        err = z25-first[:, -1]
        check(magnitude.max() < .350001 and torch.allclose(response.apply(response.apply(dx), True),
              dx, rtol=2e-5, atol=2e-6), "Unbounded or singular correction")
        diagnostics[name] = {"magnitude":magnitude.tolist(),
                             "innovation_mse":err.square().mean(1).tolist()}
        results[name] = rollout(model,z25,blocks[:,5:],response)
    key = update["ring"]
    results["endpoints_only"] = torch.stack([z25 + key.apply(p-z25) for p in second.unbind(1)],1)
    results["additive"] = rollout(model,z25,blocks[:,5:],.1*(z25-first[:, -1]))
    results["persistence"] = z25[:,None].expand_as(second)
    return results,diagnostics


def analyze(model, data: dict) -> dict:
    stats = torch.as_tensor(data["statistics"], device="cuda", dtype=torch.float32)
    saved, log = {}, []
    for start in range(0,N,BATCH):
        sl = slice(start,start+BATCH)
        initial = torch.as_tensor(data["z"][sl,0],device="cuda")
        actual = torch.as_tensor(data["z"][sl,5],device="cuda")
        commands = torch.as_tensor(data["actions"][sl],device="cuda")
        predictions,diag = predict(model, initial, actual, commands, stats)
        check(np.array_equal(data["cold"][sl],predictions["frozen"].cpu().numpy()),
              "Changed nominal predictions or action alignment")
        log.append(diag)
        for k,v in predictions.items():
            saved.setdefault(k,[]).append(v[:,IDX].cpu().numpy().astype(np.float64))
    y = data["z"][:,TARGETS].astype(np.float64)
    metrics = {}
    for j,h in enumerate(HORIZONS):
        group = {}
        for name,values in saved.items():
            p = np.concatenate(values)[:,j]
            errors = np.square(p-y[:,j]).mean(1)
            group[name] = {"mse":float(errors.mean()), "errors":errors.tolist(), **retrieval(p,y[:,j])}
        metrics[str(h)] = group
    return {"scores":metrics, "batches":log}


def collect(home: Path, cache: Path, task: str) -> dict:
    uuid = e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    with h5py.File(home/"datasets"/(TASKS[task]+".h5"),"r") as f:
        source = inputs(f)
    weights = {}
    with sdpa_kernel_context("math"):
        for s in TRAIN:
            policy = e1.checkpoint(home,task,s)
            model = swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to("cuda")
            data = load_checked(home,cache,task,s,source,uuid)
            weights[str(s)] = analyze(model,data)
            del model
            print(task,s,"complete",flush=True)
    agg = {}
    for h in map(str,HORIZONS):
        groups = [w["scores"][h] for w in weights.values()]
        agg[h] = {k:{"mse":float(np.mean([g[k]["mse"] for g in groups])),
                     "top1":sum(g[k]["top1"] for g in groups),"n":N*len(TRAIN),
                     "rank":float(np.mean([g[k]["spectrum"]["rank"] for g in groups]))}
                  for k in groups[0]}
    deps = [Path(__file__).resolve(), ROOT/"mqr/jepa/intact_secant.py", ROOT/"mqr/jepa/intact_frame.py",
            ROOT/"analysis/mqr_jepa_visual_secant_protocol.md", ROOT/"analysis/mqr_jepa_intact_conditioning.py"]
    return {"task":task,"scope":"development_two_view_recorded_commands", "weights":weights,
            "cache":{str(s):e1.sha256_file(cache/f"{task}-s{s}.json") for s in TRAIN},
            "sources":{str(p.relative_to(ROOT)):e1.sha256_file(p) for p in deps},
            "gpu":uuid,"aggregate":agg}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=TASKS,required=True)
    parser.add_argument("--home",type=Path,default=e1.DEFAULT_HOME)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    result = collect(args.home,args.cache,args.task)
    if args.verify or args.out.exists():
        check(read(args.out)==result,"Recorded-command forecast audit changed")
    else:
        e1.write_json(args.out,result)
    for h, row in result["aggregate"].items():
        print(h, {m:(round(x["mse"],6),x["top1"]) for m,x in row.items()})


if __name__ == "__main__":
    main()
