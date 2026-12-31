"""Frozen two-frame JEPA residual observer on the same developmental decisions."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_window_residual as train
from mqr.jepa import erasure_memory as mem

source, wm, archive, seal = train.source, train.wm, train.archive, train.seal
prior, fit = source.prev, source.fit
MARKS = ("ring","gru")
MODES = train.MODES+("mix_ring","mix_gru","frozen_roll","old_ring","old_gru")


def paths(pilot: int) -> tuple[Path, Path]:
    return source.paths(pilot,"dev")


def gate(screen: dict) -> bool:
    main, old = (screen["scores"][k]["10"] for k in ("ring","base"))
    return bool(main["mse"] < old["mse"] and main["retrieval"] > old["retrieval"])


def dependencies(pilot: int, gpu: str) -> tuple:
    trial = int(bool(pilot))
    old, path = prior.folders(trial)
    report = signed(old/"audit.json")
    record = signed(old/"submitted.json")
    check(report["submission"]==sha(old/"submitted.json") and record["design"]==sha(old/"design.json")
          and read(old/"design.json")==prior.manifest(trial,gpu), "Unverified earlier forecasts")
    screen = source.OUT/"residual/screen.json"
    keep = signed(screen)
    check(keep["advance"] and gate(keep)
          and keep["code"]==sha(ROOT/"analysis/mqr_jepa_window_screen.py"), "Screen did not qualify")
    seeds, _, _, split = prior.trials(trial)
    branches = []
    for seed in seeds:
        folder, _ = train.paths(seed, trial)
        review = signed(folder/"audit.json")
        check(review["source"]==sha(folder/"submitted.json") and
              (trial or keep["sources"][seed]==sha(folder/"audit.json")), "Changed residual models")
        branches.append(sha(folder/"audit.json"))
    cache, _ = source.paths(trial)
    check(signed(cache/"audit.json")["source"]==sha(cache/"submitted.json"),"Unchecked support rollouts")
    refs = (Path(__file__), Path(train.__file__), Path(source.__file__),
            ROOT/"analysis/mqr_jepa_window_dev.py", ROOT/"analysis/mqr_jepa_window_dev_protocol.md",
            ROOT/"test_mqr_jepa_window_dev.py", ROOT/"analysis/mqr_jepa_window_cache.py",
            ROOT/"analysis/mqr_jepa_window_residual.py")
    cfg = dict(pilot=pilot, gpu=gpu, residuals=branches, parent=sha(old/"audit.json"),
               screen=sha(screen), training=sha(cache/"audit.json"), split=split, seeds=list(seeds),
               modes=list(MODES), code={str(p.relative_to(ROOT)):sha(p) for p in refs})
    return cfg, path, record


def first_per_video(rows: np.ndarray, cut: int) -> np.ndarray:
    """Use the first sampled training window per video, retaining its original order."""
    if rows.ndim!=2 or rows.shape[1]!=2 or not 0<cut<len(rows):
        raise ValueError("Expected separate support and screen sources")
    if np.intersect1d(rows[:cut,0],rows[cut:,0]).size:
        raise ValueError("Overlapping evidence")
    return np.sort(np.unique(rows[:cut,0],return_index=True)[1])


def coefficient(base: torch.Tensor, old: torch.Tensor, truth: torch.Tensor) -> float:
    if base.shape!=old.shape or base.shape!=truth.shape or not len(base):
        raise ValueError("Unpaired support")
    d = old.double()-base.double()
    cross = (d*(truth.double()-base.double())).sum()
    return float((cross/d.square().sum().clamp_min(1.e-24)).clamp(0.,1.).item())


def support(seed: int, trial: int, gpu: str, models) -> tuple:
    folder,cache = source.paths(trial)
    config, inputs, rows = source.table(trial,gpu)
    verify = signed(folder/"submitted.json")
    check(verify["design"]==sha(folder/"design.json") and read(folder/"design.json")==config
          and verify["items"][str(seed)]==sha(folder/f"{seed}.json"), "Stale inputs")
    idx = first_per_video(rows, config["train"])
    check(len(idx)==(24 if trial else 5454), "Unexpected support video count")
    artifact = signed(folder/f"{seed}.json")
    a = archive.retrieve(cache/f"{seed}.npz", artifact["arrays"])["prior"][idx,1:]
    anchors,cmd = source.context(inputs,rows[idx,1])
    truth = inputs["z"][rows[idx,1,None]+np.arange(10,56,5)]
    u = mem.raw_controls(cmd.cuda().reshape(len(idx),11,5,2)[:,1:],models.stats)
    q = models.chart(anchors[:,1].cuda().contiguous())
    coeff = {}
    for key in MARKS:
        net = models.networks[key]
        h = net.lift(q)
        states = []
        for action in u.unbind(1):
            h = net.advance(h,action)
            states.append(net.decoder(h))
        coeff[key] = coefficient(torch.from_numpy(a).cuda(),torch.stack(states,1),torch.from_numpy(truth).cuda())
    return coeff, digest(rows[idx])


def trajectory(window, past: mem.Prefix) -> wm.Trajectory:
    """Only two visible anchors and the past executed commands are retained."""
    a = past.images[:,:2].clone().contiguous()
    u = past.blocks.flatten(2)
    return wm.Trajectory(a,u,source.forecast(window,a,u))


def predict(nets: dict, tr: wm.Trajectory, legacy: dict, weights: dict) -> dict:
    outputs = {}
    for net in nets.values():
        outputs.update({k:v[:,-1].copy() for k,v in train.predict(net,tr).items()})
    a = outputs["base"]
    check(np.array_equal(a,legacy["window_roll"]), "Strong prior changed")
    for k in MARKS:
        outputs["old_"+k] = legacy[k]
        outputs["mix_"+k] = a+np.float32(weights[k])*(legacy[k]-a)
    outputs["frozen_roll"] = legacy["frozen_roll"]
    check(set(outputs) == set(MODES) and all(x.shape==a.shape and x.dtype==np.float32
          and np.isfinite(x).all() for x in outputs.values()),"Unaligned forecasts")
    return dict(**outputs,blind=tr.priors[:,0].cpu().numpy())


@torch.inference_mode()
def main() -> None:
    args, gpu = prior.options(), source.data.setup()
    cfg, prev_cache, record = dependencies(args.pilot,gpu)
    trial = int(bool(args.pilot))
    folder,cache = paths(args.pilot)
    seal(folder/"design.json",cfg,False)
    spec, x = fit.source(cfg["split"],gpu)
    z,u,blank,stats = prior.inputs(x,spec)
    items = {}
    for seed in cfg["seeds"]:
        obs = prior.observers(seed,trial,stats,blank)
        weights, vids = support(seed,trial,gpu,obs)
        models = {k:train.restore(seed,trial,k) for k in wm.ARMS}
        for L in (2,6,10):
            key = f"s{seed}-l{L}"
            history = mem.planner_view(z,u,blank,L).past
            before = record["items"][key]
            check(before["inputs"]==[digest(v.cpu().numpy()) for v in history],"Different observations")
            legacy = archive.retrieve(prev_cache/(key+".npz"),before["arrays"])
            values = predict(models, trajectory(obs.window,history), legacy,weights)
            items[key] = dict(weights=weights, sources=vids, inputs=before["inputs"],
                              arrays=archive.retain(cache/(key+".npz"),values,args.verify))
        del obs, models
        torch.cuda.empty_cache()
    check(cfg==dependencies(args.pilot,gpu)[0],"Changed evaluation models")
    seal(folder/"submitted.json",dict(design=sha(folder/"design.json"),items=items),args.verify)
    print("Submitted fixed residual observer", len(items), len(MODES))


if __name__ == "__main__":
    main()
