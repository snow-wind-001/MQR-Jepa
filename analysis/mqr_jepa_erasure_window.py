"""Independent window assembly and execution check for the short-context control."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_window as experiment
from mqr.jepa import erasure_window as short
from mqr.jepa.erasure_memory import Prefix

fit, data = experiment.fit, experiment.data


def independent(model, prefix: Prefix, rollout: bool) -> torch.Tensor:
    """Explicit token and action queues. Only new pixels can re-anchor an observation."""
    frames, blocks = prefix
    history = [frames[:, 0], frames[:, 1]]
    for t in range(1, blocks.size(1)):
        context = torch.stack(history[-3:], 1)
        commands = blocks[:, :t+1][:, -3:].reshape(len(frames), -1, 10)
        x = model.predictor(context, model.action_encoder(commands))
        y = model.pred_proj(x.flatten(0, 1)).view_as(context)[:, -1]
        history.append(y if rollout else frames[:, t+1])
    return y


@torch.no_grad()
def main() -> None:
    args = experiment.options()
    gpu = data.setup()
    spec, a = fit.source("pilot" if args.pilot else "fit", gpu)
    folder, cache = experiment.folders(args.seed, args.pilot)
    seq = experiment.schedule(a["lengths"], args.seed, args.pilot)
    design = read(folder/"design.json")
    check(experiment.design(args, gpu, spec, seq)==design, "Changed predictor recipe")
    item = signed(folder/"submitted.json")
    trace = fit.archive.retrieve(cache/"loss.npz", item["trace"])["trace"]
    check(trace.shape==(len(seq[0]), 2) and (trace>=0).all() and np.isfinite(trace).all(),
          "Bad window learning trace")
    model = experiment.restore(args.seed, args.pilot)
    ref = data.model()
    visual = torch.nn.ModuleList([ref.encoder,ref.projector])
    part = short.components(model)
    check(item["visual"]==fit.labels(fit.arrays(visual))
          and item["parameters"]==fit.parameters(part)
          and fit.labels(fit.arrays(part)) != fit.labels(fit.arrays(short.components(ref)))
          and not any(p.requires_grad for p in model.parameters()), "Invalid frozen predictor")
    counts = [int(p) for k,p in part.named_buffers() if k.endswith("num_batches_tracked")]
    before = [int(p) for k,p in short.components(ref).named_buffers() if k.endswith("num_batches_tracked")]
    check(len(counts)==1 and counts[0]-before[0]==len(trace), "BatchNorm count changed")
    ratios = fit.schedule(a["lengths"],args.seed,args.pilot)
    check(np.array_equal(seq[0],np.concatenate([p[0] for p in ratios])) and
          np.array_equal(seq[1],np.concatenate([p[1] for p in ratios])), "Unpaired clips")
    i, f = seq[0][0],seq[1][0]
    z = torch.from_numpy(a["z"][i[:,None]+np.arange(0,51,5)]).to("cuda:0")
    u = torch.from_numpy(a["actions"][i[:,None]+np.arange(50)]).to(z.device).reshape(128,10,5,2)
    blank = torch.from_numpy(a["hidden"]).to(z.device)
    x, command, tgt = short.batches(z, u, torch.from_numpy(f).to(z.device), blank)
    images = z.clone()
    for row in np.flatnonzero(~f):
        images[int(row), 2:].copy_(blank.expand(9, -1))
    for t in range(8):
        check(torch.equal(x[t::8],images[:,t:t+3]) and torch.equal(tgt[t::8],z[:,t+1:t+4])
              and torch.equal(command[t::8],u[:,t:t+3].flatten(2)), "Bad window offset")
    images[:,2:] = blank
    view = Prefix(images,u)
    replays = {}
    for kind in (False,True):
        obs = short.estimate(model,view,rollout=kind)
        y = independent(model,view,kind)
        check(torch.equal(obs,y) and torch.isfinite(y).all(),"Token roll-in changed")
        replays["roll" if kind else "short"]=digest(y.cpu().numpy())
    fit.seal(folder/"audit.json",dict(submitted=sha(folder/"submitted.json"), updates=len(trace),
             sample=replays, last=trace[-128:].astype(float).mean(0).tolist()), args.verify)
    print("Audited trained LeWM",args.seed,len(trace),flush=True)


if __name__=="__main__":
    main()
