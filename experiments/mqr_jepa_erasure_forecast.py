"""Submit all decision-time latent forecasts before computing any hidden error."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read, digest
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_window as twin
from mqr.jepa import erasure_inference as infer
from mqr.jepa import erasure_memory as mem

fit, data = twin.fit, twin.data
OUT, CACHE = data.OUT/"forecast", data.CACHE/"forecast"


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pilot<0:
        p.error("Nonnegative trial required")
    return args


def trials(pilot: int) -> tuple:
    return ((0,), 1, 2, "pilot") if pilot else (fit.SEEDS, 0, 0, "dev")


def folders(pilot: int) -> tuple:
    if pilot:
        d = CACHE/f"pilot{pilot}"
        return d, d/"arrays"
    return OUT, CACHE


def parents(seed: int, pilot: int, gpu: str, partition: dict) -> dict:
    """Check all seeds' saved evidence and registration, without reading any result labels."""
    _, aid, wid, _ = trials(pilot)
    a, w = fit.folders(seed,aid)[0], twin.folders(seed,wid)[0]
    audit = signed(a/"audit.json")
    supervisor = signed(w/"audit.json")
    a0, w0 = read(a/"design.json"),read(w/"design.json")
    check(audit["design"]==sha(a/"design.json") and supervisor["submitted"]==sha(w/"submitted.json")
          and a0["partition"]==w0["source"]==partition and a0["gpu"]==w0["gpu"]==gpu
          and a0["seed"]==w0["seed"]==seed and a0["pilot"]==aid and w0["pilot"]==wid
          and a0["audit"]==w0["audit"] and a0["inputs"]==w0["parent"]
          and all(v["file"]==sha(a/(k+".json")) for k,v in audit["models"].items())
          and set(audit["models"])==set(fit.PHASES), "Missing fitted model receipt")
    parent = data.folders("pilot",3)[0] if pilot else data.folders("fit")[0]
    check(sha(parent/"audit.json")==a0["audit"] and sha(parent/"submitted.json")==a0["inputs"],
          "Different training parent")
    return dict(transport=sha(a/"audit.json"),window=sha(w/"audit.json"))


def manifest(pilot: int, gpu: str) -> dict:
    seeds,_,_,split = trials(pilot)
    src, _, _ = fit.parent(split,gpu)
    folder = data.folders(split,3 if pilot else 0)[0]
    model = {str(s):parents(s,pilot,gpu,src["source"]) for s in seeds}
    check(src["source"]["cases"][split]==digest(np.array(src["origins"], np.int64)), "Changed sources")
    refs = [Path(__file__),ROOT/"mqr/jepa/erasure_inference.py",ROOT/"analysis/mqr_jepa_erasure_forecast.py",
            ROOT/"analysis/mqr_jepa_erasure_forecast_protocol.md", ROOT/"test_mqr_jepa_erasure_forecast.py",
            ROOT/"analysis/mqr_jepa_erasure_training.py", ROOT/"analysis/mqr_jepa_erasure_window.py"]
    return dict(pilot=pilot,models=model,spans=list(data.SPANS),arms=list(infer.NAMES),gpu=gpu,split=split,
                code={str(p.relative_to(ROOT)):sha(p) for p in refs},sources=src["source"],
                audit=sha(folder/"audit.json"), design=sha(folder/"design.json"))


def observers(seed: int, pilot: int, stats: torch.Tensor, empty: torch.Tensor) -> infer.Observers:
    _, aid, wid, _ = trials(pilot)
    return infer.Observers(data.model(), twin.restore(seed,wid), fit.restore("chart",seed,aid),
                           {k:fit.restore(k,seed,aid) for k in mem.ARMS}, stats, empty)


def inputs(a: dict, spec: dict) -> tuple:
    check((a["lengths"]==81).all(), "Incomplete histories")
    tensors = [torch.from_numpy(a[k]).to("cuda:0") for k in ("z","actions","hidden")]
    z = tensors[0].view(-1,81,192)
    return z,tensors[1].view(-1,81,2),tensors[2],z.new_tensor(spec["scale"])


def forward(models: infer.Observers, history: mem.Prefix) -> dict:
    """No archive index, target latent, or demonstration suffix is passed here."""
    result = {name:models(name,history).cpu().numpy() for name in infer.NAMES}
    update = infer.calibrate(models.chart,history,models.stats)
    result["gain"] = update.gain.cpu().numpy()
    check(all(x.dtype==np.float32 and np.isfinite(x).all() for x in result.values()), "Bad forecast")
    return result


@torch.inference_mode()
def main() -> None:
    args = options()
    gpu = data.setup()
    cfg = manifest(args.pilot,gpu)
    folder,cache = folders(args.pilot)
    fit.seal(folder/"design.json",cfg,False)
    spec,a = fit.source(cfg["split"],gpu)
    z,u,empty,stats = inputs(a,spec)
    items = {}
    for key in cfg["models"]:
        models = observers(int(key), args.pilot, stats, empty)
        for span in data.SPANS:
            past = mem.planner_view(z,u,empty,span).past
            outputs = forward(models,past)
            name = f"s{key}-l{span}"
            items[name] = dict(inputs=[digest(x.cpu().numpy()) for x in past],
                               arrays=fit.archive.retain(cache/(name+".npz"),outputs,args.verify))
        del models
        torch.cuda.empty_cache()
    check(cfg==manifest(args.pilot,gpu),"Changed prediction design")
    fit.seal(folder/"submitted.json",dict(design=sha(folder/"design.json"),items=items),args.verify)
    print("Submitted erased forecasts",len(items),len(infer.NAMES),flush=True)


if __name__=="__main__":
    main()
