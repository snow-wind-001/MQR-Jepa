"""Measure only the registered Cholesky solve on the signed UR5 support features."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest
from experiments import mqr_jepa_episode_history as study


@torch.inference_mode()
def timed(gpu: str, attempt: int) -> None:
    spec = study.design(gpu)
    support, _ = study.previous.inventory(True)
    first = study.old.prior.VIEWS[0]
    data = study.old.combine(study.old.prior.load(gpu, first, 0, support))
    study.continuity(data)
    rows = np.arange(len(data["starts"]))
    check(len(rows)==558 and data["starts"][-1,0]==79, "Expected the complete support episodes")
    results = {}
    for task in study.TASKS:
        limit = study.old.threshold(study.old.tensor(data["raw"][:,25:])) if task=="policy" else None
        labels = study.old.labels(data,rows,task,limit)
        heads = {}
        for name in ("carry","wide","wide_ema"):
            mode,width = study.METHODS[name]
            _,_,head,_,_ = study.fit(data, rows, mode, width, task, labels)
            heads[name] = head
        values = {name:[] for name in heads}
        reference = {name:head.coefficients() for name,head in heads.items()}
        rng = np.random.default_rng(13571)
        for i in range(120):
            for name in rng.permutation(list(heads)):
                torch.cuda.synchronize()
                now = perf_counter_ns()
                result = heads[name].coefficients()
                torch.cuda.synchronize()
                ms = (perf_counter_ns()-now)*1.e-6
                check(torch.equal(reference[name],result), "Nondeterministic coefficients")
                if i>=20:
                    values[name].append(ms)
        results[task] = {name:dict(ms=t, quartiles=np.quantile(t,[.25,.5,.75]).tolist(),
                                   coef=digest(reference[name].cpu().numpy())) for name,t in values.items()}
    check(spec==study.design(gpu), "Changed design")
    path = study.OUT/f"solve_time_{attempt}.json"
    study.save(path,dict(physical_gpu=gpu, source="image-s0 support", torch=str(torch.__version__),
                         program=study.sha(Path(__file__)), spec=spec, results=results),False)
    print("Verified solve time replicates",attempt,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt",type=int,choices=(1,2),required=True)
    options = parser.parse_args()
    timed(study.old.e1.bind_gpu(),options.attempt)
