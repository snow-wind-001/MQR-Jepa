"""Paired timing and allocated CUDA peaks on previously used training inputs only."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_adjoint_precision as precision
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_adjoint_control as study

fit, clips, e1, ctl = precision.fit, precision.clips, precision.e1, precision.ctl
ARMS = ("frozen", "multi_ring", "adjoint_frozen", "adjoint_ring")
SCOPES = ("encoded", "images")
BATCHES = (1, 100)
TRIALS = ("a", "b")
REPEAT = 12
WARMUP = 3


def rotation(offset: int) -> tuple:
    """Four evenly rotated execution orders, reversed across timing runs."""
    seq = ARMS if offset >= 0 else ARMS[::-1]
    n = abs(offset) % len(seq)
    return seq[n:]+seq[:n]


def examples(raw: dict) -> np.ndarray:
    """Two original frames, with no hidden RGB or state in the controller input."""
    data = []
    for key, _ in clips.batches():
        check(key.startswith("fit-"), "Non-training source")
        part = clips.load(clips.CACHE/"pixels"/(key+".npy"), raw["samples"][key]["pixels"])
        data.append(part[:, [0,5]])
        if sum(len(v) for v in data) >= max(BATCHES):
            break
    x = np.concatenate(data)[:max(BATCHES)]
    check(x.shape == (100,2,224,224,3) and x.dtype == np.uint8, "Incorrect source frames")
    return x


@torch.no_grad()
def encode(model, processor, frames: np.ndarray, previous: torch.Tensor) -> tuple:
    info = {name:processor._prepare_info({"pixels":frames[:, i:i+1]})["pixels"]
            for i,name in enumerate(("pixels","goal"))}
    info["action"] = previous[:, None]
    data = {k:v.to(fit.DEVICE) for k,v in info.items()}
    start = model.encode(dict(data))["emb"][:, -1]
    return start, model._encode_goal(data), data["action"][:, 0]


def clock(fn) -> tuple:
    """Host elapsed time includes synchronization. No logging or digest runs inside."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    t = time.perf_counter_ns()
    result = fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter_ns()-t
    peak = torch.cuda.max_memory_allocated()
    return dict(ns=elapsed, before=before, peak=peak, extra=peak-before), result


def measure(model, nets: dict, processor, frames: np.ndarray, previous: torch.Tensor,
            scope: str, trial: str) -> dict:
    check(len(frames) == len(previous) and scope in SCOPES and trial in TRIALS, "Cost inputs")
    encoded = encode(model, processor, frames, previous) if scope == "encoded" else None
    def once(name: str):
        z, g, p = encoded if encoded is not None else encode(model, processor, frames, previous)
        key, rule = study.setting(name, 0)
        commands = ctl.solve(model, nets[key], z, g, p, rule).actions
        return commands if scope == "encoded" else commands.cpu()
    plans = {}
    for _ in range(WARMUP):
        for name in ARMS:
            plans[name] = digest(once(name).cpu().numpy())
    samples = []
    for j in range(REPEAT):
        for name in rotation(j+1 if trial == "a" else -1-j):
            record, output = clock(lambda: once(name))
            check(plans[name] == digest(output.cpu().numpy()), "Action changed during timing")
            samples.append(dict(block=j, name=name, **record))
            del output
    return dict(plans=plans, samples=samples)


def versions() -> dict:
    return {**precision.versions(), "precision":e1.sha256_file(precision.DESTINATION),
            "timing":e1.sha256_file(Path(__file__)), "tests":e1.sha256_file(ROOT/"test_mqr_jepa_adjoint_cost.py")}


def run(trial: str) -> None:
    gpu = e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context

    file = study.OUT/f"time_{trial}.json"
    check(not file.exists() and trial in TRIALS, "Previously recorded timing run")
    receipts, raw, manifest = study.forecast.training()
    gradient = read(precision.DESTINATION)
    check(gradient["code"] == precision.versions() and gradient["gpu"] == gpu, "Changed gradient controls")
    _, processor = study.forecast.tokens.preprocess()
    rgb = examples(raw)
    output = dict(code=versions(), trial=trial, gpu=gpu, device=torch.cuda.get_device_name(),
                  inputs=manifest["windows"][:100], rgb=digest(rgb), weights={})
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            info = receipts["weights"][str(weight)]
            model, nets = fit.checkpoint(weight, info), precision.networks(weight)
            signatures = [fit.hashes(m) for m in (model, *nets.values())]
            data = fit.features(weight,"fit",info,raw,pilot=True)
            record = {}
            for n in BATCHES:
                x = rgb[:n]
                p = data["previous"][:n,0].contiguous()
                row = {s:measure(model,nets,processor,x,p,s,trial) for s in SCOPES}
                check(row["encoded"]["plans"] == row["images"]["plans"], "Different plan signatures")
                record[str(n)] = row
                print("Measured solve", weight, n, flush=True)
            check(signatures == [fit.hashes(m) for m in (model, *nets.values())], "Changed parameters")
            output["weights"][str(weight)] = record
            del model, nets, data
            gc.collect()
            torch.cuda.empty_cache()
    check(output["code"] == versions(), "Cost study changed")
    clips.save(file,output,False)
    print("Measured timing trial", trial)


def validate(samples: list[dict], trial: str) -> dict[str, list[dict]]:
    check(len(samples) == REPEAT*len(ARMS) and trial in TRIALS, "Missing timing cells")
    values = {name:[] for name in ARMS}
    for j in range(REPEAT):
        order = rotation(j+1 if trial == "a" else -1-j)
        for i,name in enumerate(order):
            v = samples[j*len(ARMS)+i]
            check(v["block"] == j and v["name"] == name and v["ns"] > 0
                  and 0 < v["before"] <= v["peak"] and v["extra"] == v["peak"]-v["before"],
                  "Invalid timing record")
            values[name].append(v)
    return values


def report(verify: bool) -> None:
    files = [study.OUT/f"time_{t}.json" for t in TRIALS]
    left, right = map(read, files)
    check(left["code"] == versions()
          and all(left[k] == right[k] for k in ("gpu","device","rgb","inputs","code"))
          and left["trial"] == "a" and right["trial"] == "b", "Timing setup changed")
    stats = {}
    for n in BATCHES:
        for scope in SCOPES:
            runs = []
            for w in map(str,TRAIN):
                a,b = (v["weights"][w][str(n)] for v in (left,right))
                check(a["encoded"]["plans"] == a["images"]["plans"]
                      == b["encoded"]["plans"] == b["images"]["plans"]
                      and set(a[scope]["plans"]) == set(ARMS), "Different repeated actions")
                runs.extend(validate(v[scope]["samples"], t) for v,t in zip((a,b),TRIALS,strict=True))
            group = stats[f"{scope}-{n}"] = {}
            def vector(key: str, field: str) -> np.ndarray:
                return np.asarray([r[field] for v in runs for r in v[key]],dtype=float)
            for name in ARMS:
                elapsed = vector(name,"ns")
                reference = study.ADJOINTS.get(name, name)
                group[name] = dict(n=len(elapsed), ms=np.quantile(elapsed/1.e6,[.1,.5,.9]).tolist(),
                                   paired_ratio=float(np.median(elapsed/vector(reference,"ns"))),
                                   peak=int(vector(name,"peak").max()), extra=int(vector(name,"extra").max()),
                                   peak_range=[int(vector(name,"extra").min()), int(vector(name,"extra").max())])
    clips.save(study.OUT/"cost.json",dict(raw=[e1.sha256_file(p) for p in files],stats=stats),verify)
    print("Verified paired costs", len(ARMS)*REPEAT*len(BATCHES)*len(TRIALS)*len(SCOPES)*len(TRAIN))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial",choices=TRIALS)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.trial is not None:
        check(not args.verify, "Cannot replay wall-clock timings")
        run(args.trial)
    else:
        report(args.verify)
