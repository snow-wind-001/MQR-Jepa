"""Fit weighted imitation heads on the physical GPU and store all decisions before analysis."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_real_shape as first
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_real_shape as parent
from experiments import mqr_jepa_real_signed as plans
from mqr.jepa import real_robust as model

PROTOCOL = ROOT/"analysis/mqr_jepa_real_robust_protocol.md"
OUTPUT = plans.BASE/"robust_plans.json"
CACHE = plans.HOME/"cache/real-robust"


def sources() -> dict:
    paths = (Path(__file__), PROTOCOL, Path(model.__file__), parent.OUTPUT, Path(first.__file__), first.OUTPUT)
    return {**parent.sources(), **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}}


def save(key: str, values: dict, verify: bool) -> dict:
    arrays = {k: v.cpu().numpy() for k, v in values.items()}
    path = CACHE/(key+".npz")
    hashes = {k:digest(v) for k,v in arrays.items()}
    check(all(np.isfinite(v).all() for v in arrays.values()), "Nonfinite robust model")
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as saved:
            check({k:digest(saved[k]) for k in saved.files} == hashes, "Changed robust proposals")
    else:
        with path.open("xb") as f:
            np.savez(f, **arrays)
    return hashes


def cuda(v: np.ndarray) -> torch.Tensor:
    return torch.tensor(v, device="cuda:0", dtype=torch.float64)


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    CACHE.mkdir(parents=True, exist_ok=True)
    inventory = sources()
    ref, base = plans.reference_data(), parent.inputs(gpu)
    original = read(parent.OUTPUT)
    check(original["code"] == parent.sources() and original["gpu"] == gpu
          and read(first.OUTPUT)["parent"] == e1.sha256_file(parent.OUTPUT), "Changed shape parent")
    data = {}
    for w in TRAIN:
        for view in plans.real.assets.VIEWS:
            label = f"{view}-s{w}"
            src, live = plans.evidence(gpu, view, w, ref)
            stats = src["statistics"]
            scale = float(np.sqrt(np.square(stats[1]).mean()))
            endpoint = parent.audit.verified(label+"-fit", base[label]["fit"])["measured"]
            ids = torch.tensor(src["starts"], device="cuda:0")
            x = cuda(src["z"][:,5])-cuda(src["z"][:,0])
            heads = model.fit(ids, x, cuda(src["raw"][:,:25]), cuda(endpoint), scale)
            check(len(heads["groups"]) == 79 and heads["weights"].shape == (86,478), "Incomplete controls")
            fit = save(label+"-fit", heads, verify)
            outputs = {}
            for key, query in live.items():
                d = cuda(query["goal"])-cuda(query["start"])
                history = cuda(query["previous"])*cuda(stats[1])+cuda(stats[0])
                plans_all = model.infer(heads, d, history, scale)
                prior = first.saved(label+"-"+key, original["cells"][label]["groups"][key])
                check(all(np.max(np.abs(v[0].cpu().numpy()-prior[k])) < 1.e-11
                          for k,v in plans_all.items() if k!="pool"), "Plain trajectory control changed")
                outputs[key] = save(label+"-"+key, dict(ids=torch.tensor(query["ids"]), **plans_all), verify)
            data[label] = dict(fit=fit, groups=outputs)
            print("Supported reweighting", label, flush=True)
    check(len(data) == 6 and sources() == inventory, "Incomplete sensitivity")
    plans.frames.save(OUTPUT, dict(gpu=gpu, code=inventory, cells=data, methods=list(model.METHODS),
                                  treatments=list(model.TREATMENTS)), verify)
    print("Saved robust plans", len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
