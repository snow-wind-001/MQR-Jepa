"""Freeze UR5 imitation proposals before scoring the unobserved commands."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_real_signed as audit
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_real_signed as plans
from mqr.jepa import real_shape as model

PROTOCOL = ROOT/"analysis/mqr_jepa_real_shape_protocol.md"
OUTPUT = plans.BASE/"shape_plans.json"
CACHE = plans.HOME/"cache/real-shape"


def sources() -> dict:
    paths = (Path(__file__), PROTOCOL, Path(model.__file__), plans.OUTPUT, audit.OUTPUT, Path(audit.__file__),
             ROOT/"analysis/mqr_jepa_intact_guarded.py")
    return {**plans.versions(), **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}}


def inputs(gpu: str) -> dict:
    """Verify the upstream recordings and the exact measured endpoint head used previously."""
    original = read(plans.OUTPUT)
    check(original["code"] == plans.versions() and original["gpu"] == gpu
          and original["methods"] == list(plans.METHODS)
          and read(audit.OUTPUT)["parent"] == e1.sha256_file(plans.OUTPUT), "Wrong endpoint parent")
    return original["cells"]


def save(key: str, values: dict, verify: bool) -> dict:
    path = CACHE/(key+".npz")
    hashes = {k: digest(v) for k, v in values.items()}
    check(all(np.isfinite(v).all() for v in values.values()), "Nonfinite command proposal")
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as f:
            check({k: digest(f[k]) for k in f.files} == hashes, "Offline command changed")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **values)
    return hashes


def learn(source: dict, scale: float) -> dict:
    """Fit from exactly the initial half of each of the 558 support windows."""
    ids = torch.tensor(source["starts"], device="cuda:0", dtype=torch.int64)
    check(torch.equal(torch.unique(ids[:, 0]), torch.arange(80, device=ids.device))
          and len(model.pairs(ids)) == 478, "Bad support history")
    z = torch.tensor(source["z"][:, (0, 5)], device=ids.device, dtype=torch.float64)
    y = torch.tensor(source["raw"][:, :25], device=ids.device)
    return model.fit(ids, z[:, 1]-z[:, 0], y, scale)


def decide(obs: dict, stats: np.ndarray, weights: dict, head: torch.Tensor, baseline: np.ndarray,
           scale: float) -> dict:
    """Use only the two released images, last five instructions and the previous frozen Direct output."""
    check(set(obs) == {"start", "goal", "previous", "ids"}, "Unexpected visible fields")
    raw = obs["previous"].astype(float)*stats[1]+stats[0]
    d = obs["goal"].astype(float)-obs["start"]
    x, past, actor = [torch.as_tensor(v, dtype=torch.float64, device=head.device) for v in (d, raw, baseline)]
    plans_by_name = model.infer(x, past, head, actor, scale, weights)
    expected = x@head
    for key in model.PROJECTED:
        check((plans_by_name[key].sum(1)-expected).abs().max() < 1.e-12, "Different endpoint")
    return {k: v.cpu().numpy() for k, v in plans_by_name.items()}


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    CACHE.mkdir(parents=True, exist_ok=True)
    versions = sources()
    reference = plans.reference_data()
    base = inputs(gpu)
    data = {}
    for w in TRAIN:
        for view in plans.real.assets.VIEWS:
            label = f"{view}-s{w}"
            src, live = plans.evidence(gpu, view, w, reference)
            scale = float(np.sqrt(np.square(src["statistics"][1]).mean()))
            heads = learn(src, scale)
            old = audit.verified(label+"-fit", base[label]["fit"])
            endpoint = torch.tensor(old["measured"], device="cuda:0")
            fits = save(label+"-fit", {k: v.cpu().numpy() for k, v in heads.items()}, verify)
            groups = {}
            for key, obs in live.items():
                entry = audit.verified(label+"-"+key, base[label]["proposals"][key])
                check(np.array_equal(obs["ids"], entry["ids"]), "Wrong baseline")
                actor = inverse_transform(entry["nominal"], src["statistics"])
                issued = decide(obs, src["statistics"], heads, endpoint, actor, scale)
                issued["tail"] = entry["physical"][plans.METHODS.index("measured")].astype(float)
                groups[key] = save(label+"-"+key, dict(ids=entry["ids"], **issued), verify)
            data[label] = dict(fit=fits, groups=groups)
            print("Offline shape", label, flush=True)
    check(len(data) == 6 and sources() == versions, "Incomplete shape plans")
    plans.frames.save(OUTPUT, dict(code=versions, gpu=gpu, cells=data, support=478), verify)
    print("Frozen shape", len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
