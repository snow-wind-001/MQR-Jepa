"""Submit all self-generated plans on fixed expert clip goals before measuring the simulator."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_imagined_policy as learned

fit, clips, e1 = learned.fit, learned.clips, learned.e1
BASE, CACHE = learned.OUT, learned.CACHE
OUT = BASE/"diagnostic.json"
PRIMARY = learned.MAIN
EXTRA = {PRIMARY+"_"+m: m for m in ("swap", "reset", "current", "off")}
ARMS = ("frozen", *learned.SPECS, *EXTRA)


def codes() -> dict:
    return {**learned.versions(), "submission": e1.sha256_file(Path(__file__)),
            "models": e1.sha256_file(BASE/"training.json"),
            "original_forecasts": e1.sha256_file(learned.parent.OUT)}


def branch(name: str) -> tuple[str, str]:
    if name == "frozen" or name in EXTRA:
        return PRIMARY, EXTRA.get(name, "off")
    check(name in learned.SPECS, "Unexpected policy")
    return name, "keep"


def path(weight: int, name: str) -> Path:
    return CACHE/"diagnostic"/f"{weight}-{name}.npz"


@torch.inference_mode()
def propose(model, net, method: str, z: torch.Tensor, previous: torch.Tensor) -> dict:
    """Restrict data to start, goal and the initial five previous actions."""
    check(z.shape == (len(z), 2, 192) and previous.shape == (len(z), 10), "Unscheduled inputs")
    log = []
    for x, b in zip(z.split(learned.MICRO), previous.split(learned.MICRO), strict=True):
        # Preserve the stride of the original [B,8,D] clip without exposing
        # any other observed frame to the planning interface.
        layout = x.new_zeros((len(x), 8, 192))
        layout[:, [0, 5]] = x
        x, b = layout.to(fit.DEVICE), b.to(fit.DEVICE)
        plan = net.plan(model, x[:, 0], x[:, 5], b, method=method)
        # Independent application of the unmodified prediction law to issued blocks.
        ref = learned.parent.pf.PredictorFusion("frozen").eval()
        pred = ref.imagine(model, x[:, 0], plan.actions)
        check(torch.equal(pred, plan.prediction), "Predicted an uncorrected action")
        log.append({k: v.cpu().numpy() for k,v in plan._asdict().items()})
    return {k: np.concatenate([r[k] for r in log]) for k in log[0]}


def validate(plans: dict, previous: dict) -> None:
    base, primary = plans["frozen"], plans[PRIMARY]
    check(set(plans) == set(ARMS) and all(np.isfinite(v).all() for r in plans.values() for v in r.values())
          and all(r["actions"].shape == (372, 5, 10) and r["prediction"].shape == (372, 5, 192)
                  and r["adjustment"].shape == (372, 5, 10) and abs(r["adjustment"]).max() <= .5
                  for r in plans.values()), "Missing, invalid or unbounded plans")
    check(digest(base["actions"]) == previous["issued"] and digest(base["prediction"]) == previous["plan"]
          and all(np.array_equal(v, plans[PRIMARY+"_off"][k]) for k,v in base.items()),
          "Failed to recover the original JEPA trajectory")
    for intervention, count in (("swap", 2), ("reset", 1)):
        altered = plans[PRIMARY+"_"+intervention]
        check(all(np.array_equal(primary[k][:, :count], altered[k][:, :count]) for k in primary),
              "Intervention affected a causal prefix")


def submit(verify: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    panels, raw, manifest = learned.inventory(gpu)
    previous = read(learned.parent.OUT)
    spec = dict(gpu=gpu, code=codes(), arms=list(ARMS), windows=manifest["windows"][4480:], proposals={})
    check(previous["code"] == learned.parent.versions() and previous["sources"] == spec["windows"],
          "Mismatched archived baseline")
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            source = panels["weights"][str(w)]
            model = fit.checkpoint(w, source)
            nets = {name: learned.restore(w, name) for name in learned.SPECS}
            frozen = [fit.hashes(m) for m in (model, *nets.values())]
            data = fit.features(w, "evaluation", source, raw)
            results = {}
            for name in ARMS:
                key, method = branch(name)
                results[name] = propose(model, nets[key], method, data["original"][:, [0, 5]].contiguous(),
                                        data["previous"][:, 0].contiguous())
                print("Committed imagined policy", w, name, flush=True)
            check(frozen == [fit.hashes(m) for m in (model, *nets.values())], "Changed evaluation weights")
            validate(results, previous["panels"][str(w)]["frozen"])
            spec["proposals"][str(w)] = {k: fit.retain(path(w, k), r, verify) for k,r in results.items()}
            del model, nets, data, results
            gc.collect()
            torch.cuda.empty_cache()
    check(spec["code"] == codes(), "Changed diagnostic program")
    clips.save(OUT, spec, verify)
    print("Verified imagined policies", len(ARMS)*len(TRAIN))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify", action="store_true")
    submit(args.parse_args().verify)
