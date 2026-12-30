"""Freeze five-block JEPA plans from observed histories and the recorded goal alone."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_real as audit
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_predictor_real as parent
from mqr.jepa import real_plan as control
from mqr.jepa.real_shape import pairs

fit, e1, save = parent.fit, parent.e1, parent.signed.frames.save
CACHE = parent.signed.HOME/"cache/real-plan"
BASE = parent.signed.BASE/"plan"
OUT = BASE/"paths.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_real_plan_protocol.md"
GROUPS = ("support", *parent.signed.REGIMES)
ARMS = parent.PLANS


def versions() -> dict:
    paths = (PROTOCOL, Path(__file__), Path(control.__file__), Path(audit.__file__), parent.OUT,
             ROOT/"test_mqr_jepa_real_plan.py", ROOT/"mqr/jepa/real_robust.py", ROOT/"mqr/jepa/real_shape.py")
    return {**parent.versions(), **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}}


def histories(src: dict) -> dict:
    """The last observed support image coincides with the start of the next segment."""
    data = src["support"]
    ids = data["starts"]
    i = pairs(torch.from_numpy(ids)).numpy()
    z, actions = data["z"], data["actions"]
    check(len(i) == 478 and len(ids) == 558 and np.array_equal(np.unique(ids[:, 0]), np.arange(80))
          and np.array_equal(data["frames"][i-1, 5], data["frames"][i, 0])
          and np.array_equal(z[i-1, 5], z[i, 0]), "Missing contiguous recording")
    result = dict(support=dict(ids=ids[i], observed=z[i-1, :6], past=actions[i-1, :5], goal=z[i, 5]))
    for group, (lo, hi) in parent.signed.REGIMES.items():
        d = src["validation" if group == "validation" else "test"]
        keep = (d["starts"][:, 0] >= lo) & (d["starts"][:, 0] < hi)
        result[group] = dict(ids=d["starts"][keep], observed=d["z"][keep, :6],
                             past=d["actions"][keep, :5], goal=d["z"][keep, 10])
        check(np.array_equal(np.unique(result[group]["ids"][:, 0]), np.arange(lo, hi)),
              "Missing episode")
    return result


def plans(model, nets: dict, items: dict) -> dict:
    """This input is restricted to six observed frames, five prior actions and the goal."""
    check(set(items) == {"ids", "observed", "past", "goal"}, "Unknown visible input")
    result = dict(ids=items["ids"])
    pieces = []
    for i in range(0, len(items["ids"]), parent.real.BATCH):
        s = slice(i, i+parent.real.BATCH)
        prefix = parent.prefix(items["observed"][s], items["past"][s])
        goal = torch.from_numpy(items["goal"][s].copy()).to(fit.DEVICE)
        row = {}
        for name in ARMS:
            key, policy = parent.ARMS[name]
            plan = parent.history.plan(model, nets[key], prefix, goal, policy)
            row[name+"_actions"] = plan.actions.cpu().numpy()
            row[name+"_z"] = plan.prediction.cpu().numpy()
        pieces.append(row)
    for k in pieces[0]:
        result[k] = np.concatenate([r[k] for r in pieces])
    check(all(np.array_equal(result["off_"+k], result["frozen_"+k]) for k in ("z", "actions"))
          and all(np.array_equal(result[k+"_actions"][:, 0], result["frozen_actions"][:, 0]) for k in ARMS)
          and all(np.isfinite(a).all() for a in result.values()), "Unexpected original plan")
    return result


def path(label: str, group: str) -> Path:
    return CACHE/f"{label}-{group}.npz"


@torch.inference_mode()
def run(verify: bool, pilot: bool) -> None:
    gpu = e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context

    reference, panels = audit.inventory()
    receipts, _, _ = parent.simulated.training()
    spec = dict(code=versions(), gpu=gpu, arms=list(ARMS), primary=control.PRIMARY)
    if not pilot:
        save(BASE/"design.json", spec, verify)
    records = {}
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            model = fit.checkpoint(weight, receipts["weights"][str(weight)])
            nets = parent.simulated.networks(weight)
            before = [fit.hashes(m) for m in (model, *nets.values())]
            for view in parent.VIEWS:
                label = f"{view}-s{weight}"
                records[label] = {}
                data = histories(parent.load(gpu, view, weight, reference))
                for group, items in data.items():
                    outputs = plans(model, nets, items)
                    if group != "support":
                        source = panels[label]["validation" if group == "validation" else "test"]["arrays"]
                        check(all(digest(outputs[m+"_actions"]) == source[group+"__"+m] for m in ARMS),
                              "Goal plans drifted from the independently submitted proposals")
                    check(before == [fit.hashes(m) for m in (model, *nets.values())],
                          "Planner parameters changed on recorded histories")
                    if not pilot:
                        records[label][group] = dict(inputs={k: digest(v) for k, v in items.items()},
                            outputs=fit.retain(path(label, group), outputs, verify))
                    print("Checked visible plans", label, group, len(items["ids"]), flush=True)
                    if pilot and group == "validation":
                        return
            del model, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(spec["code"] == versions() and len(records) == 6, "Changed plan inputs")
    save(OUT, dict(design=e1.sha256_file(BASE/"design.json"), panels=records), verify)
    print("Verified visible plans", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group()
    cmd.add_argument("--verify", action="store_true")
    cmd.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot)
