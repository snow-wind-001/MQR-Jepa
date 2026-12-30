"""Audit shared offsets before replaying issued commands from historical PushT replans."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_actor_control as physics
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_arrival_translation as trial
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_translation_control as plans

OUTPUT = frames.OUT/"translation_control.json"


def validate_offsets() -> dict:
    """The cached pre-action nominal readouts must apply at every new rollout step."""
    ref, records = read(trial.OUTPUT), read(plans.OUTPUT)
    check(ref["code"] == trial.version() and records["code"] == plans.versions(), "Unbound evidence")
    errors = {}
    for key, panel in records["panels"].items():
        plan = plans.load(key, panel["arrays"])
        with np.load(trial.CACHE/(key+".npz"), allow_pickle=False) as f:
            z = f["forecasts"]
        check(digest(z) == ref["records"][key]["hashes"]["forecasts"], "Changed nominal shifts")
        expected = z[:, 0, [ref["methods"].index(m) for m in plans.ARMS]].transpose(1, 0, 2)
        check(np.array_equal(expected, plan["inputs"][:, :, 1]), "Not the previously fitted readout")
        changed = plan["inputs"][:, :, 1:].astype(np.float64)-plan["raw"][:, :, :-1]
        error = float(np.abs(changed-plan["offsets"][:, :, None]).max())
        check(error < 1.e-6, "Varying readout across blocks")
        errors[key] = error
    return errors


def run(verify: bool, workers: int) -> None:
    errors = validate_offsets()
    # The historical pairing auditor is shared. Redirect only its plan provider
    # and the retrospective comparison reference, leaving all physics intact.
    primary = "joint_ring"
    original = physics.compare

    def compare(rows, arms, base="frozen"):
        return original(rows, arms, "ring" if base == primary else base)

    with patch.object(physics, "plans", plans), patch.object(physics, "compare", compare):
        result = physics.report(workers)
    for values in result["summary"].values():
        values["ring"] = values.pop(primary)
        check(values["ring"]["reference"] == "ring", "Wrong comparison")
    result.update(offset_errors=errors, audit=plans.e1.sha256_file(Path(__file__)))
    frames.save(OUTPUT, result, verify)
    print("Checked translation physics", len(result["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    args = parser.parse_args()
    run(args.verify, args.workers)
