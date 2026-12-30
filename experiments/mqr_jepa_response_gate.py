"""Commit robust second-plan decisions before loading the two physical suffixes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_revision_evidence as old
from mqr.jepa import response_gate as gate

OUT = old.response.OUT/"gate"
ALTERNATIVES = dict(ring="ring", no_feedback="ring_off", ordinary_feedback="ring_feedback",
                    ordinary="ring_plain", swapped="ring_swapkey", common_only="ring_drop")
sha, save = old.sha, old.clips.save


def source(scope: str) -> tuple:
    proofs, cells, root = old.development("response", scope)
    paths = [Path(__file__), Path(old.__file__), Path(gate.__file__), root/"design.json",
             ROOT/"analysis/mqr_jepa_response_gate.py", ROOT/"analysis/mqr_jepa_revision_evidence.py",
             ROOT/"analysis/mqr_jepa_temporal_table.py", ROOT/"analysis/mqr_jepa_response_gate_protocol.md",
             ROOT/"test_mqr_jepa_response_gate.py"]
    if scope == "cube":
        proof = old.OUT.parent/"cube_audit/confirmed/response_precision.json"
        check(read(proof)["result"] == proofs["outcomes"], "Missing Cube audit")
        paths.append(proof)
    setup = dict(scope=scope, proofs=proofs, paths={str(p.relative_to(ROOT)):sha(p) for p in paths},
                 branches=ALTERNATIVES, first="ring", comparison="first_ring", trials=sorted(cells))
    return setup, cells, root


def commit(cell: old.Cell) -> dict:
    """Restrict access to proposal fields available at the live decision boundary."""
    epoch = cell.cases["ring"]
    path = cell.folder/"ring"
    slots = epoch["log"]["slots"]
    prefix = old.load_fields(cell.first, cell.manifest, ("displacement",))["displacement"]
    endpoint = cell.visual[:, -1].astype(float)+prefix
    row = dict(endpoint=digest(endpoint), slots=slots, arms={})
    if not slots:
        return row
    check(slots == sorted(set(slots)) and 0 <= slots[0] <= slots[-1] < len(endpoint), "Wrong slots")
    packed = epoch["arrays"]
    live = old.load_fields(path/"live", packed["live"], ("seen", "nominal"))
    current = live["seen"].astype(float)
    check(current.shape == (len(slots), 7, 192) and np.array_equal(live["nominal"],
          old.load_fields(path/"first_ring", packed["first_ring"], ("actions",))["actions"]),
          "Not the current Direct plan")
    residual = current[:, 0]-endpoint[slots]
    error = current[:, -1]-current[:, 1]
    row["inputs"] = [digest(x) for x in (current, live["nominal"])]
    for name, arm in ALTERNATIVES.items():
        fields = old.load_fields(path/arm, packed[arm], ("actions", "displacement"))
        stats = gate.evidence(*(torch.from_numpy(x) for x in (residual, error, fields["displacement"])))
        active = stats.accept.numpy()
        chosen = np.where(active[:, None, None], fields["actions"], live["nominal"])
        row["arms"][name] = dict(gain=stats.gain.tolist(), uncertainty=stats.uncertainty.tolist(),
                                 issued=active.tolist(), plan=digest(chosen))
    return row


def submit(scope: str, verify: bool) -> None:
    base = OUT/scope
    setup, cells, _ = source(scope)
    save(base/"design.json", setup, verify)
    results = {k:commit(c) for k, c in cells.items()}
    file = base/"submitted.json"
    save(file, dict(design=sha(base/"design.json"), cells=results), verify)
    if verify:
        save(file.with_suffix(".verified.json"), dict(record=sha(file)), False)
    print("Verified correction choices", scope, len(results))


def options(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--scope", choices=("planar", "nvidia", "cube"), default="planar")
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    opt = options(__doc__)
    submit(opt.scope, opt.verify)
