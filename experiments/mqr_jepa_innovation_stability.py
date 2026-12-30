"""Evaluate a robust encoder reference and delayed address admission on P0.

Only development draws. The P0 physical controller is not retrained. All
candidate and control transitions use the same frozen evaluation protocol.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_innovation_memory as base
from mqr.jepa.innovation_memory import AddressMemory, InnovationBasis
from mqr.jepa.innovation_reference import ConfirmedMemory, ResidualReference

DEST = base.DEST.parent / "innovation_stability"
CORRECTIONS = ("raw", "ols", "distilled", "instant", "switch", "highpass", "clip", "tracking")
CONTROLS = {
    "confirmed": {},
    "preallocated": {"reserve": True},
    "one_slot": {"capacity": 1},
    "two_slots": {"capacity": 2},
    "clear_128": {"clear_after": 128},
    "shared": {"shared": True},
    "sum": {"method": "sum"},
    "fifo": {"method": "fifo"},
    "short_fifo": {"method": "fifo", "planes": 2},
}


def code() -> dict[str, str]:
    return {**base.code(), **{name: sha256((ROOT / name).read_bytes()).hexdigest() for name in (
        "mqr/jepa/innovation_reference.py", "experiments/mqr_jepa_innovation_stability.py",
        "analysis/mqr_jepa_innovation_stability.md")}}


def corrected(reference: ResidualReference, data: dict, stage: str, method: str) -> list[np.ndarray]:
    """The distilled arms have no access to the actual live predictor output."""
    zs = base.episodes(data, stage, "encoder")
    if method in ("ols", "distilled"):
        return [reference.apply(z, None, method) for z in zs]
    us = base.episodes(data, stage, "innovation")
    return [reference.apply(z, u, method) for z, u in zip(zs, us, strict=True)]


def replay(seed: int, directory: Path, *, require_reference: bool = True) -> dict:
    """Only the 96 ambient episodes determine coefficients and bases."""
    sources = code()
    arrays, info = base.tape.load(directory, seed, require_reference=require_reference)
    if info["blocks"][base.SOURCE]["n"] != 96:
        raise ValueError("Expected the unmodified source calibration budget")

    def source(channel: str) -> np.ndarray:
        return np.concatenate([v[1:] for v in base.episodes(arrays, base.SOURCE, channel)])

    reference = ResidualReference.fit(source("encoder"), source("innovation"), device="cuda:0")
    results, calibration = {}, {}
    for method in CORRECTIONS:
        basis = InnovationBasis.fit(corrected(reference, arrays, base.SOURCE, method), info["idle"])
        calibration[method] = {"spectrum": list(basis.spectrum), "payload": basis.payload + reference.payload(method),
                               "center": basis.center.tolist(), "matrix": basis.matrix.tolist()}
        sequences = {stage: [basis.encode(x) for x in corrected(reference, arrays, stage, method)]
                     for stage in info["blocks"] if stage != base.SOURCE}
        variants = [(method, {}, AddressMemory)]
        if method == "tracking":
            variants.extend((arm, cfg, ConfirmedMemory) for arm, cfg in CONTROLS.items())
        if method == "distilled":
            variants.append(("confirmed_distilled", {}, ConfirmedMemory))
        if method == "raw":
            variants.append(("confirmed_raw", {}, ConfirmedMemory))
        for arm, cfg, factory in variants:
            data = base.execute(arrays, sequences, info["blocks"], cfg, seed, factory=factory)
            results[arm] = data
            row = data["T3"]
            print(seed, arm, "T1 pairs", data["T1"]["tests"]["t1_paired_eval"]["both"],
                  "L96", data["T2"]["tests"]["t2_eval_L96"]["hits"],
                  "S4", row["tests"]["S4_eval"]["hits"],
                  "births", sum(len(r["new_slots"]) for r in row["train"].values()),
                  "S2 entry", row["before_feedback"]["S2_revisit"]["hits"], flush=True)
    if sources != code():
        raise ValueError("Source changed during replay")
    return {"scope": "reconstructed_p0_development", "seed": seed, "sources": sources,
            "tape_sha256": sha256(base.tape.paths(directory, seed)[1].read_bytes()).hexdigest(),
            "basis": calibration, "arms": results,
            "reference": {k: v.tolist() for k, v in vars(reference).items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=base.DEV_SEEDS, default=list(base.DEV_SEEDS))
    parser.add_argument("--tapes", type=Path, default=base.tape.TAPES)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--provisional", action="store_true")
    args = parser.parse_args()
    if args.provisional and args.verify:
        parser.error("Need complete physical reference")
    base.tape.runner.validate_compute_device("cuda:0", 1)
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        path = args.out / f"innovation-{seed}.json"
        result = replay(seed, args.tapes, require_reference=not args.provisional)
        if args.verify:
            if result != json.loads(path.read_text()):
                raise ValueError(f"Decision reconstruction changed for {seed}")
        else:
            with path.open("x") as fp:
                json.dump(result, fp, sort_keys=True, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
