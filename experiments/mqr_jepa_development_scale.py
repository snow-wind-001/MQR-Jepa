"""Reconstitute only the two audited PushT development action normalizations.

This loader never opens the HDF5 archive. Every pair of (mean, std) must have
the same bits as its old Direct solver. It cannot create a new split.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_predictor_control as physical

SOURCE = physical.OUT/"receipts.json"


def restore(stats: np.ndarray, expected: str):
    """Rebuild sklearn's affine transform for row-wise physical commands [N,2]."""
    from sklearn.preprocessing import StandardScaler

    check(stats.shape == (2, 2) and stats.dtype == np.float64
          and np.isfinite(stats).all() and (stats[1] > 0).all()
          and digest(stats) == expected, "Unrecognized training-set normalization")
    scale = StandardScaler()
    scale.mean_, scale.scale_ = stats.copy()
    scale.n_features_in_ = 2
    return scale


def scaling(_archive, table: dict) -> dict:
    """Require every historical draw to agree. Deliberately ignore the data handle."""
    prior = read(SOURCE)
    result = {}
    expected = {k for k,m in table.items() if m["panel"] in physical.PANELS}
    check(len(expected) == 36 and expected == set(prior["cells"]), "Wrong development panel")
    for key in sorted(expected):
        meta = table[key]
        name = meta["panel"]
        stats = np.asarray(prior["cells"][key]["scale"], dtype=float)
        signature = physical.baseline(key, meta)["trace"]["action_statistics_sha256"]
        transform = restore(stats, signature)
        if name in result:
            old = result[name]
            check(digest(np.stack([old.mean_, old.scale_])) == signature,
                  "Draw-specific changes in normalization")
        result[name] = transform
    check(set(result) == set(physical.PANELS), "Missing evaluation normalization")
    return result


def provenance() -> dict:
    files = (SOURCE, Path(__file__), ROOT/"test_mqr_jepa_development_scale.py")
    return {str(p.relative_to(ROOT)):physical.e1.sha256_file(p) for p in files}


def adjoint(stage: str, verify: bool, workers: int) -> None:
    """Supply cached constants to the version bound to the gradient precision study."""
    from experiments import mqr_jepa_adjoint_control as run
    from analysis import mqr_jepa_adjoint_control as replay

    check(stage in ("experiments", "analysis"), "Unexpected stage")
    invocation = dict(code=provenance(), source="old Direct action statistics",
                      rows=36, upstream=physical.e1.sha256_file(Path(run.__file__)))
    receipt = run.OUT/"normalization.json"
    physical.clips.save(receipt, invocation, verify or stage == "analysis")
    with patch.object(physical.enc, "scaling", scaling):
        if stage == "experiments":
            run.run(verify, False, workers)
        else:
            replay.audit(verify, workers)
    check(provenance() == invocation["code"], "Normalization source changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("experiments", "analysis"))
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    adjoint(args.stage, args.verify, args.workers)
