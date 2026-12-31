"""Inspect the input conditioning of five-tap TwoRoom actuator identification."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest
from analysis.mqr_jepa_temporal_counts import BASE, sha, signed


def columns(u: np.ndarray, stride: int = 1) -> np.ndarray:
    """Sum five successive two-axis lag regressors over each camera interval."""
    if u.shape != (len(u), 25, 2) or stride not in (1, 5) or not np.isfinite(u).all():
        raise ValueError("Expected complete nominal 25-step commands")
    history = np.pad(np.clip(u, -1., 1.).astype(float), ((0, 0), (4, 0), (0, 0)))
    matrix = np.stack([history[:, 4-lag:29-lag] for lag in range(5)], 2)
    return matrix.reshape(len(u), 25//stride, stride, 10).sum(2)


def diagnostic(u: np.ndarray, stride: int) -> dict:
    """Whole-design rank, condition by group and separation of matched-lag responses."""
    x = columns(u, stride)
    m = x.reshape(-1, 10)
    change = .5*(m[:, :2]+m[:, 8:])-m[:, 4:6]
    segment = x.reshape(-1, 8*(25//stride), 10) if len(u)%8 == 0 else m[None]
    return dict(rows=len(x), rank=int(np.linalg.matrix_rank(m)), condition=float(np.linalg.cond(m)),
                groups=np.percentile(np.linalg.cond(segment), [50, 90, 100]).tolist(),
                response_rms=float(np.sqrt((change**2).mean())))


def get(path: Path, signatures: dict, key: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as bank:
        x = bank[key]
    check(digest(x) == signatures[key], "Unverified actions")
    return x


def requests() -> dict:
    """Only the signed previously used development requests and wiring pilot."""
    home = Path(os.environ.get("STUDY", ROOT/".external/jepa-study")) / "cache"
    result = {}
    for version in ("e1", "e5"):
        root = BASE/"e1_development/room/dev"/version
        item = signed(root/"submitted.json")
        check(signed(root/"audit.json")["source"] == sha(root/"submitted.json"), "Changed sources")
        batch = [get(home/"room/dev"/version/(k+"-visible.npz"), r["visible"], "first")
                 for k, r in item["records"].items()]
        result[version] = np.concatenate(batch)
    pilot = home/"erasure/tworoom/control/pilot1"
    item = signed(pilot/"plans/s0-visible.json")
    check(signed(pilot/"audit-0.json")["plans"]["visible"] == sha(pilot/"plans/s0-visible.json"),
          "Changed wiring test")
    result["pilot"] = get(pilot/"arrays/s0-visible.npz", item["arrays"], "first_request")
    return result


if __name__ == "__main__":
    for version, u in requests().items():
        for stride in (1, 5):
            print(version, stride, diagnostic(u, stride))
