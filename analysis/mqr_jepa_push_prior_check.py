"""Independent closed-form check of saved PushT proposal mappings and command units."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.fft import dct

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_push_stream as stream


def basis(mode: str, p: np.ndarray) -> np.ndarray:
    """Obtain the synthesis matrix by transforming the identity independently."""
    if (p.shape != (25,) or not np.isfinite(p).all() or (p < 0).any() or p.mean() <= 0.
            or mode not in ("original", "orthogonal", "spectrum")):
        raise ValueError("Undefined spectrum")
    if mode == "original":
        return np.eye(25)
    matrix = dct(np.eye(25), axis=0, norm="ortho").T
    weight = np.sqrt(.1+.9*p/p.mean()) if mode == "spectrum" else np.ones(25)
    result = matrix * weight
    check(np.allclose(result.T @ result, np.diag(weight**2), atol=1.e-12, rtol=1.e-12)
          and abs((result**2).sum()-25.) < 1.e-10, "Changed energy or frequency scaling")
    return result


def inspect(x: dict, synthesis: np.ndarray, scale: np.ndarray) -> dict:
    """Replay in double precision, reporting FP32 synthesis and physical-unit differences."""
    stages = 1 + int(len(x["alive"]) > 25)
    diff, gap, count = 0., 0., 0
    for stage in range(stages):
        start = 25*stage
        active = np.flatnonzero(x["alive"][start])
        if not len(active):
            raise ValueError("Empty solve")
        u = x[f"{stage}_innovations"].reshape(-1, 25, 2)
        recorded = x[f"{stage}_command"].reshape(-1, 25, 2)
        command = np.einsum("ij,njk->nik", synthesis, u.astype(float))
        check(len(active) == len(recorded) == len(command)
              and np.allclose(command, recorded, atol=5.e-6, rtol=1.e-6), "Incorrect time synthesis")
        diff = max(diff, float(np.abs(command-recorded).max()))
        physical = command * scale[1] + scale[0]
        for t in range(min(25, len(x["alive"])-start)):
            live = x["alive"][start+t, active]
            if not live.any():
                continue
            got = x["sent"][start+t, active[live]]
            delta = np.abs((physical[live, t] - got) / scale[1])
            gap = max(gap, float(delta.max()))
            check(np.all(delta < 1.e-5), "Wrong physical action units")
        count += len(active)
    return dict(plans=count, normalized=diff, rescaled=gap)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("dev", "public", "stream"), required=True)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    many = args.part == "stream"
    root, cache = stream.paths(args.pilot) if many else stream.base.paths(args)
    review, record = signed(root/"audit.json"), signed(root/"submitted.json")
    spec = read(root/"design.json")
    check(review["submitted"] == sha(root/"submitted.json") and record["design"] == sha(root/"design.json"),
          "Incomplete reviewed group")
    rows = {}
    for name, item in record["records"].items():
        if many:
            path = root/"runs"/(name+".json")
            check(sha(path) == item, "Changed submitted arm")
            arm = signed(path)
            source, arrays, scales = arm["request"], arm["arrays"], spec["parent"]["scales"]
            matrix = basis(source["mode"], np.asarray(source["power"]))
        else:
            arrays, scales = item, spec["common"]["scales"]
            matrix = basis(name, np.asarray(spec["common"]["power"]))
        x = stream.archive.retrieve(cache/(name+".npz"), arrays)
        rows[name] = inspect(x, matrix, np.asarray(scales))
    stream.seal(root/"prior_check.json", dict(source=sha(root/"audit.json"), details=rows,
                script=sha(Path(__file__)), plans=sum(r["plans"] for r in rows.values()),
                peak=max(r["rescaled"] for r in rows.values())), args.verify)
    print("Verified solution units", args.part, len(rows))


if __name__ == "__main__":
    main()
