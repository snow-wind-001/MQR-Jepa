"""Independent orientation and command reconstruction followed by original-physics replay."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_late_control as late
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from experiments import mqr_jepa_signed_control as plans

OUTPUT = frames.OUT/"signed_control.json"


def keys(z, path, commanded) -> dict:
    """Reconstruct the augmented rotations using their projections onto unit axes."""
    steps = np.diff(np.concatenate((z[:, None], path), 1).astype(np.float64), axis=1)
    x = np.concatenate((steps/np.sqrt(steps.shape[2]), commanded.astype(float)/np.sqrt(commanded.shape[2])), 2)
    lens = np.linalg.norm(x, axis=2, keepdims=True)
    result = dict(fifo=x.reshape(len(x), -1), endpoint=x.sum(1), sum=(x/np.hypot(1., lens)).sum(1))
    for mode, order in (("ring", (0, 1, 2, 3, 4)), ("swap", (0, 2, 1, 3, 4))):
        h = np.zeros_like(x[:, 0])
        s = np.ones_like(h[:, :1])
        for i in order:
            direction = x[:, i]/np.maximum(lens[:, i], 1.e-24)
            angle = np.arctan(lens[:, i])
            c, a = np.cos(angle), np.sin(angle)
            t = (h*direction).sum(1, keepdims=True)
            h, s = h+(t*(c-1)+s*a)*direction, c*s-a*t
        check(np.max(np.abs((h*h).sum(1)+s[:, 0]**2-1)) < 1.e-12, "Nonorthogonal write")
        result[mode] = h
    return {**result, "visual": result["ring"][:, :z.shape[1]], "command": result["ring"][:, z.shape[1]:]}


def reconstruct(key, meta, info, conf, heads) -> dict:
    data = enc.load(key, meta)
    table = plans.load(key, info["arrays"])
    slots, physical = plans.before(key, data, meta)
    mapping = {k: np.asarray(v["coefficients"]) for k, v in heads.items()}
    z, path, u = (data[k] for k in ("start", "path", "commands"))
    old = keys(z[slots], path[slots], u[slots])
    new = keys(z[100:], path[100:], u[100:])
    scores = {}
    for m in old:
        x, y = old[m], new[m]
        scores[m] = 2*(x*y).sum(1, keepdims=True)/np.maximum((x*x+y*y).sum(1, keepdims=True), 1.e-24)
    mat = np.hstack([scores[m] for m in plans.ctl.MEMORIES])
    err = float(np.abs(mat-table["scores"]).max())
    check(err < 3.e-5, "Signed key reconstruction failed")
    h = z[100:].astype(float)-z[slots]
    query = data["goal"][100:].astype(float)-z[100:]
    a = physical[slots].astype(float).sum(1)
    nominal = physical[100:].astype(float)
    c = nominal.sum(1)
    bound = np.sqrt(np.mean(np.square(meta["scaler"][1])))
    raw, corrected = [], []
    for name in plans.ARMS:
        cfg = conf[name]
        mode = cfg["mode"]
        w = mapping[cfg["mapping"]]
        residual = a-h@w
        base = query@w-c
        if mode == "frozen":
            d = np.zeros_like(base)
        elif mode == "fixed":
            d = base
        elif mode == "secant":
            l2 = np.maximum(2*(h*h).sum(1, keepdims=True), 1.e-24)
            d = base+(h*query).sum(1, keepdims=True)/l2*residual
        elif mode == "first":
            d = (data["goal"][100:].astype(float)-z[slots])@w-a-c
        elif mode == "predicted":
            d = (data["goal"][100:].astype(float)-path[100:, -1])@w
        else:
            if mode == "wrong_history":
                residual = a-np.roll(h, h.shape[1]//2, axis=1)@w
            elif mode == "rotate_history":
                residual = residual[:, ::-1]*np.array([-1., 1.])
            elif mode == "reverse_history":
                residual *= -1
            d = base+scores.get(mode, scores["ring"])*residual/2
            if mode == "opposite":
                d = -d
        d = cfg["gain"]*d
        raw.append(d)
        k = cfg["tail"]
        delta = d/np.maximum(k, np.linalg.norm(d, axis=1, keepdims=True)/bound)
        proposal = nominal.copy()
        proposal[:, -k:] += delta[:, None]
        corrected.append(proposal)
    diff = float(np.abs(np.asarray(raw)-table["requested"]).max())
    issued = float(np.abs(np.asarray(corrected)-table["physical"]).max())
    check(issued < 1.e-5 and diff < 1.e-4, "Signed correction disagrees with independent implementation")
    return dict(similarity_error=err, requested_error=diff, command_error=issued)


def run(workers: int, verify: bool) -> None:
    archive = read(plans.OUTPUT)
    fit = read(plans.regression.OUTPUT)
    inputs, _ = plans.regression.prior.inputs()
    check(archive["code"] == plans.versions() and fit["code"] == plans.regression.versions(),
          "Different signed readout")
    cfg = archive["configuration"]
    audit = {k: reconstruct(k, inputs[k], item, cfg, fit["heads"][str(item["weight"])])
             for k, item in archive["panels"].items()}
    earliest = {m: 51 if m == "frozen" else 51-cfg[m]["tail"] for m in plans.ARMS}
    result = late.replay(plans, earliest, ("frozen", "ring", "fixed"), workers)
    result.update(audit=audit, code=plans.e1.sha256_file(Path(__file__)),
                  runner=plans.e1.sha256_file(Path(late.__file__)), parent=plans.e1.sha256_file(plans.OUTPUT))
    frames.save(OUTPUT, result, verify)
    print("Checked signed control", len(result["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.workers, args.verify)
