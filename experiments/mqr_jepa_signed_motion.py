"""Evaluate signed visual motion coordinates on the old measured PushT trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_arrival_memory as prior
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import arrival_memory as memory, signed_motion as signed

PROTOCOL = ROOT/"analysis/mqr_jepa_signed_motion_protocol.md"
OUTPUT = frames.OUT/"signed_motion.json"
CACHE = enc.HOME/"cache/pusht-signed-motion"
RATES = dict(main=.01, weak=.001, strong=.1, random_sign=.01)
METHODS = ("zero", *RATES, "online", "reverse", "mismatch")


def versions() -> dict:
    paths = (Path(__file__), PROTOCOL, Path(signed.__file__), Path(memory.__file__), enc.OUTPUT, prior.OUTPUT,
             ROOT/"analysis/mqr_jepa_intact_guarded.py")
    return {p.name: e1.sha256_file(p) for p in paths}


def fit_state(fits: dict) -> dict:
    return {k: dict(n=f.count, bytes=8*(1+f.gram.numel()+f.rhs.numel()), gram=digest(f.gram.cpu().numpy()),
                    rhs=digest(f.rhs.cpu().numpy()), coefficients=f.coefficients().tolist())
            for k, f in fits.items()}


def predict(fits: dict, data: dict, displacement: torch.Tensor) -> torch.Tensor:
    """Only a prior-episode-batch linear map and the matching first-solve observation are available."""
    zero = displacement.new_zeros(len(displacement), 2)
    values = {"zero": zero}
    for name, obj in fits.items():
        values[name] = displacement@obj.coefficients() if obj.count else zero
    rows = data["second"]
    for mode in METHODS[-3:]:
        pred = values["main"].clone()
        if fits["main"].count and rows.any():
            pred[rows] = signed.secant(fits["main"].coefficients(), data["evidence"], data["u"],
                                       displacement[rows], mode)
        values[mode] = pred
    return torch.stack([values[k] for k in METHODS], dim=1)


def cell(key, meta, data, fits) -> tuple[dict, dict]:
    folder = frames.DEV/frames.PANELS[meta["panel"]][0]
    ref = read(folder/f"{key}-identity.json")
    sent = executed(ref)
    stats = np.array(meta["scaler"])
    commands = inverse_transform(data["commands"], stats).reshape(-1, 5, 5, 2)
    reached, _ = prior.masks(np.array(ref["trace"]["live_steps"]), data["plan"], data["slots"])
    n = len(ref["starts"])
    check(n == 100 and np.array_equal(reached, data["valid"]), "Different measurement masks")
    # A training target is never a planned-but-unissued command.
    i, k = np.where(reached)
    t = 25*data["plan"][i]+5*k
    actual = sent[t[:, None]+np.arange(5), data["slots"][i, None]]
    check(np.array_equal(commands[i, k], actual), "Unissued command")
    z, y, p, u, valid, slots = (torch.as_tensor(x, device="cuda:0") for x in
                               (data["start"], data["observed"], data["path"], commands,
                                reached, data["slots"]))
    row, a, b, dz, target = signed.displacements(z, y, u, valid)
    trajectory = torch.cat((z[:, None], p), dim=1).double()
    imagined = trajectory[row, b]-trajectory[row, a]
    second = row >= n
    s = slots[row[second]]
    check(valid[s, -1].all(), "Incomplete prior transition")
    evidence = dict(second=second, evidence=z[row[second]].double()-z[s].double(),
                    u=u[s].double().sum((1, 2)))
    estimates = {k: predict(fits, evidence, displacement)
                 for k, displacement in (("observed", dz), ("predicted", imagined))}
    signs = signed.balanced_signs(n, meta["draw"]+57151, z.device)
    records = dict(row=row, slot=slots[row], left=a, right=b, second=second, target=target,
                   orientation=signs[slots[row]], **estimates)
    report = dict(panel=meta["panel"], weight=meta["weight"], draw=meta["draw"],
                  pairs=len(row), cold=not bool(fits["main"].count))
    if meta["panel"] == "source":
        for name, f in fits.items():
            f.observe(dz, target*records["orientation"][:, None] if name == "random_sign" else target)
        report["state"] = fit_state(fits)
    return {k: v.cpu().numpy() for k, v in records.items()}, report


def score(measured: np.ndarray, x: np.ndarray) -> dict:
    n = np.linalg.norm(x, axis=2)
    v = np.linalg.norm(measured, axis=1)[:, None]
    truth = measured[:, None]
    dot = (x*truth).sum(2)
    cosine = np.divide(dot, n*v, out=np.zeros_like(n), where=n*v > 0)
    mse = np.square(x-truth).mean((0, 2))
    fields = dict(relative=mse/mse[0], mse=mse, cosine=cosine.mean(0),
                  rms_ratio=np.sqrt((n*n).sum(0)/(v*v).sum()))
    return {k: dict(zip(METHODS, a.tolist(), strict=True)) for k, a in fields.items()}


def pool(items: list[dict]) -> dict:
    table = {k: np.concatenate([v[k] for v in items]) for k in items[0]}
    a, b = table["left"], table["right"]
    end = (b == 5) & (a == 0)
    later = table["second"]
    masks = dict(all=np.ones(len(a), dtype=bool), block=b-a == 1, full=end, first_full=end & ~later,
                 second=later, second_full=end & later, second_block=(b-a == 1) & later)
    results = {}
    for name, mask in masks.items():
        results[name] = dict(n=int(mask.sum()))
        for view in ("observed", "predicted"):
            results[name][view] = score(table["target"][mask], table[view][mask])
    return results


def aggregate(tables: dict) -> dict:
    summary = {}
    for group, wt in tables.items():
        scores = {}
        for mask in wt["0"]:
            item = dict(n=sum(row[mask]["n"] for row in wt.values()))
            for v in ("observed", "predicted"):
                item[v] = {s: {m: float(np.mean([x[mask][v][s][m] for x in wt.values()]))
                               for m in METHODS} for s in wt["0"][mask][v]}
            scores[mask] = item
        summary[group] = dict(weights=wt, macro=scores)
    passes = {}
    for k in ("validation", "replication"):
        error = summary[k]["macro"]["all"]["observed"]["relative"]
        passes[k] = error["main"] < min(error["zero"], error["random_sign"])
    return dict(panels=summary, checks=passes, fork=all(passes.values()))


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    p, provenance = prior.inputs()
    check(provenance == read(prior.OUTPUT)["inputs"], "Different input records")
    setup = versions()
    CACHE.mkdir(parents=True, exist_ok=True)
    reports, heads, scores = {}, {}, {k: {} for k in frames.PANELS}
    for w in TRAIN:
        fits = {name: memory.CommandFit(ridge) for name, ridge in RATES.items()}
        for label in frames.PANELS:
            items = []
            for key, meta in sorted(p.items(), key=lambda r: r[1]["draw"]):
                if meta["weight"] != w or meta["panel"] != label:
                    continue
                arrays, info = cell(key, meta, enc.load(key, meta), fits)
                hashes = {k: digest(v) for k, v in arrays.items()}
                file = CACHE/(key+".npz")
                if verify or file.exists():
                    with np.load(file, allow_pickle=False) as f:
                        check({k: digest(f[k]) for k in f.files} == hashes, "Changed signed evidence")
                else:
                    with file.open("xb") as f:
                        np.savez_compressed(f, **arrays)
                reports[key] = dict(hashes=hashes, **info)
                items.append(arrays)
                print("Signed", key, len(arrays["row"]), flush=True)
            if label == "source":
                heads[str(w)] = fit_state(fits)
            check(len(items) == 6 and heads[str(w)] == fit_state(fits), "Changed fit after support")
            scores[label][str(w)] = pool(items)
    check(len(reports) == 54 and setup == versions(), "Incomplete panel")
    result = dict(scope="development_signed_displacements", gpu=gpu, code=setup, heads=heads,
                  methods=list(METHODS), records=reports, **aggregate(scores))
    frames.save(OUTPUT, result, verify)
    print("Checked signed", len(reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify)
