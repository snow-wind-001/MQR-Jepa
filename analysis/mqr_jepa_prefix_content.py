"""Verify complete equal-clock UR5 prefixes, independently replay rotations and score episodes."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import mqr_jepa_predictor_real_channels as channels
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_prefix_content as run

score, base, fit, e1 = run.score, run.base, run.fit, run.e1
OUT = run.OUT/"scores.json"
PARTS = ("validation", "legacy", "original")


def inventory() -> tuple[dict, dict, dict, dict]:
    expected, previous = score.inventory()
    old = read(score.OUT)
    src = read(run.OUT/"submitted.json")
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    check(read(run.OUT/"design.json") == run.design(gpu)
          and e1.sha256_file(run.OUT/"design.json") == src["design"]
          and old["submitted"] == e1.sha256_file(base.OUT)
          and all(e1.sha256_file(ROOT/k) == v for k,v in old["programs"].items())
          and set(src["panels"]) == set(previous) == set(old["panels"])
          and all(set(d) == set(run.GROUPS) for d in src["panels"].values()),
          "Missing intervention, source score or model")
    return expected, previous, old, src["panels"]


def parameters(weight: int) -> dict:
    name = f"{weight}-{base.PRIMARY}"
    meta = read(fit.clips.OUT/"fit"/(name+".json"))
    weights = fit.retrieve(fit.CACHE/(name+".npz"), meta["final"])
    return {k.removeprefix("head."): v.astype(float) for k,v in weights.items()}


def rotate(z: np.ndarray, u: np.ndarray, params: dict) -> np.ndarray:
    """Float64 reimplementation using complex products on directed adjacent pairs."""
    h = np.tile(params["initial"], (len(z), 1))
    rows = []
    for j in range(5):
        x = np.column_stack((z[:, j], 4.*u[:, j])).astype(float)
        angles = .5*np.tanh(x@params["encoder.weight"].T+params["encoder.bias"])
        for k, a in enumerate(np.hsplit(angles, 2)):
            ix = np.arange(k, h.shape[1], 2)
            right = (ix+1) % h.shape[1]
            y = (h[:, ix]+1j*h[:, right])*np.exp(1j*a)
            h[:, ix], h[:, right] = y.real, y.imag
        if j in (2, 4):
            rows.append(h.copy())
    return np.stack(rows, 1)


def positions(src: dict, support: dict, offset: int) -> np.ndarray:
    """Direct minimum over all 558 step-15 boundaries, plus independent replay of pairing."""
    n = len(src["starts"])
    rows = [int((19+149*k) % 558) for k in range(offset, offset+n)]
    bank = support["z"][:, 3].astype(float)
    matched = [np.square(bank-q).sum(1).argmin() for q in src["z"][:, 3]]
    return np.column_stack((rows, matched, channels.remap(src["starts"])))


def expect(src: dict, support: dict, idx: np.ndarray, name: str) -> tuple:
    """Rebuild interventions without the submitting tensor code."""
    out = []
    for field, width in (("z", 6), ("actions", 5)):
        x = src[field][:, :width].copy()
        bank = support[field][:, :3]
        if name == "reverse":
            x[:, :3] = x[:, [2, 1, 0]]
        elif name == "repeat":
            x[:, :3] = x[:, 4:5]
        elif name == "mean":
            x[:, :3] = np.add.reduce(bank.astype(float), axis=0)/len(bank)
        elif name == "other":
            x[:, :3] = x[idx[:, 2], :3]
        elif name == "nearest":
            x[:, :3] = bank[idx[:, 1]]
        elif name == "support" or name == ("support_images" if field == "z" else "support_actions"):
            x[:, :3] = bank[idx[:, 0]]
        else:
            check(name in ("own", "support_images", "support_actions"), "Unexpected condition")
        out.append(x)
    return tuple(out)


def check_panel(rows: dict, data: dict, support: dict, old: dict, params: dict, offset: int) -> dict:
    idx = positions(data, support, offset)
    check(np.array_equal(rows["positions"], idx) and np.array_equal(rows["ids"], data["starts"])
          and np.array_equal(rows["forecast_own"], old[base.PRIMARY]),
          "Wrong donors, starts or original prediction")
    required = {"positions", "ids"}
    worst = 0.
    for name in run.METHODS:
        required.update(k+"_"+name for k in ("z", "action", "state", "forecast"))
        z, u = expect(data, support, idx, name)
        check(np.array_equal(rows["z_"+name], z) and np.array_equal(rows["action_"+name], u)
              and np.array_equal(z[:, 3:], data["z"][:, 3:6])
              and np.array_equal(u[:, 3:], data["actions"][:, 3:5]), "Incorrect replacement "+name)
        state = rows["state_"+name]
        predicted = rotate(z, u, params)
        worst = max(worst, float(np.max(np.abs(state-predicted))))
        # Two common orthogonal writes must preserve the distance to the own state.
        dist = np.linalg.norm(state.astype(float)-rows["state_own"], axis=2)
        check(state.shape == (len(idx), 2, 28) and worst < 1.e-5
              and np.max(np.abs(np.linalg.norm(state.astype(float), axis=2)-np.sqrt(28.))) < 1.e-5
              and np.max(np.abs(dist[:, 0]-dist[:, 1])) < 1.e-5
              and rows["forecast_"+name].shape == (len(idx), 5, 192),
              "Unexpected rotation or forecast")
        for group, mask in base.regimes(data).items():
            k = group+"__"+name
            required.add(k)
            ref = old[group+"__"+base.PRIMARY]
            check(rows[k].shape == (int(mask.sum()), 5, 10)
                  and np.array_equal(rows[k][:, 0], ref[:, 0])
                  and (name != "own" or np.array_equal(rows[k], ref)), "Wrong action plan")
    check(set(rows) == required and all(np.isfinite(v).all() for v in rows.values()),
          "Incomplete or nonfinite equal-clock panel")
    return dict(error=worst, indices=idx.tolist(), source=digest(idx[:, 0]))


def measure(group: str, rows: dict, src: dict, support: dict, head, previous: dict) -> dict:
    lo, hi = base.signed.REGIMES[group]
    mask = (src["starts"][:, 0] >= lo) & (src["starts"][:, 0] < hi)
    ids = src["starts"][mask, 0]
    check(np.unique(ids).tolist() == previous["episodes"], "Comparison episodes changed")
    z = src["z"][mask].astype(float)
    u = src["raw"][mask, 25:]
    target = z[:, base.prior.TARGET]
    methods = {}
    for name in run.METHODS:
        h = rows["state_"+name][mask].astype(float)
        pred = rows["forecast_"+name][mask][:, score.IDX].astype(float)
        raw = inverse_transform(rows[group+"__"+name], src["statistics"]).astype(float)
        calibrated = head.predict(score.ridge.design(z[:, 5], u, pred))
        action_error = np.square(raw-u)
        m = dict(mse=np.square(pred-target).mean(2), calibrated=np.square(calibrated-target).mean(2),
                 state_change=np.linalg.norm(h-rows["state_own"][mask], axis=2),
                 prediction_change=np.square(pred-rows["forecast_own"][mask][:, score.IDX]).mean(2),
                 step=action_error.mean((1, 2)), tail=action_error[:, 5:].mean((1, 2)))
        if name in ("nearest", "support"):
            pos = rows["positions"][mask, int(name == "nearest")]
            m["seam"] = np.square(z[:, 3]-support["z"][pos, 3]).mean(1)
        methods[name] = {k: base.prior.by_episode(v, ids).tolist() for k,v in m.items()}
    own = methods["own"]
    for key, ext, metric in (("mse", "visual", "mse"), ("calibrated", "visual", "mse"),
                             ("step", "action", "step_mse"), ("tail", "action", "tail_mse")):
        k = "fit_"+base.PRIMARY if key == "calibrated" else base.PRIMARY
        check(np.allclose(own[key], previous[ext][k][metric], atol=1.e-11, rtol=0.),
              "Original scores not recovered "+key)
    return dict(episodes=np.unique(ids).tolist(), methods=methods, windows=len(z))


def aggregate(panels: list[dict], key: str) -> dict:
    groups = [x["groups"][key] for x in panels]
    ids = groups[0]["episodes"]
    check(len(groups) in (3, 6) and all(v["episodes"] == ids for v in groups),
          "Do not count cameras or weights as episodes")
    data = {}
    for name, row in groups[0]["methods"].items():
        data[name] = {k: np.mean([g["methods"][name][k] for g in groups], axis=0) for k in row}
    contrasts = {}
    for name, values in data.items():
        differences = {}
        for k in ("mse", "calibrated", "tail"):
            d = values[k]-data["own"][k]
            differences[k] = score.paired(d if d.ndim == 1 else d[:, -1])
        contrasts[name] = dict(mean={k: v.mean(0).tolist() for k,v in values.items()},
                               relative_to_own=differences)
    return dict(episodes=ids, windows=groups[0]["windows"], results=contrasts)


def audit(verify: bool) -> None:
    reference, receipts, historical, new = inventory()
    files = (run.OUT/"submitted.json", Path(__file__), Path(channels.__file__))
    code = {str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files}
    panels, checked = {}, {}
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    for view in base.VIEWS:
        for w in TRAIN:
            label = f"{view}-s{w}"
            data = base.load(gpu, view, w, reference)
            orig = {k: fit.retrieve(base.CACHE/f"{k}-{label}.npz", v["arrays"])
                    for k,v in receipts[label].items()}
            rows = {k: fit.retrieve(run.CACHE/f"{k}-{label}.npz", v) for k,v in new[label].items()}
            offset, panels[label] = 0, {}
            for k in run.GROUPS:
                panels[label][k] = check_panel(rows[k], data[k], data["support"], orig[k], parameters(w), offset)
                offset += len(data[k]["starts"])
            indices = np.concatenate([rows[k]["positions"][:, 0] for k in run.GROUPS])
            check(len(set(indices)) == offset == 351, "Reused support window")
            checked[label] = (data, orig, rows)
            print("Checked equal-clock histories", label, flush=True)
    for k in run.GROUPS:
        check(len({panel[k]["source"] for panel in panels.values()}) == 1, "Unpaired source windows")
    for label,(data, orig, rows) in checked.items():
        prev = historical["panels"][label]
        head, logs = score.learn(base.PRIMARY, data["support"], orig["support"])
        check(logs == prev["calibration"][base.PRIMARY], "Calibrated readout changed")
        groups = panels[label]["groups"] = {}
        for key in PARTS:
            split = "validation" if key == "validation" else "test"
            groups[key] = measure(key, rows[split], data[split], data["support"], head, prev["groups"][key])
    results = {}
    for scope in ("both", *base.VIEWS):
        panel = [v for k,v in panels.items() if scope == "both" or k.startswith(scope+"-")]
        results[scope] = {k: aggregate(panel, k) for k in PARTS}
    check(code == {str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files}, "Source changed")
    run.save(OUT, dict(code=code, panels=panels, summary=results), verify)
    print("Verified equal-clock histories", len(panels))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--verify", action="store_true")
    audit(arg.parse_args().verify)
