"""Rebuild source decoders, calibrated prefixes and motion retrieval using NumPy."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_arrival_content as reference
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_motion_channel as study

OUTPUT = study.frames.OUT/"motion_channel_checked.json"
ARMS = ("frozen", "joint_ring", "channel_ring", "channel_raw", "minimum", "preserve", "half", "opposite",
        "swap", "sum", "fifo", "scale", "no_feedback", "random_sign")


def signed(inputs: dict, weight: int, source: dict) -> tuple[np.ndarray, dict, dict]:
    """All valid within-solve endpoint pairs, recovered without the torch pair builder."""
    features, target, mismatch = [], [], []
    reg = study.signed.regression
    for key, meta in sorted(inputs.items()):
        if meta["weight"] != weight or meta["panel"] != "source":
            continue
        data = study.enc.load(key, meta)
        slots, act = study.signed.before(key, data, meta)
        z = np.concatenate([data["start"][:, None], data["observed"]], 1).astype(float)
        a = np.pad(act.astype(float).reshape(len(z), 5, 5, 2).sum(2).cumsum(1), ((0, 0), (1, 0), (0, 0)))
        with np.load(reg.CACHE/(key+".npz"), allow_pickle=False) as f:
            arrays = {k: f[k] for k in ("orientation", "slot", "target", "left", "right", "row")}
        check(all(digest(v) == source["records"][key]["hashes"][k] for k, v in arrays.items()),
              "Signed reference differs")
        row, l, r = (arrays[k] for k in ("row", "left", "right"))
        pairs = {(i, j, k) for i, valid in enumerate(data["valid"])
                 for k in range(1, int(valid.sum())+1) for j in range(k)}
        check(len(pairs) == len(row) and pairs == set(zip(row, l, r, strict=True)), "Wrong support pairs")
        x, y = z[row, r]-z[row, l], a[row, r]-a[row, l]
        check(np.array_equal(y, arrays["target"]), "Changed command sum")
        features.append(x)
        target.append(y)
        mismatch.append(y*arrays["orientation"][:, None])
    x, y, alt = map(np.concatenate, (features, target, mismatch))
    gram = x.T@x
    system = gram+.01*np.diag(gram.diagonal())
    w = np.linalg.solve(system, x.T@y)
    wrong = np.linalg.solve(system, x.T@alt)
    lifts = {m: np.linalg.lstsq(x@mapping, x, rcond=None)[0] for m, mapping in
             (("covariance", w), ("random_sign", wrong))}
    lifts["euclidean"] = np.linalg.lstsq(w, np.eye(len(w)), rcond=None)[0]
    return w, dict(random_sign=wrong, covariance=w, euclidean=w), lifts


def estimate(data: dict, physical: np.ndarray, coeff: dict, decoders: dict, lifts: dict) -> np.ndarray:
    slots = data["slots"][100:]
    first = tuple(data[k][slots].astype(float) for k in ("start", "path", "commands"))
    z, p, a = [data[k][100:].astype(float) for k in ("start", "path", "commands")]
    proposals = []
    for k in range(1, 6):
        command = physical[:, :5*k].astype(float).sum(1)
        head = {m: reference.reference(m, coeff, first, z, p[:, :k], a[:, :k])
                for m in ("frozen", "joint_ring", "joint_swap", "joint_sum", "joint_scale",
                          "joint_fifo", "joint_no_feedback")}
        raw = head["frozen"]
        def apply(base, target=command, gain=1., mode="covariance"):
            return base+gain*(target-(base-z)@decoders[mode])@lifts[mode]
        joint = head["joint_ring"]
        old = (raw-z)@decoders["covariance"]
        new = [raw, joint, apply(joint), apply(raw), apply(joint, mode="euclidean"),
               apply(joint, old), apply(joint, gain=.5), apply(joint, gain=-1.),
               *(apply(head["joint_"+m]) for m in ("swap", "sum", "fifo", "scale", "no_feedback")),
               apply(joint, mode="random_sign")]
        proposals.append(np.stack(new, 1))
    return np.stack(proposals, 1)


def times(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    d = np.square(x[:, :, :, None]-y[:, None, None]).mean(-1)
    ties = d == d.min(-1, keepdims=True)
    votes = (ties*np.eye(6)[None, 1:, None]).sum(-1)/ties.sum(-1)
    return votes.mean(1)


def cell(key: str, meta: dict, row: dict, source: dict, decoders: dict, lifts: dict) -> tuple[dict, dict]:
    data = study.enc.load(key, meta)
    slots, act = study.signed.before(key, data, meta)
    coeff = source["weights"][str(meta["weight"])]["frozen"]["fits"]
    predicted = estimate(data, act[100:], coeff, decoders, lifts)
    with np.load(study.CACHE/(key+".npz"), allow_pickle=False) as f:
        saved = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in saved.items()} == row["arrays"], "Changed predictions")
    z = saved["forecast"].astype(float)
    delta = float(np.max(np.abs(predicted-z)))
    check(delta < 1.e-5, "Numerical predictions differ")
    ref = read(study.frames.DEV/study.frames.PANELS[meta["panel"]][0]/f"{key}-identity.json")
    steps = np.asarray(ref["trace"]["live_steps"])[slots]
    active = steps[:, None] > np.arange(30, 50, 5)
    complete = steps == 50
    with np.load(study.metric.CACHE/(key+".npz"), allow_pickle=False) as f:
        old = {k: f[k] for k in ("action", "k", "plan", "index", "live")}
    check(all(digest(x) == source["panels"][key]["arrays"][k] for k, x in old.items()), "Original actors")
    active_old = (old["plan"] == 1) & old["live"] & (old["k"] < 5)
    i, j = old["index"][active_old]-100, old["k"][active_old]-1
    check(np.array_equal(saved["target"][i, j], old["action"][active_old, -1])
          and len(i) == active.sum() and active[i, j].all(), "Wrong actor target")
    actual = np.concatenate([data["start"][100:, None], data["observed"][100:]], 1).astype(float)
    start = actual[complete, :1]
    x = z[complete]-start[:, :, None]
    y = actual[complete]-start
    w = decoders["covariance"]
    a, b = x@w, y@w
    lift = np.asarray(row["map"])
    # Use original numerical decoder to avoid changing near-ties between repeated frames.
    decoder = np.asarray(row["w"])
    check(np.max(np.abs(a-x@decoder)) < 1.e-10, "Different decoded coordinate")
    a, b = x@decoder, y@decoder
    target = act[100:].reshape(len(slots), 5, 5, 2).astype(float).sum(2).cumsum(1)
    err = float(np.max(np.abs(a[:, :, 2]-target[complete])))
    check(err < 1.e-5, "Inconsistent protected coordinate")
    scores = dict(action=np.square(saved["action"][active].astype(float)-saved["target"][active, None]).mean(-1),
                  endpoint=np.square(z[complete, -1]-actual[complete, -1, None]).mean(-1),
                  temporal=times(z[complete], actual[complete]), residual=times(x-a@lift, y-b@lift),
                  motor=times(a, b))
    for name, group in scores.items():
        check(np.allclose(saved["metric_"+name].mean(0), group.mean(0), rtol=1.e-12, atol=1.e-13),
              "Unverified score "+name)
    return dict(latent_error=delta, channel_error=err, actionable=int(active.sum()), full=int(complete.sum())), scores


def audit() -> dict:
    result = read(study.OUTPUT)
    check(result["code"] == study.versions() and result["methods"] == list(ARMS), "Changed versions")
    source = read(study.metric.OUTPUT)
    signed_history = read(study.signed.regression.OUTPUT)
    inputs = study.prior.inputs()[0]
    records, errors = {}, {}
    for w in TRAIN:
        _, maps, lifts = signed(inputs, w, signed_history)
        base = result["channels"][str(w)]
        errors[str(w)] = max(float(np.abs(v-base[m][k]).max()) for k, obj in (("w", maps), ("lift", lifts))
                             for m, v in obj.items())
        check(errors[str(w)] < 1.e-9, "Different motion lift")
        for group in study.motion.PANELS:
            rows = []
            for key, meta in sorted(inputs.items()):
                if meta["weight"] == w and meta["panel"] == group:
                    record = dict(result["records"][key], map=base["covariance"]["lift"], w=base["covariance"]["w"])
                    records[key], scores = cell(key, meta, record, source, maps, lifts)
                    rows.append(scores)
            check(len(rows) == 6, "Missing rows")
            previous = result["panels"][group]["weights"][str(w)]
            for name in rows[0]:
                values = np.concatenate([row[name] for row in rows])
                check(previous["counts"][name] == len(values)*(5 if name == "temporal" else 1)
                      and np.allclose(values.mean(0), [previous["scores"][name][m] for m in ARMS],
                                      rtol=1.e-12, atol=1.e-12), "Aggregate mismatch")
    passed = []
    for label in study.motion.PANELS:
        group = result["panels"][label]
        for name in ("action", "temporal", "endpoint", "residual", "motor"):
            macro = {arm: float(np.mean([group["weights"][str(w)]["scores"][name][arm] for w in TRAIN]))
                     for arm in ARMS}
            check(macro == group["macro"][name], "Macro mismatch")
            if name in ("action", "temporal", "endpoint"):
                passed.append(macro["channel_ring"] >= macro["frozen"] if name == "temporal"
                              else macro["channel_ring"] < macro["frozen"])
                check(passed[-1] == group["passed"][name], "Incorrect screening result")
    check(all(passed) == result["fork"] and set(records) == set(result["records"]), "Gate differs")
    return dict(parent=study.e1.sha256_file(study.OUTPUT), code=study.e1.sha256_file(Path(__file__)),
                errors=errors, records=records, fork=all(passed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    result = audit()
    study.frames.save(OUTPUT, result, parser.parse_args().verify)
    print("Checked signed motion channel", len(result["records"]))
