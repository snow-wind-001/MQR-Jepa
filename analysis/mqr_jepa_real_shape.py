"""Rebuild the UR5 shape controls by explicit rotation matrices and augmented least squares."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_real_shape as proposed
from experiments import mqr_jepa_real_signed as plans

OUTPUT = plans.BASE/"shape_results.json"
METHODS = ("ring", "swap", "sum", "ema", "last", "no_history", "fifo", "history_only", "sequence")


def saved(key: str, expected: dict) -> dict:
    with np.load(proposed.CACHE/(key+".npz"), allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in arrays.items()} == expected, "Altered shape plans")
    return arrays


def ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Augment the design with the column-dependent square root penalty."""
    extra = np.diag(.1*np.linalg.norm(x, axis=0))
    b = np.vstack((y, np.zeros((extra.shape[0], y.shape[1]))))
    return np.linalg.lstsq(np.vstack((x, extra)), b, rcond=None)[0]


def design(x: np.ndarray, past: np.ndarray, mean: np.ndarray, scale: float) -> dict:
    one = np.ones((len(x), 1))
    base = np.column_stack((one, mean))
    last = np.column_stack((base, past[:, 4]))
    old = past.reshape(len(x), 10)
    rows = dict(sequence=np.column_stack((one, x, old)), history_only=np.column_stack((one, old)),
                fifo=np.column_stack((base, old)), last=last, no_history=base)
    r = past[:, :4]/(np.sqrt(8.)*scale)
    theta = np.arctan(np.linalg.norm(r, axis=2))
    unit = r/np.maximum(1.e-30, np.linalg.norm(r, axis=2, keepdims=True))
    v = unit*np.sin(theta)[..., None]
    rows["ema"] = np.column_stack((last, (v*np.array([.125,.25,.5,1.])[None,:,None]).sum(1)))
    rows["sum"] = np.column_stack((last, v.sum(1)))
    mat = np.broadcast_to(np.eye(3), (len(x), 4, 3, 3)).copy()
    cosine = np.cos(theta)
    mat[:, :, :2, :2] += (cosine-1)[..., None, None]*unit[..., :, None]*unit[..., None, :]
    mat[:, :, :2, 2] = v
    mat[:, :, 2, :2] = -v
    mat[:, :, 2, 2] = cosine
    for key, (i,j) in (("ring", (2,1)), ("swap", (1,2))):
        rotation = mat[:, 3]@mat[:, i]@mat[:, j]@mat[:, 0]
        check(np.max(np.abs(rotation@rotation.transpose(0,2,1)-np.eye(3))) < 1.e-12, "Nonrotation")
        rows[key] = np.column_stack((last, rotation[:, :, 2]))
    return rows


def normalize(a: np.ndarray) -> np.ndarray:
    return a-a.sum(1, keepdims=True)/25.


def rebuild(src: dict, label: str, log: dict, signed: dict) -> tuple[dict, np.ndarray, float, float]:
    """Check the support histories against the previous window, without using the query split."""
    records = {tuple(pair): k for k, pair in enumerate(src["starts"])}
    lookup = [(records[e,t], records[e,t-25]) for e,t in records if t >= 25]
    ix, prev = np.array(lookup).T
    check(len(records) == 558 and len(ix) == 478 and set(src["starts"][:,0]) == set(range(80)),
          "Different shape regression support")
    y = src["raw"][:, :25]
    x = src["z"][:, 5].astype(float)-src["z"][:, 0]
    endpoint = ols(x, y.sum(1))
    delta = np.max(np.abs(endpoint-proposed.audit.verified(label+"-fit", signed["fit"])["measured"]))
    scale = float(np.linalg.norm(src["statistics"][1])/np.sqrt(2.))
    rows = design(x[ix], y[prev,20:], y[ix].mean(1), scale)
    stored = saved(label+"-fit", log["fit"])
    check(set(rows) == set(stored) == set(METHODS), "Wrong shape methods")
    weights = {}
    for name, z in rows.items():
        commands = y[ix] if name == "sequence" else normalize(y[ix])
        w = ols(z, commands.reshape(len(ix), -1))
        delta = max(delta, np.max(np.abs(w-stored[name])))
        weights[name] = w
    check(delta < 1.e-9, f"Different shape head {delta}")
    return weights, endpoint, scale, float(delta)


def reconstruct(live: dict, log: dict, label: str, signed: dict, weights: dict,
                endpoint: np.ndarray, scale: float, stats: np.ndarray) -> tuple[dict, float, float]:
    issued = saved(label, log)
    base = proposed.audit.verified(label, signed)
    check(np.array_equal(issued.pop("ids"), live["ids"]) and np.array_equal(base["ids"], live["ids"]),
          "Unpaired past use")
    direct = inverse_transform(base["nominal"], stats).astype(float)
    tail = base["physical"][plans.METHODS.index("measured")].astype(float)
    x = live["goal"].astype(float)-live["start"]
    past = live["previous"]*stats[1]+stats[0]
    d = x@endpoint
    vel = d/25.
    rows = design(x, past, vel, scale)
    uniform = np.repeat(vel[:,None], 25, 1)
    momentum = np.repeat(past[:, -1:], 25, 1)-uniform
    result = dict(direct=direct, tail=tail, zero=direct*0., uniform=uniform, actor_shape=uniform+normalize(direct),
                  repeat_last=momentum+uniform, decay=uniform+normalize(momentum*np.exp(-np.arange(25)/5.)[None,:,None]),
                  linear=uniform+np.linspace(1., -1., 25)[None,:,None]*momentum)
    for name in (*METHODS, "swap_test"):
        w = weights["ring" if name == "swap_test" else name]
        proposal = (rows["swap" if name == "swap_test" else name]@w).reshape(-1,25,2)
        result[name] = proposal if name == "sequence" else uniform+normalize(proposal)
    check(set(result) == set(issued), "Missing shape treatment")
    magnitude = max(np.max(np.abs(a-issued[k])) for k,a in result.items())
    end_error = max(np.max(np.abs(a.sum(1)-d)) for k,a in issued.items()
                    if k not in ("direct", "zero", "repeat_last", "sequence", "tail"))
    check(magnitude < 1.e-10 and end_error < 1.e-10, "Temporal projection or reconstruction failed")
    return issued, float(magnitude), float(end_error)


def score(group: str, ids: np.ndarray, issued: dict, source: dict) -> dict:
    """Use future commands solely to score completed plans, never as regression inputs."""
    lo, hi = plans.REGIMES[group]
    mask = (source["starts"][:, 0] >= lo) & (source["starts"][:, 0] < hi)
    check(np.array_equal(ids, source["starts"][mask]), "Wrong scoring group")
    truth = source["raw"][mask, 25:]
    previous = source["raw"][mask,24]
    def means(x):
        return [float(np.mean(x[ids[:,0] == k])) for k in range(lo,hi)]
    methods = {}
    for name, a in {**issued, "operator": truth}.items():
        sq = np.square(a-truth)
        step = sq.mean((1,2))
        shape = np.square(normalize(a)-normalize(truth)).mean((1,2))
        total = np.square(a.sum(1)-truth.sum(1)).mean(1)
        check(np.max(np.abs(step-shape-total/625.)) < 1.e-14, "Motion decomposition")
        dot = (a*truth).sum(2)
        cos = dot/np.maximum(np.linalg.norm(a, axis=2)*np.linalg.norm(truth, axis=2), 1.e-18)
        methods[name] = dict(step=means(step), shape=means(shape), total=means(total), first=means(sq[:,0]),
                             first5=means(sq[:,:5]), direction=means(cos),
                             roughness=means(np.diff(a,axis=1)**2), jump=means((a[:,0]-previous)**2),
                             peak=means(np.linalg.norm(a, axis=2).max(1)), maximum=float(np.linalg.norm(a,axis=2).max()))
    return dict(episodes=list(range(lo,hi)), windows=len(ids), methods=methods)


def summarize(records: list[dict]) -> dict:
    ids = records[0]["episodes"]
    check(all(s["episodes"] == ids and s["windows"] == records[0]["windows"] for s in records),
          "Different paired windows")
    fields = records[0]["methods"]
    pooled = {m:{k: np.mean([r["methods"][m][k] for r in records], 0) for k in v if k != "maximum"}
              for m,v in fields.items()}
    indices = np.random.default_rng(46273).integers(len(ids), size=(10000, len(ids)))
    report = {}
    for m, metrics in pooled.items():
        ratio, gain = {}, {}
        for k in ("step","shape","total","first","first5"):
            zero = pooled["zero"][k]
            ratio[k] = float(metrics[k].mean()/zero.mean())
            if k in ("step","first5"):
                diff = metrics[k]-pooled["ring"][k]
                ci = (diff[indices].mean(1)/zero[indices].mean(1))
                gain[k] = dict(ring_lower=int((diff > 0.).sum()), ring_higher=int((diff < 0.).sum()),
                               ci=np.quantile(ci,[.025,.975]).tolist(), mean=float(diff.mean()/zero.mean()))
        report[m] = dict(mean={k: float(v.mean()) for k,v in metrics.items()}, ratio=ratio,
                         gain=gain, maximum=max(r["methods"][m]["maximum"] for r in records))
    return dict(episodes=ids, windows=records[0]["windows"], methods=report)


def run(verify: bool) -> None:
    record = read(proposed.OUTPUT)
    base = proposed.inputs(record["gpu"])
    check(record["code"] == proposed.sources() and record["support"] == 478 and
          set(record["cells"]) == set(base), "Changed shape experiment")
    ref = plans.reference_data()
    results, errors = {}, {}
    for w in TRAIN:
        for view in plans.real.assets.VIEWS:
            label = f"{view}-s{w}"
            src, live = plans.evidence(record["gpu"], view, w, ref)
            current = record["cells"][label]
            heads, endpoint, scale, delta = rebuild(src, label, current, base[label])
            results[label], errors[label] = {}, dict(heads=delta)
            for group, obs in live.items():
                issued, peak, limit = reconstruct(obs, current["groups"][group], label+"-"+group,
                                                  base[label]["proposals"][group], heads, endpoint,
                                                  scale, src["statistics"])
                errors[label][group] = dict(commands=peak, endpoint=limit)
                truth = ref["validation" if group == "validation" else "test"]
                results[label][group] = score(group, obs["ids"], issued, truth)
            print("Rebuilt UR5 commands", label, flush=True)
    table = {}
    for name in ("both", *plans.real.assets.VIEWS, *(f"s{s}" for s in TRAIN)):
        cells = [v for k,v in results.items() if name=="both" or k.startswith(name+"-s") or k.endswith("-"+name)]
        table[name] = {g: summarize([v[g] for v in cells]) for g in plans.REGIMES}
    report = dict(scope="offline_goal_conditioned_command_shape", code=e1.sha256_file(Path(__file__)),
                  parent=e1.sha256_file(proposed.OUTPUT), errors=errors, summary=table, groups=results)
    plans.frames.save(OUTPUT, report, verify)
    print("Verified UR5 motion decomposition", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
