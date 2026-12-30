"""Rescore committed history forecasts against independently captured PushT measurements."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_motion_channel import times
from analysis.mqr_jepa_trajectory_guard import distances, reflect
from experiments import mqr_jepa_learned_history as run

OUTPUT = run.frames.OUT/"learned_history_checked.json"
METRICS = ("action", "endpoint", "motion", "temporal")


def labels(key: str, meta: dict, data: dict, fields: dict) -> tuple:
    """Use actor outputs measured by the earlier collector, independent of this study."""
    with np.load(run.prior.CACHE/(key+".npz"), allow_pickle=False) as f:
        old = {name: f[name] for name in f.files}
    check({k: digest(v) for k, v in old.items()} == fields, "New historical actor")
    i, t = old["index"], old["k"]-1
    row = read(run.frames.DEV/run.frames.PANELS[meta["panel"]][0]/(key+"-identity.json"))
    steps = np.asarray(row["trace"]["live_steps"])[data["slots"]]
    boundary = data["plan"][:, None]*25+np.arange(5, 26, 5)
    valid = steps[:, None] >= boundary
    active = steps[:, None] > boundary
    check(np.array_equal(valid, data["valid"]) and np.array_equal(active[i, t], old["live"])
          and valid[i, t].all() and len(i) == valid.sum() == len(np.unique(i*5+t))
          and np.array_equal(old["source"], data["sources"][i])
          and np.array_equal(old["forecast"][:, 0], data["path"][i, t]), "Different factual targets")
    y = np.zeros_like(data["commands"])
    y[i, t] = old["action"][:, -1]
    nominal = np.zeros_like(y)
    nominal[i, t] = old["action"][:, 0]
    return y[:, :4], nominal[:, :4], active[:, :4]


def evaluate(key: str, meta: dict, hashes: dict, labels_index: dict, names: tuple) -> tuple:
    data = run.enc.load(key, meta)
    arrays = run.load(key, hashes)
    target, nominal, active = labels(key, meta, data, labels_index)
    n = len(data["path"])
    pred, action = arrays["forecast"].astype(float), arrays["action"].astype(float)
    real, z = data["observed"].astype(float), data["start"].astype(float)
    check(pred.shape == (n, 5, len(names), 192) and action.shape == (n, 4, len(names), 10)
          and np.array_equal(pred[:, :, 0], data["path"]) and np.isfinite(action).all()
          and np.isfinite(pred).all(), "Malformed calibration")
    delta = float(np.abs(action[:, :, 0][active]-nominal[active]).max())
    check(delta < 1.e-4, "Frozen actor replay changed")
    for m in run.lh.ACTION_HEADS:
        check(np.array_equal(pred[:, :, names.index(m)], pred[:, :, 0]), "Action head changed forecasts")
    original = pred[:, :, 0]-z[:, None]
    proposal = pred[:, :, names.index("unprotected")]-z[:, None]
    main = pred[:, :, names.index("ring")]-z[:, None]
    projected, axes, columns, status = reflect(original, proposal, .5, 5)
    protection = float(np.abs(projected-main).max())
    check(protection < 2.e-6, "Distance protection does not match independent QR and SVD")
    d = distances(original)
    after = distances(main)
    mask = d > 1.e-8
    ratio = after[mask]/d[mask]
    check(np.all(after >= d*.5-3.e-6) and np.all(after <= d*1.5+3.e-6), "Distance limits not respected")
    def orthogonal_bound(x):
        return np.linalg.svd(x, compute_uv=False)[:, 0].max()
    norm = float(orthogonal_bound(columns))
    check(norm < .5+1.e-10 and orthogonal_bound(axes) < 1.+1.e-10, "Invalid operator")
    check(np.array_equal(pred[:100, :, names.index("ring")], pred[:100, :, names.index("erase_both")])
          and np.array_equal(pred[100:, :2, names.index("ring")], pred[100:, :2, names.index("swap_current")]),
          "Ablation changed an earlier output")
    if meta["panel"] == "source":
        groups = (("source_first", slice(100)), ("source_second", slice(100, None)))
    else:
        groups = ((meta["panel"], slice(100, None)),)
    results = {}
    for label, sl in groups:
        live = active[sl]
        valid = data["valid"][sl]
        err = np.square(action[sl]-target[sl, :, None]).mean(3)
        visual = np.square(pred[sl]-real[sl, :, None]).mean(3)
        seen = data["contact"][sl].cumsum(1)[:, :4] > 0
        complete = valid[:, 4]
        expected = np.concatenate((z[sl, None], real[sl]), axis=1)
        retrieval = times(pred[sl][complete], expected[complete])
        pairs = live[:, 1:] & live[:, :-1]
        u = np.diff(pred[sl, :4], axis=1)[pairs]
        v = np.diff(real[sl, :4], axis=1)[pairs]
        den = np.linalg.norm(u, axis=2)*np.linalg.norm(v, axis=1)[:, None]
        motion = np.divide(np.einsum("bmd,bd->bm", u, v), den,
                           out=np.zeros_like(den), where=den > 0.)
        values = dict(temporal=retrieval, action=err[live], motion=motion, visual=visual[valid],
                      endpoint=visual[complete, 4], contact=err[live & seen], free=err[live & ~seen])
        for j in range(5):
            values[f"z{j+1}"] = visual[valid[:, j], j]
            if j < 4:
                values[f"a{j+1}"] = err[live[:, j], j]
        results[label] = values
    return results, dict(actor=delta, min_ratio=float(ratio.min()), max_ratio=float(ratio.max()),
                         check_error=protection, effect=norm, clipped=int(status[:, :, 1].sum()),
                         directions=int(status[:, :, 0].size), degenerate=int(status[:, :, 0].sum()))


def pooled(tables: list, names: tuple) -> dict:
    result = {}
    for key in tables[0]:
        x = np.concatenate([t[key] for t in tables], axis=0)
        check(len(x) > 0 and x.shape[1] == len(names) and np.isfinite(x).all(), "Empty cohort")
        result[key] = dict(count=len(x), scores=dict(zip(names, x.mean(0).tolist(), strict=True)))
    return result


def verify() -> dict:
    record = read(run.OUTPUT)
    panels, inputs = run.prior.inputs()
    raw = read(run.prior.OUTPUT)
    check(record["parent"] == inputs == raw["inputs"] and record["code"] == run.versions()
          and record["arms"] == list(run.ARMS) and record["support"] == list(run.COMMON)
          and record["steps"] == run.UPDATES == 12, "Unexpected checkpoints")
    result, audits = {}, {}
    for w in TRAIN:
        rows = {name: [] for name in ("source_first", "source_second", "validation", "replication")}
        weight = record["weights"][str(w)]
        current = weight["initial"]
        order = np.asarray(weight["order"]).reshape(12, 6)
        check((np.sort(order, axis=1) == np.arange(6)).all(), "Unequal shuffled training budget")
        sources = sorted(weight["history"], key=lambda k: panels[k]["draw"])
        for key in sources:
            entry = weight["history"][key]
            check(panels[key]["weight"] == w and panels[key]["panel"] == "source"
                  and current == entry["before"] and set(entry["losses"]) == set(run.lh.TRAINED),
                  "Out-of-order update")
            current = entry["after"]
            values, audits[key] = evaluate(key, panels[key], entry["predictions"], raw["panels"][key]["arrays"],
                                           run.COMMON)
            if key == sources[0]:
                for q in values.values():
                    for array in q.values():
                        check(np.array_equal(array[:, :1].repeat(len(run.lh.TRAINED), axis=1),
                                             array[:, 1:1+len(run.lh.TRAINED)]), "Non-neutral first batch")
            for k, v in values.items():
                rows[k].append(v)
        check(all(current[m] == weight["weights"][m] for m in current)
              and weight["weights"]["one_batch"] == weight["history"][sources[0]]["after"]["ring"],
              "Frozen evaluation changed")
        for k, hashes in weight["weights"].items():
            run.load(f"model-{w}-{k}", hashes)
        for key, meta in record["evaluation"].items():
            if meta["weight"] != w:
                continue
            check(meta["panel"] == panels[key]["panel"] and panels[key]["weight"] == w,
                  "Evaluation swap")
            values, audits[key] = evaluate(key, panels[key], meta["arrays"], raw["panels"][key]["arrays"],
                                           run.ARMS)
            rows[meta["panel"]].append(values[meta["panel"]])
        for label, items in rows.items():
            check(len(items) == 6, "Incomplete panel")
            names = run.COMMON if label.startswith("source") else run.ARMS
            result.setdefault(label, {})[str(w)] = pooled(items, names)
    outcome = {}
    for name, weights in result.items():
        names = run.COMMON if name.startswith("source") else run.ARMS
        macro = {k: {m: float(np.mean([t[k]["scores"][m] for t in weights.values()])) for m in names}
                 for k in weights["0"]}
        passed = {k: (macro[k]["ring"] < macro[k]["frozen"] if k in ("action", "endpoint")
                      else macro[k]["ring"] >= macro[k]["frozen"]) for k in METRICS}
        outcome[name] = dict(macro=macro, weights=weights, passed=passed)
    check(len(audits) == 54, "Missing sample batches")
    paths = (Path(__file__), ROOT/"analysis/mqr_jepa_trajectory_guard.py", ROOT/"analysis/mqr_jepa_motion_channel.py",
             run.prior.OUTPUT, run.OUTPUT)
    return dict(panels=outcome, audits=audits, code={str(p.relative_to(ROOT)): run.e1.sha256_file(p) for p in paths},
                forecast_passed=all(all(outcome[p]["passed"].values()) for p in ("validation", "replication")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    output = verify()
    run.frames.save(OUTPUT, output, parser.parse_args().verify)
    print("Verified 54 history batches")
