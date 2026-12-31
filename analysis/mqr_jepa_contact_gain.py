"""Recompute causal PushT response fits and score the exact same L motions."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_object_reference as obj
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_contact_gain as run

TIMES = (30, 40, 50)
sha, signed, OUT = run.sha, run.signed, run.OUT


def pair(x: dict) -> tuple:
    observed, ok = obj.relative(x["before"], x["after"][:,None])
    p = x["p"][:,:2]
    valid = ok[:,0] & obj.valid(x["after"]) & x["available"] & (np.linalg.norm(p, axis=1)>0)
    return p, observed[:,0,:2], valid


def fit(predicted: np.ndarray, observed: np.ndarray) -> float:
    design = np.r_[predicted.ravel(), np.sqrt(.125)]
    target = np.r_[observed.ravel(), np.sqrt(.125)]
    return float(np.clip(design @ target / (design @ design), .5, 1.5))


def validate(x: dict, support: tuple, other: list, actual: dict) -> float:
    p,y,valid = support
    g = np.asarray([fit(a,b) if use else 1. for a,b,use in zip(p,y,valid,strict=True)])
    a,b = (np.vstack([v[k][v[2]] for v in other]) for k in (0,1))
    c = np.where(valid, fit(a,b), 1.)
    wrong = np.ones_like(g)
    ids = np.flatnonzero(valid)
    if len(ids) >= 2:
        for j,i in enumerate(ids):
            wrong[i] = g[ids[j-1]]
    table = np.repeat(x["q"][:,None], 5, axis=1)
    table[:,2] = x["additive"]
    for j,m in ((0,g), (3,wrong), (4,c)):
        table[:,j,:,:2] *= m[:,None,None]
    ref = dict(gain=g, constant=c, wrong=wrong, predictions=table)
    check(actual.keys() == (ref.keys() | {"valid"}) and np.array_equal(actual["valid"],valid)
          and all(v.shape == actual[k].shape and np.isfinite(actual[k]).all() for k,v in ref.items()),
          "Different plan or availability")
    error = max(float(np.max(abs(actual[k]-v), initial=0.)) for k,v in ref.items())
    check(error < 1.e-10, "Response multiplier does not reproduce")
    return error


def score(key: str, x: dict, actual: dict, context: dict, table: dict) -> list:
    out = []
    for j,slot in enumerate(x["slots"]):
        row = table[context["weight"],context["draw"],int(slot)]
        e,t = x["anchors"][j]
        check((row["source"], row["start"]) == (e,t), "Mismatched recording or start")
        arm = row["arms"]["late"]
        n = arm["stop"]
        u = np.vstack((x["issued"][j],x["late"][j]))[:n]
        check(n > 25 and digest(u) == arm["issued"], "The truth is for a different command")
        observation = row["observation"]
        visible = observation["measured"]
        check(set(visible) == {str(h) for h in TIMES if h <= n}, "Incorrect at-risk set")
        detail = {}
        for h in TIMES:
            k = str(h)
            if k not in visible or visible[k] is None or not x["available"][j]:
                continue
            measurement = np.asarray(visible[k])
            forecast = actual["predictions"][j,:,(h-25)//5-1]
            for index, name in ((1,"frozen"), (2,"feedback")):
                loss = np.mean((forecast[index]-measurement)**2)
                check(abs(loss-observation["methods"][name]["later"][k])<1.e-11,
                      "Archived conditional forecast mismatch")
            y, q = measurement[:2], forecast[:,:2]
            errors = np.mean((q-y)**2, axis=1)
            move = q[0]-q[1]
            cost, benefit = np.mean(move**2), np.dot(y-q[1],move)
            check(abs(errors[0]-errors[1]-(cost-benefit)) < 1.e-11, "Wrong decomposition")
            detail[k] = dict(loss=errors.tolist(), cost=float(cost), benefit=float(benefit))
        out.append(dict(key=key, slot=int(slot), source=int(e), steps=n, weight=context["weight"],
                        valid=bool(actual["valid"][j]), gain=float(actual["gain"][j]), times=detail))
    return out


def summarize(rows: list, sources: list[int], rng: np.random.Generator) -> dict:
    """Sample the same recording multiplicities at all horizons and for all five methods."""
    check(len(sources)==len(set(sources))==600, "Expected 600 different recordings")
    index = {e:i for i,e in enumerate(sources)}
    totals = np.zeros((600,3,7))
    sizes = np.zeros((600,3), int)
    for row in rows:
        for j,h in enumerate(TIMES):
            value = row["times"].get(str(h))
            if value is None:
                continue
            i = index[row["source"]]
            totals[i,j] += [*value["loss"], value["cost"], value["benefit"]]
            sizes[i,j] += 1
    means = totals.sum(0)/sizes.sum(0)[:,None]
    output = {}
    for j,h in enumerate(TIMES):
        at_risk = sum(row["steps"]>=h for row in rows)
        scored = int(sizes[:,j].sum())
        output[str(h)] = dict(at_risk=at_risk, scored=scored, missing=at_risk-scored,
                             error=dict(zip(run.NAMES, means[j,:5].tolist(), strict=True)),
                             cost=float(means[j,5]), benefit=float(means[j,6]))
    draws = []
    for _ in range(100):
        ids = rng.integers(600,size=(100,600))
        den = sizes[ids].sum(1)
        check((den>0).all(), "Empty bootstrap risk set")
        draws.append((totals[ids].sum(1)/den[:,:,None]).mean(1))
    bootstrap = np.vstack(draws)
    averages = means.mean(0)
    contrasts = {}
    for j,k in enumerate(run.NAMES[1:],1):
        gap = bootstrap[:,0]-bootstrap[:,j]
        contrasts[k] = dict(change=float(averages[0]-averages[j]), interval=np.quantile(gap,[.025,.975]).tolist())
    return dict(summary=dict(zip(run.NAMES, averages[:5].tolist(), strict=True)), comparisons=contrasts,
                cost=float(averages[5]), benefit=float(averages[6]), by_time=output, active=len(rows),
                early=1800-len(rows), valid=sum(z["valid"] for z in rows),
                gain_quantiles=np.quantile([z["gain"] for z in rows],[0,.1,.5,.9,1]).tolist())


def audit(verify: bool) -> None:
    spec, receipt, grid = run.inputs()
    submission = signed(OUT / "submitted.json")
    check(spec == read(OUT/"design.json") and submission["design"] == sha(OUT/"design.json")
          and submission["cells"].keys() == grid.keys(), "Incomplete forecasts")
    info, arrays, support = {}, {}, {}
    for k, cell in submission["cells"].items():
        x = info[k] = run.read_visible(k, receipt["cells"][k])
        check(cell["inputs"] == {n:digest(v) for n,v in x.items()}, "Changed sensor")
        arrays[k] = run.parent.fit.retrieve(run.CACHE/(k+".npz"), cell["outputs"])
        support[k] = pair(x)
    gaps = {}
    for k, meta in grid.items():
        alternatives = sorted(j for j,b in grid.items() if b["panel"]!=meta["panel"] and b["weight"]==meta["weight"])
        check(alternatives == submission["cells"][k]["sources"], "Changed comparison group")
        gaps[k] = validate(info[k],support[k],[support[j] for j in alternatives],arrays[k])

    path = run.parent.OUT/"outcomes.json"
    check(sha(path) == spec["later"], "Changed target data")
    evidence = signed(path)
    check(evidence["receipt"] == spec["receipt"], "Wrong original controls")
    rng = np.random.default_rng(spec["seed"])
    panels = {}
    records = {}
    for panel in run.PANELS:
        truth = evidence["records"][panel]
        table = {(r["weight"],r["draw"],r["slot"]):r for r in truth}
        check(len(table) == len(truth) == 1800, "Missing row")
        rows = []
        for k, meta in grid.items():
            if meta["panel"] == panel:
                rows.extend(score(k,info[k],arrays[k],meta,table))
        check(sum("observation" in r for r in truth) == len(rows) and
              len({(r["source"],r["weight"]) for r in rows}) == len(rows), "Duplicated exposed row")
        panels[panel] = summarize(rows, sorted({r["source"] for r in truth}), rng)
        records[panel] = rows
    advance = all(v["comparisons"][k]["change"] < 0.
                  for v in panels.values() for k in ("frozen", "constant", "shuffled"))
    run.seal(OUT/"scores.json", dict(panels=panels, rows=records, maximum=max(gaps.values()), advance=advance,
             source=sha(OUT/"submitted.json")), verify)
    print("Independently verified both conditional translation panels")


if __name__ == "__main__":
    audit(run.options().verify)
