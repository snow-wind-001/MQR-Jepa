"""Reconcile counterfactual action opportunities on exactly the same development sources.

No model is loaded, no new action is selected, and the time-dependent growth
arms are excluded from all source-independent inference.
"""
from __future__ import annotations

import argparse
from math import comb
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_marker_gate as gate
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read

OUT, CACHE, sha = gate.OUT, gate.CACHE, gate.sha
# Summary name, relative task folder, signed result, underlying arrays
TABLES = {
    "directional": ("images/directional", "outcomes", "outcomes"),
    "continuation": ("images/directional", "continuation", "continuation"),
    "returns": ("finish/return", "outcomes", "outcomes"),
    "raw_feedback": ("raw_camera/policy", "outcomes", "outcomes"),
    "content_update": ("content_update", "outcomes", "outcomes"),
    "marker_control": ("marker/control", "outcomes", "outcomes"),
    "frame_growth": ("finish/return/growth", "audit", "rows"),
}
# Fixed column order in the respective verified submissions.
READOUT = ("ring","static","constant","plane","sum","last","gru","fifo","commands","history",
           "frozen","negative","swap","reset","mismatch")
VALUE = ("direct","local","jepa",*READOUT)
CAMERA = ("direct",*READOUT)
GROWTH = ("direct","local","single","grow","one","two","three","reserve","sum","recent","swap",
          "mask","previous","no_image","no_value")
CONTRASTS = ("direction", "value_raw", "value_local", "content_raw", "marker",
             "camera", "value_update_raw", "value_update_local", "content_update_raw")


def manifest(directory: Path = OUT) -> dict:
    """Require all aggregate and task verification receipts before reading a score."""
    files = [directory/(k+".json") for k in TABLES]
    for task in TASKS:
        base = directory/task/"mesa"
        files.extend(base/p/(r+".json") for p,r,_ in TABLES.values())
        for p in ("raw_camera","finish"):
            files.extend(base/p/(r+".json") for r in ("submitted","audit"))
    check(all(p.is_file() and p.with_suffix(".verified.json").is_file() for p in files),
          "Incomplete four-task evidence")
    receipts = {str(p.relative_to(directory)):sha(p) for p in files}
    check(all(read(p.with_suffix(".verified.json")) == dict(record=receipts[str(p.relative_to(directory))])
              for p in files), "Changed task receipt")
    check(directory == gate.OUT, "Mismatched archive")
    receipts.update(gate.snapshot())
    for task in TASKS:
        for stage in ("inputs","mesa","mesa/completion","mesa/finish","mesa/raw_camera",
                      "mesa/marker","mesa/marker/control"):
            path = directory/task/stage/"design.json"
            receipts[str(path.relative_to(directory))] = sha(path)
    return receipts


def load_rows(path: Path, signatures: dict, fields=None) -> dict:
    with np.load(path, allow_pickle=False) as src:
        if fields is None:
            check(set(src.files) == set(signatures), "Unexpected columns")
        check(len(src.files)==len(set(src.files)), "Duplicate array")
        values = {k:src[k] for k in (fields or src.files)}
    check(all(digest(v) == signatures[k] for k,v in values.items()), "Changed physical data")
    return values


def aligned(data: dict, sources: np.ndarray, weights: np.ndarray) -> dict:
    """Join on (episode, time, frozen model) and reject duplicate source episodes."""
    name = next(k for k in ("origin","origins","source") if k in data)
    def keys(origins, w):
        n = len(weights)
        check(origins.shape == (n,2) and w.shape == (n,) and len(set(origins[:,0])) == n
              and origins.dtype.kind in "iu" and w.dtype.kind in "iu", "Invalid source or weights")
        return list(zip(*origins.T, w, strict=True))
    expected = keys(sources, weights)
    index = {v:j for j,v in enumerate(keys(data[name],data["weight"]))}
    check(set(expected) == set(index), "Changed origin, step or model")
    order = [index[v] for v in expected]
    return {k:v[order] for k,v in data.items()}


def bind_endpoints(records: dict, first: str, value: str, local: str, raw: str) -> None:
    parent = records["continuation"]["spec"]
    feedback = records["raw_feedback"]
    check(parent["first"] == first and parent["finish"] == local and feedback["raw"] == raw
          and feedback["reference"] == value and records["content_update"]["physical"] ==
          dict(local=local,raw=raw), "Mismatched rollout references")


def tasks_data(task: str, panels: dict) -> tuple:
    base, archive = (folder/task/"mesa" for folder in (OUT,CACHE))
    # Reuse the public gate's complete inputs → physics → replan → finish check.
    marker = gate.panel(task)
    cfg = read(OUT/task/"inputs/design.json")
    sources = np.asarray(cfg["origins"][-768:], np.int64)
    weights = np.repeat([cfg["weights"][k] for k in gate.KEYS],16)
    check(len(sources) == 768 and all(np.count_nonzero(weights==j) == 256 for j in TRAIN), "Bad allocation")
    raw_design = read(base/"raw_camera/design.json")
    check(raw_design["origins"] == {k:sources[16*i:16*(i+1)].tolist() for i,k in enumerate(gate.KEYS)}
          and raw_design["plans"] == read(base/"finish/design.json")["plans"]
          and raw_design["task"] == task and raw_design["pilot"] == 0
          and raw_design["scale"] == cfg["scale"]
          and all(sha(ROOT/k) == v for k,v in raw_design["code"].items()), "Changed raw-camera inputs")
    data, records, hashes = {},{},{}
    for key, (name, tag, array) in TABLES.items():
        report = base/name/(tag+".json")
        check(panels[key]["receipts"][task] == sha(report), "Mismatched summary for "+key)
        records[key] = record = read(report)
        hashes[key] = sha(report)
        if key == "frame_growth":
            check(record["names"] == list(GROWTH), "Unexpected growth order")
        sign = record["outcomes" if key=="directional" else "arrays"]
        data[key] = aligned(load_rows(archive/name/(array+".npz"), sign), sources, weights)
    same(marker["origins"],data["marker_control"]["origins"])
    bind_endpoints(records,hashes["directional"],hashes["returns"],sha(base/"finish/audit.json"),
                   sha(base/"raw_camera/audit.json"))
    for method in ("finish","raw_camera"):
        book = read(base/method/"submitted.json")
        audit = read(base/method/"audit.json")
        check(audit["submitted"] == sha(base/method/"submitted.json")
              and book["design"] == sha(base/method/"design.json")
              and book["batches"].keys() == audit["batches"].keys()
              and (method != "raw_camera" or sorted(book["batches"]) == list(gate.KEYS)),
              "Missing independent physical audit")
        fields = ("success","stop","sent","effective") if method == "finish" else ("success","stop")
        chunks = [load_rows(archive/method/(k+".npz"), book["batches"][k]["arrays"], fields)
                  for k in gate.KEYS]
        data[method] = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    return reconcile(data), weights


def same(a: np.ndarray, b: np.ndarray) -> None:
    check(a.dtype == b.dtype and np.array_equal(a,b), "Conflicting evidence for the same trial")


def selected(y: np.ndarray, choices: np.ndarray) -> np.ndarray:
    check(choices.shape[:-1] == y.shape[:-1] and choices.dtype.kind in "iu"
          and np.all((choices>=0) & (choices<y.shape[-1])), "Bad action selection")
    return np.take_along_axis(y,choices,axis=-1)


def issued(full: dict, growth: dict, active: np.ndarray) -> dict:
    """Recompute changes through the earlier first hit, including its command."""
    arms, depth = growth["actions"], growth["depth"]
    i = GROWTH.index("grow")
    check(arms.shape == (len(active),len(GROWTH)) and depth.shape == active.shape
          and depth.dtype.kind in "iu" and np.isin(depth,(1,2,3)).all(), "Bad stream shape")
    choice = (arms != arms[:,i:i+1]) & active[:,None]
    check(np.all(arms[~active,1:] == 5) and np.all(arms[:,1] == 5)
          and not choice[depth==1,GROWTH.index("mask")].any()
          and not choice[depth==1,GROWTH.index("previous")].any()
          and np.array_equal(arms[depth==2,GROWTH.index("previous")],arms[depth==2,GROWTH.index("mask")]),
          "Invalid disabled column")
    stop = selected(full["stop"], arms)
    limit = np.minimum(stop, stop[:,i:i+1]) - 25
    common = np.arange(25) < limit[...,None]
    rows = np.arange(len(arms))[:,None]
    changes = dict(chosen=choice)
    for field in ("sent","effective"):
        values = full[field]
        check(values.ndim == 4 and values.shape[:3] == (*full["stop"].shape,25)
              and values.shape[-1]>0, "Bad physical dimensions")
        stream = values[rows,arms]
        check(np.isfinite(stream[common]).all(), "Nonfinite physical input")
        changed = ((stream != stream[:,i:i+1]).any(-1) & common).any(-1)
        same(changed,growth[field])
        changes[field] = changed
    y = growth["success"]
    check(np.all(changes["effective"] <= changes["sent"]) and np.all(changes["sent"] <= choice)
          and np.all(((y != y[:,i:i+1]) | (stop != stop[:,i:i+1])) <= changes["sent"]),
          "Different outcome without a change of issued commands")
    return changes


def reconcile(data: dict) -> dict:
    early, later, value, raw, content, marker, growth = [data[k] for k in TABLES]
    full, original = data["finish"], data["raw_camera"]
    n = len(full["stop"])
    for x,width in ((full,10),(original,5)):
        y,stop = x["success"], x["stop"]
        check(y.shape == stop.shape == (n,width) and y.dtype == bool and stop.dtype.kind in "iu"
              and np.all((1 <= stop) & (stop <= 50)) and np.all(y | (stop == 50)), "Invalid first hit")
    main, nominal = full["success"], full["stop"]
    check(not early["action"][:,0].any() and np.all(value["action"][:,:2]==[0,5]), "Wrong baseline")
    same(early["available"], nominal[:,:5]<=25)
    same(early["stop"], np.minimum(nominal[:,:5],25))
    same(early["action"], later["choices"])
    same(early["success"], selected(early["available"], early["action"]))
    same(later["before"], early["success"])
    same(later["available"], main[:,:5])
    same(later["success"], selected(main[:,:5],later["choices"]))
    same(later["stops"], selected(nominal[:,:5],later["choices"]))
    same(main[:,0], original["success"][:,0])
    same(nominal[:,0], original["stop"][:,0])
    active = nominal[:,0] > 25
    branches = np.stack((original["success"], main[:,5:]), 1)
    for stops in (nominal[:,5:],original["stop"]):
        check(np.all((stops>25)==active[:,None]) and np.all(stops[~active]==nominal[~active,:1]),
              "Invalid early retirement")
    for trial in (value, raw, content, marker, growth):
        same(trial["live"], active)
    same(value["all_hits"],main)
    same(value["success"], selected(main,value["action"]))
    same(value["stops"], selected(nominal,value["action"]))
    check(value["success"].shape[1]==len(VALUE) and raw["success"].shape[2]==len(CAMERA)
          and growth["success"].shape[1]==len(GROWTH), "Unexpected readouts")
    for trial in (raw,content):
        same(trial["success"],selected(branches,trial["action"]))
        check(not trial["action"][:,:,0].any() and not trial["action"][~active].any(), "Revived slot")
    same(content["oracle"],branches.any(-1))
    ids = [VALUE.index(k) for k in ("local",*READOUT)]
    same(raw["success"][:,1],value["success"][:,ids])
    check(np.array_equal(raw["action"][:,1]+5,value["action"][:,ids]), "Mismatched value policy")
    same(growth["success"],selected(main,growth["actions"]))
    same(growth["success"][:,:3],value["success"][:,[0,1,VALUE.index("ring")]])
    check(np.array_equal(growth["actions"][:,2],value["action"][:,VALUE.index("ring")])
          and np.all(growth["actions"][:,1:]>=5) and not growth["actions"][:,0].any(), "Growth mismatch")
    same(marker["success"][:,0],main[:,0])
    same(marker["stop"][:,0],nominal[:,0])
    check(marker["success"].dtype == bool and marker["success"].shape == marker["stop"].shape
          and (marker["success"][~active]).all() and np.all(marker["stop"][~active] == nominal[~active,:1])
          and np.all((marker["stop"]>25)==active[:,None]) and np.all(marker["stop"] <= 50)
          and np.all(marker["success"] | (marker["stop"] == 50)), "Changed common prefix")
    changes = issued(full,growth,active)
    return dict(first=main[:,:5], raw=branches[:,0], local=branches[:,1],
                early=early["success"][:,[0,2]], direction=later["success"][:,2],
                value=raw["success"][:,:,[1,CAMERA.index("frozen")]],
                content=content["success"][:,:,[1,2]], marker=marker["success"][:,1],
                value_action=raw["action"][:,:,1], content_action=content["action"][:,:,1],
                growth=growth["success"], depth=growth["depth"], active=active, **changes)


def contrast(y: np.ndarray, base: np.ndarray) -> dict:
    check(y.shape == base.shape and y.dtype == base.dtype == bool, "Different outcome types")
    saved, lost = int((y & ~base).sum()), int((~y & base).sum())
    return dict(hits=int(y.sum()), reference=int(base.sum()), saved=saved, lost=lost, net=saved-lost)


def reachability(y: np.ndarray, methods: dict) -> dict:
    """How much improvement could even a perfect re-ranking of this one menu supply?"""
    check(y.ndim == 2 and y.shape[1] == 5 and y.dtype == bool, "Expected five recorded physical choices")
    direct, any_win, any_loss = y[:,0], y.any(1), ~y.all(1)
    possible = int((any_win & ~direct).sum())
    panels = {}
    for name, hit in methods.items():
        check(hit.shape == direct.shape and np.all(hit <= any_win) and np.all(~hit <= any_loss),
              "Action outside available outcomes")
        row = contrast(hit, direct)
        panels[name] = dict(row, missed=possible-row["saved"])
    return dict(n=len(y), direct=int(direct.sum()), rescuable=possible, at_risk=int((direct & any_loss).sum()),
                all_lost=int((~any_win).sum()), all_saved=int((~any_loss).sum()),
                attainable=int(any_win.sum()), uniform_expected_hits=float(y.sum()/5.), policies=panels)


def effects(row: dict) -> np.ndarray:
    value, content = row["value"].astype(int), row["content"].astype(int)
    base, local = row["raw"][:,0].astype(int), row["local"][:,0].astype(int)
    result = np.column_stack((row["direction"]-base, value[:,0,0]-base, value[:,1,0]-base,
                              content[:,0,0]-base, row["marker"]-base, local-base,
                              value[:,0,0]-value[:,0,1], value[:,1,0]-value[:,1,1],
                              content[:,0,0]-content[:,0,1]))
    check(np.isin(result,(-1,0,1)).all(), "Not a single-source comparison")
    return result


def summarize(row: dict) -> dict:
    values = row["value"]
    report = {}
    report["first"] = reachability(row["first"],dict(direction=row["direction"]))
    direct = row["raw"][:,0]
    for j, mode in enumerate(("raw","local")):
        group = dict(value=values[:,j,0], value_fixed=values[:,j,1],
                     content=row["content"][:,j,0], content_fixed=row["content"][:,j,1])
        if mode == "local":
            group.update({k:row["growth"][:,GROWTH.index(k)] for k in ("grow","one","three","reserve","mask")})
        details = report[mode] = reachability(row[mode],group)
        pair = contrast(group["value"],group["content"])
        details["value_vs_content"] = dict(pair,choices=int(
            (row["value_action"][:,j] != row["content_action"][:,j]).sum()))
        for method in ("content","value"):
            y, off = group[method], group[method+"_fixed"]
            camera = row[mode][:,0]
            pieces = np.stack([contrast_pair(a,b) for a,b in ((camera,direct),(off,camera),(y,off))])
            same(pieces.sum(0),contrast_pair(y,direct))
            details[method+"_net_parts"] = pieces.sum(1).tolist()
    growth = row["growth"]
    levels = {}
    for d in (1,2,3):
        mask = (row["depth"] == d) & row["active"]
        choices = {k:growth[mask,GROWTH.index(k)] for k in
                   ("grow","one","two","three","single","reserve","mask","previous","no_image","no_value")}
        panel = reachability(row["local"][mask],choices)
        panel["grow_vs"] = {k:contrast(choices["grow"], x) for k,x in choices.items() if k!="grow"}
        for key, entry in panel["grow_vs"].items():
            col = GROWTH.index(key)
            entry.update({f:int(row[f][mask,col].sum()) for f in ("chosen","sent","effective")})
            entry["flips_with_effective_change"] = int(
                ((choices["grow"] != choices[key]) & row["effective"][mask,col]).sum())
        levels[str(d)] = panel
    check(sum(r["n"] for r in levels.values()) == row["active"].sum(), "Invalid active capacity")
    report.update(steps25=row["early"].sum(0).tolist(), marker=contrast(row["marker"],direct),
                  levels=levels, live=int(row["active"].sum()), net=effects(row).sum(0).tolist())
    return report


def contrast_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.int64)-b.astype(np.int64)


def inference(tasks: dict, repetitions: int = 10000) -> dict:
    """Source-paired, stratified by task and the frozen model. No adaptive-stream arms here."""
    rng = np.random.default_rng(240877)
    records = []
    samples = np.zeros((repetitions,len(CONTRASTS)),np.int32)
    per_weight = np.zeros((len(TRAIN),len(CONTRASTS)),np.int64)
    for t in TASKS:
        y, weights = tasks[t]
        d = effects(y)
        for i,w in enumerate(TRAIN):
            block = d[weights == w]
            check(len(block)*len(TRAIN) == len(weights) and len(block), "Invalid strata")
            per_weight[i] += block.sum(0)
            for j in range(0,repetitions,128):
                target = samples[j:j+128]
                idx = rng.integers(len(block),size=(len(target),len(block)))
                target += block[idx].sum(1).astype(np.int32)
        records.append(d)
    data = np.concatenate(records)
    result = {}
    for i,name in enumerate(CONTRASTS):
        diff = data[:,i]
        rescued,lost = int((diff>0).sum()),int((diff<0).sum())
        n = rescued+lost
        p = min(1., (2*sum(comb(n,k) for k in range(min(rescued,lost)+1)))/(1<<n))
        result[name] = dict(net=int(diff.sum()), saved=rescued, lost=lost, mean=float(diff.mean()),
                            weights=per_weight[:,i].tolist(), tasks=[int(row[:,i].sum()) for row in records],
                            interval=np.quantile(samples[:,i]/len(data),[.025,.975]).tolist(), p=p)
    high = 0.
    for j,k in enumerate(sorted(CONTRASTS,key=lambda k:result[k]["p"])):
        high = max(high,min(1.,result[k]["p"]*(len(CONTRASTS)-j)))
        result[k]["holm"] = high
    return result


def verify_totals(tables: dict, rows: dict, report: dict, stats: dict) -> None:
    for t in TASKS:
        task = rows[t]
        a = tables["directional"]["tasks"][t]
        check(task["steps25"] == [a["direct"],a["ring"]], "Wrong early hits")
        b = tables["continuation"]["tasks"][t]["controls"]
        check([b[k]["final"] for k in ("direct","ring")] ==
              [task["first"]["direct"],task["first"]["policies"]["direction"]["hits"]], "Different follow-up")
        c = tables["returns"]["tasks"][t]
        check([c["direct"], c["local"], c["ring"]] == [task["raw"]["direct"], task["local"]["direct"],
              task["local"]["policies"]["value"]["hits"]], "Different value counts")
        check(task["marker"]["net"] == tables["marker_control"]["tasks"][t]["controls"]["ring"]["success"]
              -c["direct"], "Different marker counts")
        for rule in ("grow","one","three","mask","reserve"):
            check(task["local"]["policies"][rule]["hits"] ==
                  tables["frame_growth"]["tasks"][t]["controls"][rule]["success"], "Wrong stream totals")
        for key in task["levels"]["1"]["grow_vs"]:
            reference = tables["frame_growth"]["tasks"][t]["controls"][key]
            for level, group in task["levels"].items():
                entry = group["grow_vs"][key]
                check(reference["by_depth"][level] == dict(live=group["n"], saved=entry["saved"],
                      lost=entry["lost"],sent=entry["sent"]), "Wrong interventions by capacity")
            for field, ref in (("chosen","changed"),("sent","sent"),("effective","effective")):
                check(sum(group["grow_vs"][key][field] for group in task["levels"].values())
                      == reference[ref], "Different change counts")
    checks = (("marker","marker_control","direct"), ("value_raw","raw_feedback","raw_control"),
              ("value_update_raw","raw_feedback","raw_update"), ("value_update_local","raw_feedback","local_update"),
              ("content_raw","content_update","raw_ring_minus_direct"),
              ("content_update_raw","content_update","raw_ring_minus_frozen"))
    for name,sheet,entry in checks:
        x = tables[sheet]["effects"][entry]
        check(stats[name]["net"] == x["net"] and abs(stats[name]["p"]-x["p"])<1.e-12, "Conflicting contrast")
    check([stats[k]["net"] for k in CONTRASTS]==report["net"], "Mismatched totals")
    direct, local = report["raw"]["direct"], report["local"]["direct"]
    early = report["steps25"]
    gates = dict(directional=early[1]>early[0] and sum(x["steps25"][1]>=x["steps25"][0] for x in rows.values())>=3,
                 returns=stats["value_local"]["net"]>max(0,local-direct)
                         and sum(v["local"]["policies"]["value"]["net"]>=0 for v in rows.values())>=3,
                 content_update=stats["content_raw"]["net"]>0 and
                         sum(y>=0 for y in stats["content_raw"]["tasks"])>=3,
                 marker_control=stats["marker"]["net"]>0 and min(stats["marker"]["tasks"])>=0
                         and sum(w>0 for w in stats["marker"]["weights"])>=2)
    check(all(tables[k]["gate" if k=="directional" else "advance"] == v for k,v in gates.items()),
          "Changed development decision")


def compile_report() -> dict:
    sig = manifest()
    tables = {key:read(OUT/(key+".json")) for key in TABLES}
    tasks = {t:tasks_data(t,tables) for t in TASKS}
    reports = {t:summarize(a) for t,(a,_) in tasks.items()}
    joint = {key:np.concatenate([v[key] for v,_ in tasks.values()]) for key in tasks[next(iter(TASKS))][0]}
    summary = summarize(joint)
    stats = inference(tasks)
    verify_totals(tables,reports,summary,stats)
    code = [Path(__file__),ROOT/"analysis/mqr_jepa_common_control_protocol.md",
            ROOT/"test_mqr_jepa_common_control.py",Path(gate.__file__)]
    check(manifest()==sig, "Sources changed")
    return dict(evidence=sig, code={str(p.relative_to(ROOT)):sha(p) for p in code}, tasks=reports, overall=summary,
                effects=stats, task_order=list(TASKS), weight_order=list(TRAIN), comparisons=list(CONTRASTS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    verify = parser.parse_args().verify
    result = compile_report()
    path = OUT/"common_control.json"
    if verify:
        check(read(path)==result, "Changed common evidence")
        gate.write(path.with_suffix(".verified.json"),dict(record=sha(path)))
    else:
        gate.write(path,result)
    print("Verified common control sources",len(TASKS),len(CONTRASTS),flush=True)
