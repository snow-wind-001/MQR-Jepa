"""Gate the published four-task tables on two physical and two aligned-model checks."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=("temporal_world", "e5_study"), required=True)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--layout", action="store_true", help="Check only the declared panel, never score it")
    return p.parse_args()


if __name__ == "__main__":
    args = options()
    if args.study == "e5_study" and not args.layout:
        from experiments import mqr_jepa_e5_runtime as e5
        gpu = e5.device()
        runtime = e5.start()

from analysis import mqr_jepa_cube_models as model
from analysis.mqr_jepa_intact_audit import check, read

g, sha = model.groups, model.sha
CUBE = "0664d507c4ff12009010644c9ae950836f954e700c172ccf22e7423af1a55625"
ASSET = "datasets/ogbench/cube_single_expert.h5"


def expected(study: str, controls: dict, stages: dict) -> tuple[set, list, set]:
    """Validate every suffix in a single cell before consulting the success records."""
    paper = study == "e5_study"
    names = {k for k in controls if not k.startswith("local_")}
    local = set(controls)-names
    check((len(names), len(local)) == ((11, 0) if paper else (16, 5)), "Missing Cube controls")
    prefix = "origin" if paper else "first"
    families = {}
    for key, value in controls.items():
        lead = value["first"]
        group = ("sensor_" if key in local else "")+lead
        families.setdefault(group, set()).add(key)
    check(set(stages) == {prefix, *families}, "Missing prefix condition")
    jobs, calls, skipped = set(), [100], set()
    for group, labels in families.items():
        entry = stages[group]["saved"]
        log = entry["log"]
        slots = log["slots"]
        check(slots == sorted(set(slots)) and all(0 <= i < 100 for i in slots), "Invalid Cube row IDs")
        if group.startswith("sensor_"):
            base = stages[group.removeprefix("sensor_")]["saved"]["log"]
            check(slots == base["slots"] and len(log["changed"]) == len(slots)
                  and log["reused"] == (not any(log["changed"])), "Invalid camera eligibility")
        if log.get("reused", False):
            check(group.startswith("sensor_") and not entry["arrays"], "Non-sensor replay omitted")
            skipped.update(labels)
            continue
        check(set(entry["arrays"]) == {"live", *labels}, "Incomplete Cube suffix family")
        jobs.update(labels)
        if slots:
            calls.append(len(slots))
    check(names <= jobs and jobs | skipped == set(controls) and not jobs & skipped,
          "Incomplete per-cell physical coverage")
    return jobs, calls, skipped


def signatures(study: str, stages: dict, initial: tuple | None) -> list:
    """Match each actor invocation to its actual latent and nominal-action bytes."""
    calls = []
    if study == "temporal_world":
        check(initial is not None, "E1 requires a signed initial proposal")
        calls.append((100,*initial))
    for key, raw in stages.items():
        if key=="first":
            continue
        data = raw["saved"]
        n = len(data["log"]["slots"])
        if n and not data["log"].get("reused",False):
            live = data["arrays"]["live"]
            calls.append((n,live["seen"],live["nominal"]))
    return calls


def layout(study: str) -> tuple[dict, list, dict]:
    root, _ = g.folders(study)
    selection = g.SELECTION[study]
    check(sha(root/"design.json") == selection, "Changed design")
    cfg = read(root/"design.json")["design"]
    check(cfg["weights"] == [0,42,3072] and cfg["draws"] == [0,1,42] and
          cfg["tasks"] == ["tworoom","pusht","reacher","cube"] and cfg["primary"] == "ring"
          and cfg["budget"] == 50, "Changed four-task estimand")
    cells, calls, reused = {}, [], {}
    for w,d in product(cfg["weights"], cfg["draws"]):
        key = g.run.kernel.name("cube", w, d)
        x,y = [g.run.record(root, selection, "branch", trial, "cube", key)["stages"] for trial in (1,2)]
        check(set(x)==set(y) and all(x[k]["saved"] == y[k]["saved"] for k in x), "Unpaired native stage")
        active, batches, skip = expected(study, cfg["controls"], x)
        cells[key] = sorted(active)
        initial = None
        if study == "temporal_world":
            trace = g.run.kernel.references(cfg,"cube",w,d)[1]["trace"]
            initial = (trace["identity_latents"][0]["sha256"],trace["initial_blocks"]["sha256"])
        signed = signatures(study,x,initial)
        check(Counter(batches)==Counter(r[0] for r in signed), "Different active sizes")
        calls.extend(signed)
        reused[key] = sorted(skip)
    return cells, calls, reused


def validate(study: str) -> dict:
    home, root = g.OUT/study, g.folders(study)[0]
    # The original audit receipt may predate the final cross-process checks.
    report = model.backed(home/"confirmed.json")
    native = model.backed(home/"physics.json")
    audit = model.backed(root/"audit-cube.json")
    design = g.design(study)
    check(read(home/"design.json") == design and native["design"] == sha(home/"design.json"),
          "Changed native Cube binding")
    lock = dict(selection=g.SELECTION[study], physics=sha(home/"physics.json"),
                model=sha(Path(model.__file__)), tests=sha(ROOT/"test_mqr_jepa_cube_groups.py"),
                reset=native["design"])
    check(read(home/"model_design.json") == lock and report["design"] == sha(home/"model_design.json")
          and report["audit"] == sha(root/"audit-cube.json") and audit["selection"] == lock["selection"]
          and audit["sources"] == design["sources"], "Model, physics, and cube-audit mismatch")
    cells, calls, reused = layout(study)
    keys = {name+"/"+label for name, labels in cells.items() for label in labels}
    check(set(audit["cells"]) == set(cells) and set(native["rows"]) == keys
          and len(keys) == report["groups"] and
          Counter(calls) == Counter((r["n"],r["z"],r["u"]) for r in report["calls"])
          and all(len(r["u"]) == len(r["z"]) == 64 and np.isfinite(r["delta"]).all()
                  and len(r["delta"]) == 2 for r in report["calls"]), "Incomplete model or physics coverage")
    jobs = g.jobs(study)
    check(len(jobs) == len(keys), "Different physical job count")
    resets = 0
    for job in jobs:
        _, w, d, _, _, label = job
        cell = g.run.kernel.name("cube", w, d)
        key = cell+"/"+label
        row = native["rows"][key]
        check(key in keys and row["trace"]["resets"] == 100+len(row["inputs"]["slots"])
              and 0. <= row["report"]["max_position_error"] <= 1.e-8, "Truncated physical job")
        keys.remove(key)
        for phase in ("first","second"):
            check(read(home/phase/(key+".json")) == dict(job=list(job), design=native["design"], row=row),
                  "Missing separate native check")
        resets += row["trace"]["resets"]
    check(not keys and resets == report["resets"], "Reset totals mismatch")
    used = read(g.clips.HOME/"meta/verified-cube.json")["output"]
    check(used == {ASSET:CUBE}, "Different Cube asset receipt")
    # Includes all uncompressed Cube bytes and the original weights.
    g.run.panel.verify_assets(g.clips.HOME, ["cube"])
    return dict(selection=lock["selection"], physics=lock["physics"], model=report["design"],
                paired=sha(home/"confirmed.json"), audit=report["audit"], resets=resets,
                real_groups=report["groups"], checked_batches=len(calls), identical_sensors=reused,
                assets=used, code=sha(Path(__file__)), tests=sha(ROOT/"test_mqr_jepa_cube_confirmed.py"))


def aggregate(study: str, verify: bool) -> None:
    report = validate(study)
    root, _ = g.folders(study)
    home = g.OUT/study
    cfg = argparse.Namespace(task="all", backend="mesa", verify=verify, pilot=0,
                             selection=g.SELECTION[study])
    if study == "e5_study":
        from analysis import mqr_jepa_e5_study as module
    else:
        module = g.checker
    module.aggregate(cfg)
    table = root/"outcomes.json"
    check(sha(home/"confirmed.json")==report["paired"] and sha(root/"audit-cube.json")==report["audit"]
          and read(table)["inputs"]["cube"]==report["audit"] and read(table)["total"]==3600,
          "Released score does not match Cube confirmation")
    report["table"] = sha(table)
    gate = home/"released.json"
    g.clips.save(gate, report, verify)
    if verify:
        model.backed(table)
        g.clips.save(gate.with_suffix(".verified.json"), dict(record=sha(gate)), False)
    print("Verified paired Cube release", study, report["real_groups"], report["resets"], flush=True)


if __name__ == "__main__":
    if args.layout:
        cells, calls, skipped = layout(args.study)
        print("Checked Cube layout", len(cells), sum(map(len, cells.values())), len(calls),
              sum(map(len, skipped.values())), flush=True)
    else:
        aggregate(args.study, args.verify)
