"""Cross-check released E1/E5 tables directly from paired first-hit records and source IDs."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read

BASE = ROOT/"analysis/results/mqr_jepa_v4/route_a"
BRANCHES = {"temporal_world":"e1_temporal", "e5_study":"e5_causal"}
BACKENDS = ("nvidia","mesa")
WEIGHTS, DRAWS = (0,42,3072), (0,1,42)
REPEATS, SEED = 10000, 64213
SIGNATURES = {
    ("temporal_world","mesa"):"c441b8e0793dcbec43d04357891fab83724d7f177836abc1f91d73068789337f",
    ("temporal_world","nvidia"):"ac926b762740fd75db68bc369c29768b3aa2f0a8c19c9de05b1fc77d13010649",
    ("e5_study","mesa"):"e22d7991edb1a7bae56aa6cdee1b9d9ebfe02ec41bf920ae3e00965b785a809c",
    ("e5_study","nvidia"):"142051617203dd91819eccc76bdf41d72411fb133305a6e2a99fc4ace47fd5a7",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signed(path: Path) -> dict:
    check(read(path.with_suffix(".verified.json"))==dict(record=sha(path)), "Unverified "+str(path))
    return read(path)


def inputs(study: str, backend: str) -> tuple:
    root = BASE/BRANCHES[study]/backend
    selection = sha(root/"design.json")
    check(selection==SIGNATURES[study,backend], "Unknown protocol")
    data = {"design":selection}
    if backend=="mesa":
        group = BASE/"cube_audit/groups"/study
        release = signed(group/"released.json")
        confirm = signed(group/"confirmed.json")
        signed(group/"physics.json")
        check(sha(root/"outcomes.json")==release["table"] and release["selection"]==selection
              and release["assets"]=={"datasets/ogbench/cube_single_expert.h5":
                  "0664d507c4ff12009010644c9ae950836f954e700c172ccf22e7423af1a55625"}
              and release["paired"]==sha(group/"confirmed.json")
              and release["model"]==confirm["design"]==sha(group/"model_design.json")
              and release["physics"]==sha(group/"physics.json")
              and release["audit"]==confirm["audit"]==sha(root/"audit-cube.json")
              and release["code"]==sha(ROOT/"analysis/mqr_jepa_cube_confirmed.py")
              and release["tests"]==sha(ROOT/"test_mqr_jepa_cube_confirmed.py"),
              "Stale separated Cube audit")
        data["release"] = sha(group/"released.json")
    result = signed(root/"outcomes.json")
    data["table"] = sha(root/"outcomes.json")
    design = read(root/"design.json")["design"]
    tasks = ["reacher"] if backend=="nvidia" else ["tworoom","pusht","reacher","cube"]
    check(design["tasks"]==tasks and set(result["inputs"])==set(tasks)==set(result["tasks"])
          and design["weights"]==result["weights"]==list(WEIGHTS)
          and design["draws"]==result["draws"]==list(DRAWS)
          and result["selection"]==selection and design["primary"]=="ring"
          and result["seed"]==SEED and result["resamples"]==REPEATS
          and result["total"]==len(tasks)*900, "Different panel structure")
    panels = {}
    for task in tasks:
        path = root/f"audit-{task}.json"
        item = signed(path)
        names = {f"{task}-s{w}-e{e}" for w,e in product(WEIGHTS,DRAWS)}
        check(result["inputs"][task]==sha(path) and item["selection"]==selection
              and set(item["cells"])==names and
              set(item["sources"])=={"world1","world2","branch1","branch2"}, "Changed inputs")
        for label, checksum in item["sources"].items():
            p = root/f"{label}-{task}.json"
            record = read(p)
            check(sha(p)==checksum and record["selection"]==selection
                  and record["phase"]+str(record["attempt"])==label and set(record["cells"])==names
                  and all(sha(root/label/(k+".json"))==v for k,v in record["cells"].items()),
                  "Raw submission changed")
        panels[task] = item["cells"]
    return root, data, design, result, panels


def phases(values: dict) -> np.ndarray:
    """0 = hit by step 25, 1 = hit at 26–50 (including step 50), 2 = no hit."""
    hit, step = np.asarray(values["hits"]), np.asarray(values["stops"])
    check(hit.shape==step.shape==(100,) and np.isin(hit,[False,True]).all()
          and step.dtype.kind in "iu" and np.all((step>=1)&(step<=50))
          and (step[hit==0]==50).all() and int(hit.sum())==values["count"], "Invalid terminal state")
    return np.select((hit==0, step<=25), (2,0), default=1)


def crossings(first: np.ndarray, next_: np.ndarray) -> list:
    check(first.shape==next_.shape and np.isin(first,[0,1,2]).all()
          and np.isin(next_,[0,1,2]).all(), "Unpaired phases")
    return [[int(np.sum((first==i)&(next_==j))) for j in range(3)] for i in range(3)]


def action(trace: dict, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    peak, changed = np.asarray(trace["peak"]), np.asarray(trace["first"])
    delta = (a<2).astype(int)-(b<2)
    check(peak.shape==changed.shape==delta.shape and np.isfinite(peak).all() and (peak>=0).all()
          and np.all((peak>0)==(changed>0)) and ((changed>=0)&(changed<=50)).all()
          and np.all((peak>0)|(a==b)) and np.count_nonzero(peak>1.e-4)==trace["above"]
          and np.count_nonzero(peak)==trace["post_clamp"]<=trace["issued"]<=len(a)
          and (delta>0).sum()==trace["rescued"] and (delta<0).sum()==trace["lost"]
          and delta.sum()==trace["net"], "Different intervention or flip counts")
    return np.array([trace["issued"], trace["post_clamp"], trace["above"],
                     (changed==1).sum(), (changed==26).sum()],int)


def resample(hit: np.ndarray, sources: np.ndarray, gen: np.random.Generator) -> np.ndarray:
    """Sample source rows explicitly, keeping repeated starts and all weights together."""
    check(hit.ndim==3 and hit.shape[1:]==sources.shape+(3,), "Unpaired source labels")
    ids = sorted(set(sources.tolist()))
    sums = np.stack([hit[:,sources==s,:].sum(axis=(1,2)) for s in ids])
    widths = np.array([3*np.sum(sources==s) for s in ids])
    pieces = []
    for i in range(0,REPEATS,100):
        index = gen.integers(len(ids), size=(min(100,REPEATS-i),len(ids)))
        pieces.append(sums[index].sum(axis=1)/widths[index].sum(axis=1)[:,None])
    return np.vstack(pieces)


def compare(labels: list, hits: np.ndarray, samples: np.ndarray, table: dict) -> int:
    """Verify all contrasts, including first/second-stage and camera interactions."""
    check(all("ring_minus_"+k in table for k in labels if k!="ring"), "Unreported primary control")
    lookup = {name:i for i,name in enumerate(labels)}
    for name, value in table.items():
        if name=="feedback_interaction":
            pos,neg = ("ring","ring_adjoint"), ("ring_off","ring_feedback")
        elif name=="camera_interaction":
            pos,neg = ("local_ring","direct"),("local_direct","ring")
        else:
            a,b = name.split("_minus_")
            pos,neg = (a,), (b,)
        delta = sum(hits[lookup[m]].astype(int) for m in pos)-sum(hits[lookup[m]].astype(int) for m in neg)
        n = delta.sum(axis=0)
        dist = sum(samples[:,lookup[m]] for m in pos)-sum(samples[:,lookup[m]] for m in neg)
        interval = np.percentile(dist,[2.5,97.5])
        p = sum(abs(np.dot(n,t))>=abs(n.sum()) for t in product([-1,1],repeat=3))/8
        check(value["net"]==n.sum() and value["per_weight"]==n.tolist() and value["p"]==p
              and abs(value["difference"]-delta.mean())<1.e-14
              and np.max(np.abs(interval-value["interval"]))<1.e-12, "Different contrast "+name)
        if len(pos)==1:
            passed = hits[lookup["direct"]].astype(bool)
            check(value["rescued"]==(delta>0).sum() and value["lost"]==(delta<0).sum()
                  and delta[passed].sum()==value["among_direct_success"]
                  and delta[~passed].sum()==value["among_direct_fail"], "Unpaired rescue counts")
    return len(table)


def verify_panel(study: str, backend: str) -> tuple[Path,dict]:
    root, record, cfg, result, panels = inputs(study,backend)
    labels = list(cfg["controls"])
    check(len(labels)==(21 if study=="temporal_world" else 11)
          and set(labels)==set(result["counts"]), "Unknown controls")
    gen = np.random.default_rng(SEED)
    summary, all_phases, samples = {}, [], []
    total = 0
    for task in cfg["tasks"]:
        rows = panels[task]
        reported = result["tasks"][task]
        states = np.empty((len(labels),300,3),dtype=np.int8)
        duration = np.zeros(len(labels),dtype=int)
        issued = np.zeros((len(labels),2,5),dtype=int)
        origins = []
        for j,e in enumerate(DRAWS):
            start = rows[f"{task}-s0-e{e}"]["starts"]
            check(np.asarray(start).shape==(100,2), "Missing starts")
            origins.extend(start)
            for k,w in enumerate(WEIGHTS):
                cell = rows[f"{task}-s{w}-e{e}"]
                check(cell["starts"]==start and set(cell["summary"])==set(labels), "Unpaired start")
                raw = cell["summary"]
                p = {key:phases(m) for key,m in raw.items()}
                for i,key in enumerate(labels):
                    states[i,100*j:100*(j+1),k] = p[key]
                    duration[i] += sum(raw[key]["stops"])
                    issued[i,0] += action(raw[key]["vs_direct"],p[key],p["direct"])
                    issued[i,1] += action(raw[key]["ring_minus"],p["ring"],p[key])
                    if cfg["controls"][key]["first"]=="ring":
                        check(np.array_equal(p[key]==0,p["ring"]==0), "Inconsistent prefix")
        hits = states<2
        ids = np.asarray(origins)[:,0]
        check(reported["size"]==900 and reported["unique_sources"]==len(set(ids.tolist()))
              and reported["unique_origins"]==len(set(map(tuple,origins))), "Different source population")
        c = {}
        for i,key in enumerate(labels):
            row = reported["arms"][key]
            check(row["count"]==hits[i].sum() and row["per_weight"]==hits[i].sum(0).tolist()
                  and row["prefix"]==np.sum(states[i]==0) and row["steps"]==duration[i]
                  and row["issued_change"]==issued[i,0,0] and row["ring_changed"]==issued[i,1,0]
                  and row["above"]==issued[i,1,2], "Changed task-level result")
            c[key] = dict(vs_direct=issued[i,0].tolist(), ring_minus=issued[i,1].tolist())
        trials = resample(hits,ids,gen)
        total += compare(labels,hits,trials,reported["contrasts"])
        all_phases.append(states)
        samples.append(trials)
        summary[task] = dict(commands=c, times={m:crossings(states[i],states[labels.index("ring")])
                                              for i,m in enumerate(labels)})
    states = np.concatenate(all_phases,axis=1)
    hits = states<2
    check(all(hits[i].sum()==result["counts"][m] for i,m in enumerate(labels)), "Changed across-task sum")
    total += compare(labels,hits,np.mean(samples,axis=0),result["macro"])
    macro = {k:dict(per_weight=hits[i].sum(0).tolist(), prefix=int((states[i]==0).sum()),
                    table=crossings(states[i],states[labels.index("ring")]))
             for i,k in enumerate(labels)}
    payload = dict(study=study,backend=backend, inputs=record,code=sha(Path(__file__)),
                   tests=sha(ROOT/"test_mqr_jepa_temporal_counts.py"),contrasts_checked=total,
                   columns=["issued","post_clamp","above_1e-4","first_1","first_26"],
                   times=["hit_1_25","hit_26_50","miss"], tasks=summary, macro=macro)
    return root,payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",choices=BRANCHES,required=True)
    p.add_argument("--backend",choices=BACKENDS,required=True)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    root,record = verify_panel(args.study,args.backend)
    out = root/"recount.json"
    def commit(path,value):
        if path.exists():
            check(read(path)==value,"Recount changed")
        else:
            with path.open("x") as f:
                json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
                f.write("\n")
    if args.verify:
        check(read(out)==record,"Recount mismatch")
        commit(out.with_suffix(".verified.json"),dict(record=sha(out)))
    else:
        commit(out,record)
    print("Verified released table",args.study,args.backend,record["contrasts_checked"],flush=True)


if __name__=="__main__":
    main()
