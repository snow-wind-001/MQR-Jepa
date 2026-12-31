"""Count decisions starting at step 31 on all independently reproduced context panels."""
from __future__ import annotations

import argparse
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_context as audit
from analysis import mqr_jepa_temporal_table as stats
from analysis.mqr_jepa_intact_audit import check, read

trial,sha = audit.run,audit.sha
SCOPES = ("planar","nvidia","cube")


def verified(path: Path) -> dict:
    check(read(path.with_suffix(".verified.json"))==dict(record=sha(path)), "Incomplete panel")
    return read(path)


def contrast(first: dict, other: dict, log: dict) -> dict:
    """Recount transitions on common command prefixes. All 100 rows stay in the denominator."""
    s,t = [np.asarray(row["stops"]) for row in (first,other)]
    a,b = [np.asarray(row["hits"]) for row in (first,other)]
    altered = np.asarray(log["first"])
    peak = np.asarray(log["peak"])
    check(all(x.shape==(100,) for x in (s,t,a,b,altered,peak)) and np.isfinite(peak).all()
          and all(np.isin(x,[0,1]).all() for x in (a,b)) and np.min(peak)>=0,"Incomplete decision vector")
    check(all(np.issubdtype(x.dtype,np.integer) for x in (s,t,altered)) and
          all(np.all((1<=z)&(z<=50)&((z==50)|(h==1))) and row["count"]==int(h.sum())
              for z,h,row in ((s,a,first),(t,b,other))),"Invalid first hit")
    changed = peak>0.
    eligible = np.minimum(s,t)>30
    check(np.all((~changed & (altered==0)) | (changed & (altered>=31) & (altered<=np.minimum(s,t))))
          and np.all(changed | ((a==b)&(s==t))) and
          np.array_equal(s<=30,t<=30),"Causal ordering or common prefix violated")
    d = a.astype(int)-b.astype(int)
    checks = dict(rescued=int((d>0).sum()),lost=int((d<0).sum()),net=int(d.sum()),
                  post_clamp=int(changed.sum()),above=int((peak>1.e-4).sum()))
    check(all(log[k]==v for k,v in checks.items()) and
          checks["post_clamp"]<=log["issued"]<=int(eligible.sum()),"Invalid transition summary")
    return dict(**checks,issued=int(log["issued"]),alive=int(eligible.sum()),
                earlier=int((s<t).sum()),later=int((s>t).sum()),different_stop=int((s!=t).sum()),
                alive25=int((s>25).sum()),at30=int((s<=30).sum()))


def expected_design(scope: str) -> dict:
    """Verify the NVIDIA PCI mapping in the same isolated EGL runtime as its original replay."""
    if scope != "nvidia":
        return trial.design(os.environ["CUDA_VISIBLE_DEVICES"], scope, False)
    driver = trial.clips.HOME/"graphics-570.144"
    env = os.environ.copy()
    env["MUJOCO_EGL_DEVICE_ID"] = "3"
    env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(driver/"10_nvidia.json")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(driver), env.get("LD_LIBRARY_PATH")]))
    script = ("import os, json; from experiments import mqr_jepa_context as trial; "
              "print(json.dumps(trial.design(os.environ['CUDA_VISIBLE_DEVICES'], 'nvidia', False)))")
    output = subprocess.check_output([sys.executable, "-c", script], cwd=ROOT, env=env, text=True)
    return json.loads(output.strip().splitlines()[-1])


def panel(scope: str) -> dict:
    folder,_ = trial.paths(scope,False)
    path = folder/"design.json"
    design = expected_design(scope)
    submitted,scores = [verified(folder/(k+".json")) for k in ("submitted","outcomes")]
    check(read(path)==design and sha(path)==submitted["design"] and
          sha(folder/"submitted.json")==scores["source"] and
          scores["batches"].keys()==submitted["batches"].keys(),"Broken provenance chain")
    weights = [3072] if scope=="cube" else [0,42,3072]
    tasks = {"planar":["tworoom","pusht","reacher"],"nvidia":["reacher"],"cube":["cube"]}[scope]
    records,checks = {},{}
    for task,w in product(tasks,weights):
        e = {"tworoom":32223,"pusht":32223,"reacher":34031,"cube":32171}[task]
        key = f"{task}-s{w}-e{e}"
        cell = scores["batches"][key]
        records[f"{task}-s{w}-e0"] = cell
        summary = cell["summary"]
        check(set(summary)==set(audit.METHODS) and len(cell["starts"])==100,
              "Incomplete matched panel")
        for name,r in summary.items():
            a = contrast(r,summary["direct"],r["vs_direct"])
            b = contrast(summary["ring"],r,r["ring_minus"])
            checks.setdefault(name,[]).append(dict(vs_direct=a,ring_minus=b))
    check(len(records)==len(scores["batches"]),"Extra cells")
    aggregate = {name:{side:{k:sum(v[side][k] for v in rows) for k in rows[0][side]}
                       for side in ("vs_direct","ring_minus")} for name,rows in checks.items()}
    results = stats.table(records,tasks,weights,[0],list(audit.METHODS))
    for name,total in aggregate.items():
        for field,first,other in (("vs_direct",name,"direct"),("ring_minus","ring",name)):
            check(total[field]["net"]==results["counts"][first]-results["counts"][other],
                  "Mismatched count totals")
    # Each task uses one draw. Replace the common indexing token with actual evaluation keys.
    results.pop("draws")
    return dict(**results, keys=sorted(scores["batches"]),totals=aggregate,
                input=sha(folder/"outcomes.json"),design=sha(path))


def main(verify: bool) -> None:
    paths = (Path(__file__),Path(stats.__file__),Path(audit.__file__),Path(trial.__file__))
    result = dict(code={str(p.relative_to(ROOT)):sha(p) for p in paths},
                  panels={scope:panel(scope) for scope in SCOPES})
    out = trial.OUT/"counts.json"
    trial.clips.save(out,result,verify)
    if verify:
        trial.clips.save(out.with_suffix(".verified.json"),dict(record=sha(out)),False)
    print("Verified context decision tables",len(SCOPES))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    main(cli.parse_args().verify)
