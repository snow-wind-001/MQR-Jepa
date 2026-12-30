"""Post-hoc first-hit decomposition for fully certified temporal development runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_reference as ref
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_temporal_replan as fork

prior, sha = fork.prior, fork.sha


def released(root: Path) -> tuple[dict, dict, dict]:
    """Verify both receipts and their dependency before opening either result."""
    files = {key:root/(key+".json") for key in ("submitted","outcomes")}
    hashes = {k:sha(v) for k,v in files.items()}
    for k,p in files.items():
        check(read(p.with_suffix(".verified.json")) == {"record":hashes[k]}, "Missing receipt "+k)
    data = read(files["outcomes"])
    manifest = read(files["submitted"])
    check(data["source"] == hashes["submitted"] and manifest["design"] == sha(root/"design.json"),
          "Unmatched temporal sources")
    return data,manifest,hashes


def phase(outcome: dict) -> np.ndarray:
    """Encode first hit at 1–25, first hit at 26–50 and no hit, respectively."""
    h = np.asarray(outcome["hits"], int)
    t = np.asarray(outcome["stops"], int)
    check(h.ndim == 1 and h.shape == t.shape and np.isin(h,[0,1]).all()
          and ((1 <= t) & (t <= 50) & ((t == 50) | (h == 1))).all()
          and h.sum() == outcome["count"], "Inconsistent first hits")
    return np.where(h==0, 2, (t>25).astype(int))


def cross(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Rows are the reference, columns the intervention. No post-selection on survival."""
    check(reference.shape == candidate.shape and reference.ndim == 1
          and np.isin([reference,candidate], [0,1,2]).all(), "Mismatched stopping phases")
    return np.bincount(3*reference.astype(int)+candidate.astype(int), minlength=9).reshape(3,3)


def fractions(h: np.ndarray, g: np.ndarray) -> dict:
    """Per-trajectory energy fractions of centered unit states and constant block gradients."""
    check(h.ndim == g.ndim == 3 and h.shape[:2] == g.shape[:2] and h.shape[1] == 5
          and np.allclose(np.linalg.norm(h,axis=2), 1., rtol=0., atol=1.e-12),
          "Non-unit memory or mismatched derivative")
    energy = np.sum(g*g, axis=(1,2))
    effect = 5.*np.square(g.mean(1)).sum(1)
    diversity = np.square(h-h.mean(1,keepdims=True)).sum((1,2))/5.
    return dict(constant_fraction=(effect[energy>0.]/energy[energy>0.]).tolist(),
                null_gradients=int((energy==0.).sum()), centered=diversity.tolist())


def evaluate(scope: str) -> dict:
    folder, cache = prior.root("planar" if scope=="nvidia" else scope,False)
    one, source, a = released(folder)
    two, _, b = released(fork.root(scope,False)[0])
    result = {}
    for task,w in fork.grid(scope,False):
        base,_,seen,u = prior.starts(task,w,scope=="nvidia")
        key = fork.kernel.name(task,w,base["eval_seed"])
        first, second = one["cells"][key], two["batches"][key]
        check(first["starts"] == second["starts"] == base["starts"], "Unpaired starts")
        times = {m:phase(data) for m,data in second["summary"].items()}
        check(set(times) == set(fork.ARMS), "Incomplete replan")
        for label, variant in fork.ARMS.items():
            prefix = first["summary"][variant.first]
            late = second["summary"][label]
            check(np.array_equal(prefix["hits"],times[label] == 0)
                  and np.array_equal(prefix["stops"],np.minimum(late["stops"],25)),
                  "Not the original prefix")
        check(all(np.array_equal(times[k]==0,times["ring"]==0)
                  for k,v in fork.ARMS.items() if v.first=="ring"), "Mixed surviving episodes")
        states = ref.prefix_features(seen[:,[0,2,3,4,5,6]],u,"ring")
        grad = fork.clips.load(cache/key/"ring/gradient.npy",source["batches"][key]["ring"]["gradient"])
        g = grad.astype(float).reshape(len(u),5,5,-1).mean(2)
        tables = {m:cross(x,times["ring"]).tolist() for m,x in times.items()}
        result[key] = dict(tables=tables, geometry=fractions(states,g))
    check(set(two["batches"]) == set(result), "Missing cells")
    return dict(scope=scope, prefix=a,replan=b, cells=result,
                code=sha(Path(__file__)), row_order=["hit_1_25","hit_26_50","miss"],
                column_order=["hit_1_25","hit_26_50","miss"], candidate="ring")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=["planar","nvidia","cube"],default="planar")
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    data = evaluate(args.scope)
    path = prior.OUT/("attribution-"+args.scope+".json")
    fork.clips.save(path,data,args.verify)
    if args.verify:
        for method in ("direct","first_ring","adjoint","ring_off","swap","sum"):
            print(method,np.sum([r["tables"][method] for r in data["cells"].values()],axis=0).tolist())
    print("Verified temporal attribution",args.scope,len(data["cells"]))
