"""Fixed-horizon content tests against another source, including matched actuator paths."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_predictions as forecast
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read

run,ref,sha = forecast.run,forecast.ref,forecast.sha
OUT = run.OUT/"content.json"
STEPS = (0,2,4)


def pairing(physical: np.ndarray) -> dict:
    """A source cannot be its own neighbor. Only the supplied prefix enters distances."""
    check(len(physical)>=2 and np.isfinite(physical).all(),"Too few distinct origins")
    x = physical.reshape(len(physical),-1).astype(float)
    matrix = cdist(x,x,metric="sqeuclidean")
    np.fill_diagonal(matrix,np.inf)
    closest = matrix.argmin(1)
    rows = np.arange(len(x))
    required = np.square(x-x[closest]).sum(1)
    check((closest!=rows).all() and np.allclose(matrix[rows,closest],required,rtol=1.e-12,atol=1.e-12),
          "Incorrect physical pairing")
    return dict(next=np.roll(rows,-1),matched=closest)


def win(diff: np.ndarray,left: np.ndarray) -> dict:
    tol = 1.e-12*(1.+left)
    tie = abs(diff)<=tol
    return dict(strict=diff>tol,tie=tie,credit=(diff>tol)+.5*tie)


def content(prediction: np.ndarray,target: np.ndarray,peers: dict) -> dict:
    """Compute individual and joint nearest assignments at exactly the same delay."""
    n = len(target)
    check(prediction.shape==target.shape==(n,4) and np.isfinite([prediction,target]).all(),
          "Mismatched relative endpoints")
    dist = cdist(prediction,target,metric="sqeuclidean")
    i = np.arange(n)
    own = dist[i,i].copy()
    check(np.allclose(own,np.square(prediction-target).sum(1),atol=1.e-12,rtol=1.e-12),"Bad orientation")
    out = {}
    for tag,j in peers.items():
        check(j.shape==i.shape and (j!=i).all() and (j>=0).all() and (j<n).all(),"Invalid partner")
        alternative = dist[i,j]
        paired = own+own[j]
        joint = alternative+dist[j,i]-paired
        dot = 2.*np.einsum("ij,ij->i",prediction-prediction[j],target-target[j])
        check(np.allclose(dot,joint,atol=1.e-11,rtol=1.e-11),"Wrong paired assignment")
        for name,d,loss in (("single",alternative-own,own),("pair",joint,paired)):
            out.update({tag+"_"+name+"_"+m:x for m,x in win(d,loss).items()})
    np.fill_diagonal(dist,np.inf)
    out["top1"] = win(dist.min(1)-own,own)["strict"]
    return out


def spectrum(y: np.ndarray) -> dict:
    """Effective rank of the centered covariance, with rank zero for a constant template."""
    check(y.ndim==2 and y.shape[1]==4 and np.isfinite(y).all(),"Expected four coordinates")
    if len(y)<2:
        return dict(rank=None,variance=None)
    centered = y.astype(float)-y.mean(0,dtype=float)
    s = np.linalg.svd(centered,compute_uv=False)**2/len(y)
    total = float(s.sum())
    p = s[s>0.]/total if total>1.e-24 else np.array([])
    return dict(rank=float(np.exp(-(p*np.log(p)).sum())) if len(p) else 0.,
                variance=total if len(p) else 0.)


def aggregate(summaries: dict,where: np.ndarray) -> dict:
    """Average over available windows of one source first and then over sources."""
    output = {}
    for k,array in summaries.items():
        group = np.where(where,array,0.).sum(1)
        n = where.sum(1)
        use = n>0
        output[k] = float((group[use]/n[use]).mean()) if use.any() else None
    return output


def panel(x: dict,predictions: dict,t: int) -> dict:
    n = len(x["truth"])//5
    complete = x["valid"].all(1).reshape(n,5)
    moving = forecast.moving(x["truth"],x["valid"]).reshape(n,5)
    subsets = {"all":complete,"moving":complete&moving}
    data = {k:dict(sources=int(mask.any(1).sum()),windows=int(mask.sum()),methods={})
            for k,mask in subsets.items()}
    data["partners"] = []
    outcomes = {}
    spectra = {k:{} for k in subsets}
    for j in range(5):
        rows = np.flatnonzero(complete[:,j])
        index = rows*5+j
        check(len(rows)>1,"Not enough complete candidates for retrieval")
        choices = pairing(x["geometry"][index,:t+1])
        data["partners"].append({k:digest(np.column_stack([rows,rows[v]])) for k,v in choices.items()})
        truth = x["truth"][index,t]
        for key,pred in predictions.items():
            y = pred[index,t]
            fields = content(y,truth,choices)
            dest = outcomes.setdefault(key,{})
            for k,value in fields.items():
                if k not in dest:
                    dest[k] = np.zeros((n,5),dtype=float)
                dest[k][rows,j] = value
            for name,mask in subsets.items():
                use = mask[rows,j]
                spec = spectrum(y[use])
                denominator = spectrum(truth[use])["variance"]
                spec["ratio"] = spec["variance"]/denominator if denominator else None
                spectra[name].setdefault(key,[]).append(spec)
    for name,mask in subsets.items():
        for key,fields in outcomes.items():
            item = aggregate(fields,mask)
            details = spectra[name][key]
            for m in ("rank","variance","ratio"):
                valid = [y[m] for y in details if y[m] is not None]
                item[m] = float(np.mean(valid)) if valid else None
            item["by_window"] = details
            data[name]["methods"][key] = item
        baseline = data[name]["methods"]["stationary"]
        if mask.any():
            check(baseline["matched_pair_tie"]==baseline["next_pair_tie"]==1.
                  and baseline["rank"]==0.,"A constant template won a two-source matching trial")
    return data


def comparisons(records: dict) -> dict:
    signs = np.array(list(product((-1.,1.),repeat=len(TRAIN))))
    paired = {}
    for t in STEPS:
        start = [records[str(w)][str(t+1)] for w in TRAIN]
        for group in ("moving","all"):
            entries = [row[group]["methods"] for row in start]
            out = paired[group+"_"+str(t+1)] = {}
            for name in entries[0]:
                if name=="ring":
                    continue
                effects = out[name] = {}
                for k in ("matched_pair_credit","next_pair_credit","matched_single_credit","top1"):
                    if any(d["ring"][k] is None or d[name][k] is None for d in entries):
                        effects[k] = None
                        continue
                    d = np.array([item["ring"][k]-item[name][k] for item in entries])
                    effects[k] = dict(mean=float(d.mean()),by_weight=d.tolist(),
                                      p=float((abs(signs@d)>=abs(d.sum())-1.e-12).mean()))
    return paired


def version() -> dict:
    files = (Path(__file__),ROOT/"test_mqr_jepa_object_content.py",
             ROOT/"analysis/mqr_jepa_object_content_protocol.md",forecast.OUT,run.OUT/"predictions.json")
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def audit(verify: bool) -> None:
    source,_,_,signed = forecast.inventory()
    check(read(forecast.OUT)["inputs"]==sha(run.OUT/"predictions.json"),"Unverified relative forecasts")
    result = dict(design=version(),weights={})
    response = run.trained.motion.inputs()["coefficients"]["boundary"]
    for w in TRAIN:
        arrays = run.trained.episode_arrays(w,"evaluation",source)
        raw = run.fit.retrieve(run.path(w,"teacher"),signed["records"][str(w)]["teacher"])
        x = ref.assemble(*arrays,response)
        check(np.array_equal(raw["valid"],ref.valid(x["teacher"])),"Different observed frames")
        values = {k:raw[k+"_pose"].astype(float) for k in run.BRANCHES}
        values.update(stationary=np.zeros_like(x["truth"]),truth=x["truth"])
        result["weights"][str(w)] = {str(t+1):panel(x,values,t) for t in STEPS}
        print("Reconstructed cross-source diagnostics",w,flush=True)
    result["ring_minus"] = comparisons(result["weights"])
    check(version()==result["design"],"Changed content inputs")
    run.clips.save(OUT,result,verify)
    print("Verified same-horizon content",len(TRAIN),len(STEPS),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    audit(parser.parse_args().verify)
