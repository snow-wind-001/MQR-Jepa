"""Independent QR and ellipsoid checks of distance protection on the released visual paths."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_causal_rotation as previous
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_trajectory_guard as run

guard,old = run.guard,run.old
OUTPUT = old.frames.OUT/"trajectory_guard_checked.json"
PAIRS = np.triu_indices(6,1)


def norms(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x,axis=-1)


def distances(x: np.ndarray) -> np.ndarray:
    a = np.concatenate((np.zeros_like(x[:,:1]),x),1)
    return norms(a[:,PAIRS[0]]-a[:,PAIRS[1]])


def reflect(x: np.ndarray, target: np.ndarray, rho: float, limit: int) -> tuple:
    """Recover directions from thin QR and the remaining metric from the SVD of earlier columns."""
    n,t,d = x.shape
    q,r = np.linalg.qr(x.transpose(0,2,1),mode="reduced")
    coef = np.diagonal(r,axis1=1,axis2=2)
    axes = q.transpose(0,2,1)*np.where(coef<0.,-1.,1.)[:,:,None]
    active = np.logical_and.accumulate(abs(coef)>1.e-10*np.maximum(1.,norms(x)),axis=1)
    active[:,limit:] = False
    axes = axes*active[:,:,None]
    updates = np.zeros_like(x)
    status = np.zeros((n,t,2),bool)
    outputs = []
    for j in range(t):
        inner = (axes*x[:,j:j+1]).sum(2)
        base = x[:,j]+np.einsum("bi,bid->bd",inner,updates)
        if j<limit:
            ok = active[:,j]
            status[:,j,0] = ~ok
            v = (target[:,j]-base)/np.where(ok,inner[:,j],1.)[:,None]
            v[~ok] = 0.
            if j:
                _,s,basis = np.linalg.svd(updates[:,:j],full_matrices=False)
                weights = (v[:,None]*basis).sum(2)
                residual = v-np.einsum("bi,bid->bd",weights,basis)
                costs = (norms(residual)/rho)**2+np.sum(weights**2/(rho**2-s**2),axis=1)
            else:
                costs = (norms(v)/rho)**2
            length = np.sqrt(costs)
            status[:,j,1] = length>.98
            updates[:,j] = v*(.98/np.maximum(length,.98))[:,None]
        outputs.append(x[:,j]+np.einsum("bi,bid->bd",inner,updates))
    return np.stack(outputs,1),axes,updates,status


def gram(x: np.ndarray) -> np.ndarray:
    return x@x.transpose(0,2,1)


def verify(x: np.ndarray, target: np.ndarray, result: np.ndarray, status: np.ndarray,
           rho: float, limit: int) -> dict:
    rebuilt,u,c,flags = reflect(x,target,rho,limit)
    error = abs(result-rebuilt).max()
    check(error<2.e-6 and np.array_equal(status,flags),"Non-causal output or different bound")
    valid = (np.arange(5)<limit) & ~flags[:,:,0]
    ortho = float(np.max(np.abs(gram(u)-np.eye(5)*valid[:,None,:])))
    spectral = float(np.sqrt(np.linalg.eigvalsh(gram(c))[:,-1].max()))
    check(ortho<1.e-12 and spectral<=rho+1.e-12,"Invalid linear operator")
    final = x+((x@u.transpose(0,2,1))@c)
    residual = float(norms(rebuilt-final).max())
    check(residual<1.e-10,"Later writes changed a previous point")
    raw = gram(x)
    new = gram(final)
    low = np.linalg.eigvalsh(new-(1.-rho)**2*raw)[:,0]
    high = np.linalg.eigvalsh((1.+rho)**2*raw-new)[:,0]
    check(min(low.min(),high.min())>=-1.e-9,"Gram limit breached")
    d = distances(x)
    after = distances(result)
    difference = np.concatenate((np.zeros((len(x),1)),norms(result-final)),1)
    budget = difference[:,PAIRS[0]]+difference[:,PAIRS[1]]
    check(np.all(after+budget+1.e-10 >= (1.-rho)*d) and np.all(after-budget-1.e-10 <= (1.+rho)*d),
          "Unexplained pairwise distortion")
    meaningful = d>1.e-8
    ratio = after[meaningful]/d[meaningful]
    check(len(ratio)>0,"Empty motion batch")
    return dict(orthogonality=ortho,max_effect=spectral,submitted_error=residual,
                element_error=float(error),point_error=float(difference.max()),
                gram_min=float(min(low.min(),high.min())),frozen_positions=int(flags[:,:,0].sum()),
                written=int(valid.sum()),clipped=int(flags[:,:,1].sum()),tiny=int((~meaningful).sum()),
                min_ratio=float(ratio.min()),max_ratio=float(ratio.max()),
                tiny_max_abs_gap=float(abs(after[~meaningful]-d[~meaningful]).max(initial=0.)))


def validate(data: dict, parent: dict, new: dict) -> dict:
    x0 = data["start"][100:].astype(float)
    base = parent["forecast"].astype(float)-x0[:,None,None]
    pred = new["forecast"].astype(float)-x0[:,None,None]
    check(np.array_equal(base[:,:,:4],pred[:,:,:4]),"Reference forecasts changed")
    actor_diff = float(abs(parent["action"][:,:,:4]-new["action"][:,:,:4]).max())
    check(actor_diff<1.e-5,"Original actor reference changed")
    x = base[:,:,0]
    a = base[:,:,2]-x
    clip = np.minimum(1.,.5*norms(x)/np.maximum(norms(a),1.e-30))
    check(abs(pred[:,:,4]-x-clip[:,:,None]*a).max()<2.e-6 and
          abs(pred[:,:,5]-x-.5*a).max()<2.e-6,"Pointwise correction mismatch")
    tests = {}
    for i,(mode,(source,rho,limit)) in enumerate(guard.VARIANTS.items()):
        tests[mode] = verify(x,base[:,:,old.NAMES.index(source)],pred[:,:,guard.NAMES.index(mode)],
                             new["status"][:,:,i],rho,limit)
    return dict(actor_diff=actor_diff,validation=tests)


def content(data: dict, new: dict, w: np.ndarray, lift: np.ndarray) -> tuple[dict,dict]:
    valid = data["valid"][100:,-1]
    start = data["start"][100:][valid].astype(float)
    all_p = new["forecast"].astype(float)-data["start"][100:,None,None].astype(float)
    p = all_p[valid]
    y = np.concatenate((start[:,None],data["observed"][100:][valid]),1)-start[:,None]
    def votes(x,obs):
        d = np.square(x[:,:,:,None]-obs[:,None,None]).sum(-1)
        true = np.eye(6)[1:]
        best = d==d.min(3,keepdims=True)
        return (best*true[None,:,None,:]).sum(3)/best.sum(3)
    motor = votes(p@w,y@w)
    residual = votes(p-(p@w)@lift,y-(y@w)@lift)
    score = votes(p,y)
    j = guard.NAMES.index("guard")
    change = score[:,:,j]-score[:,:,2]
    source = distances(all_p[:,:,0])
    low = (distances(all_p[:,:,2])<.5*source)&(source>1.e-8)
    after = (distances(all_p[:,:,j])<.5*source)&(source>1.e-8)
    info = dict(wins=int((change>0.).sum()),losses=int((change<0.).sum()),
                matched=int(change.size),net=float(change.sum()),pairs=int(source.size),
                compressed=int(low.sum()),avoided=int((low&~after).sum()),introduced=int((~low&after).sum()))
    return dict(motor=motor.mean(1),residual=residual.mean(1)),info

def run_all(verify_only: bool) -> None:
    record,source,motion = [read(f) for f in (run.OUTPUT,old.OUTPUT,old.motion.OUTPUT)]
    check(record["code"]==run.versions() and record["methods"]==list(guard.NAMES)
          and source["code"]==old.versions(),"Changed input")
    inputs = old.prior.inputs()[0]
    logs,panels = {},{}
    for panel in ("validation","replication"):
        weights = {}
        for w in TRAIN:
            scores = []
            channel = source["channels"][str(w)]["covariance"]
            decoder,lift = np.array(channel["w"]),np.array(channel["lift"])
            for key,row in sorted(record["records"].items()):
                if row["panel"]!=panel or row["weight"]!=w:
                    continue
                meta = inputs[key]
                data = old.enc.load(key,meta)
                slots,commands = old.signed.before(key,data,meta)
                parent = run.backend.cached(old.CACHE,key,source["records"][key]["arrays"],("forecast","action","target"))
                new = run.backend.cached(run.CACHE,key,row["arrays"],("forecast","action","status"))
                check(row["sizes"]=={k:2*r*8*192*len(slots) for k,(_,_,r) in guard.VARIANTS.items()}
                      and w==meta["weight"] and panel==meta["panel"],"Incorrect slot storage or weights")
                logs[key] = validate(data,parent,new)
                entry = read(old.frames.DEV/old.frames.PANELS[panel][0]/(key+"-identity.json"))
                steps = np.asarray(entry["trace"]["live_steps"])[slots]
                table = previous.measure(data,new,parent["target"],steps,commands[100:],decoder,
                                         motion["thresholds"][str(w)])
                additional,logs[key]["effect"] = content(data,new,decoder,lift)
                scores.append({**table,**additional})
                print("Checked trajectory guard",key,flush=True)
            check(len(scores)==6,"Incomplete evaluation")
            pooled = {}
            for label in scores[0]:
                a = np.concatenate([s[label] for s in scores])
                check(len(a)>0 and np.isfinite(a).all(),"Invalid subset")
                pooled[label] = dict(count=len(a),scores=dict(zip(guard.NAMES,a.mean(0).tolist(),strict=True)))
            weights[str(w)] = pooled
        macro = {k:{m:float(np.mean([r[k]["scores"][m] for r in weights.values()])) for m in guard.NAMES}
                 for k in weights["0"]}
        checks = {}
        for k in ("action","endpoint","temporal","motion"):
            for arm in guard.REFERENCES:
                old_key = "action_cosine" if k=="motion" else k
                check(abs(macro[k][arm]-source["panels"][panel]["macro"][old_key][arm])<1.e-6,
                      "Changed parent score")
            original,adjusted = macro[k]["frozen"],macro[k]["guard"]
            checks[k] = adjusted<original if k in ("action","endpoint") else adjusted>=original
        panels[panel] = dict(weights=weights,macro=macro,checks=checks)
    check(len(logs)==36,"Incomplete audit")
    output = dict(code=old.e1.sha256_file(Path(__file__)),parent=old.e1.sha256_file(run.OUTPUT),
                  panels=panels,diagnostics=logs,fork=all(all(t["checks"].values()) for t in panels.values()))
    old.frames.save(OUTPUT,output,verify_only)
    print("Verified trajectory guard evidence",len(logs))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    run_all(parser.parse_args().verify)
