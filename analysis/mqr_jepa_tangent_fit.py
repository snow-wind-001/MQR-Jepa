"""Verify derivative training exposure, coefficients, objectives and independent endpoint readouts."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_reference as geo
from analysis import mqr_jepa_state_reference as replay
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import signed,sha
from experiments import mqr_jepa_tangent_fit as run


def actuator(img: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Explicit least-squares design using the true frame spacing and observed endpoints."""
    values,expected = [],[]
    for a in range(1,6):
        for b in range(a+1,a+6):
            ok = (img[:,a,0,7]>0)&(img[:,b,0,7]>0)
            shift = u[:,5*a:5*b].sum(1)
            boundary = u[:,5*a-1]-u[:,5*b-1]
            values.append(np.column_stack((shift[ok].ravel(),boundary[ok].ravel())))
            expected.append((img[ok,b,0,:2]-img[ok,a,0,:2]).ravel())
    return np.linalg.lstsq(np.vstack(values),np.concatenate(expected),rcond=None)[0]


def paired(x: dict, coeff: np.ndarray) -> dict:
    n = len(x["last"])
    watch = [0,2,3,4]
    features = np.zeros((n,3,5,22))
    valid = np.zeros((n,3,5),bool)
    target = np.zeros((n,3,5,4))
    for a in range(3):
        p = geo.inputs(x["initial"],x["last"],x["actions"][:,a],*coeff)
        features[:,a] = np.where(geo.valid(x["initial"])[:,None,None],p,0.)
        y,m = geo.relative(x["initial"],x["observed"][:,a])
        ok = m & x["present"][:,a]
        target[:,a,watch] = np.where(ok[...,None],y,0.)
        valid[:,a,watch] = ok
    dz = np.diff(np.concatenate((x["start"][:,None],x["nominal"]),1),axis=1)
    return dict(geometry=features,truth=target,valid=valid,increments=dz)


def blank(y: np.ndarray, valid: np.ndarray, beta: float) -> float:
    if not valid.any():
        return 0.
    v = abs(y[valid].astype(float))
    return float(np.where(v<beta,.5*v**2/beta,v-.5*beta).mean())


def initial_loss(x: dict, y: dict, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    available = x["valid"].any(1)
    row = np.flatnonzero(available)[i]
    ordinary = blank(x["truth"][row],x["valid"][row],.25)
    paired_pose = blank(y["truth"][j],y["valid"][j],.25)
    delta = .5*(y["truth"][j,1]-y["truth"][j,2])
    ok = y["valid"][j,1]&y["valid"][j,2]
    response = np.mean([blank(delta[:,t],ok[:,t],.05) for t in (0,2,3,4)])
    return np.array([ordinary,paired_pose,response])


def rebuild(record: dict, key: str, cache: Path, sample: dict, index: np.ndarray,
            first: np.ndarray) -> dict:
    weights = run.archive.retrieve(cache/key/"net.npz",record["final"])
    trace = run.archive.retrieve(cache/key/"logs.npz",record["logs"])["trace"]
    check(trace.shape==(len(index),5) and np.isfinite(trace).all()
          and np.allclose(trace[0,:3],first,rtol=1.e-5,atol=2.e-7)
          and (trace[:,:3]>=0.).all(),"Wrong initial loss, units or update count")
    total = trace[:,0]+.5*trace[:,1]+(0. if record["name"]=="uniform" else 1.)*trace[:,2]
    check(np.array_equal(total,trace[:,3]),"Changed loss weights")
    initial = run.state.build(record["info"]["weight"],record["kind"],record["info"]["scale"],"cpu")
    check(run.archive.hashes(initial)==record["initial"] and not initial.output.weight.count_nonzero()
          and all(record["initial"][k]!=record["final"][k] for k in
                  ("angle.weight","output.weight","cell.weight_ih")),"Missing recurrent update")
    initial.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    net = initial.double().requires_grad_(False).eval().cuda()
    path = sample["geometry"][:16].reshape(-1,5,22)
    dz = np.repeat(sample["increments"][:16],3,axis=0)
    pred = replay.forward(weights,record["kind"],path,dz)
    u,v = (torch.from_numpy(a).double().cuda() for a in (path,dz))
    actual = net(u,v)
    fast = run.model.training_pose(net,u,v,u.new_tensor([1.,0.]),u.new_tensor([1.,-1.]))
    check(torch.equal(fast,actual.pose),"Training and inference forward differ")
    errors = [float(abs(p-q.cpu().numpy()).max()) for p,q in zip(pred,actual,strict=True)]
    check(max(errors)<2.e-9,"Independent object readout mismatch")
    return dict(gap=errors,initial=trace[0].tolist(),last=trace[-1].tolist())


@torch.inference_mode()
def main() -> None:
    a,gpu = run.options(),run.archive.bind()
    bundle = run.panel(a.pilot,gpu)
    spec,inputs=bundle[:2]
    root,cache = run.paths(a.pilot)
    submitted = signed(root/"submitted.json")
    check(spec==read(root/"design.json") and sha(root/"design.json")==submitted["parent"]
          and submitted["colors"]==run.palette(inputs["support"],inputs["colors"]),
          "Different experiment spec")
    result = {}
    for w in spec["weights"]:
        raw = run.ordinary(w,bundle)
        coeff = actuator(*raw[:2])
        x = geo.assemble(*raw,coeff)
        y = paired(run.paired(w,bundle,"fit"),coeff)
        ok = x["valid"].any(1)
        scale = np.sqrt(np.mean(x["increments"][ok].astype(float)**2))
        rng = np.random.default_rng(197806+w)
        rows = rng.integers(ok.sum(),size=(spec["steps"],128))
        other = rng.integers(len(y["valid"]),size=(spec["steps"],32))
        numbers = (y["valid"][:,1]&y["valid"][:,2]).sum(0).tolist()
        first = initial_loss(x,y,rows[0],other[0])
        for name,kind in run.VARIANTS.items():
            key = f"{w}-{name}"
            file = root/(key+".json")
            record = signed(file)
            facts = record["info"]
            check(submitted["records"][key]==sha(file) and record["name"]==name
                  and record["kind"]==kind and record["parent"]==submitted["parent"]
                  and record["samples"]==[digest(rows),digest(other)] and facts["labels"]==numbers
                  and facts["weight"]==w and facts["ordinary"]==digest(ok)
                  and np.allclose(facts["motion"],coeff,rtol=0.,atol=1.e-10)
                  and abs(facts["scale"]-scale)<1.e-10
                  and facts["recordings"]==len(raw[0]) and facts["windows"]==int(ok.sum())
                  and facts["pairs"]==len(y["valid"]),"Training source or scaling mismatch")
            result[key] = rebuild(record,key,cache,y,rows,first)
        print("Rebuilt parameters and first objective",w,flush=True)
    check(set(result)==set(submitted["records"]),"Extra or dropped training arm")
    run.seal(root/"audit.json",dict(submitted=sha(root/"submitted.json"),results=result),a.verify)


if __name__=="__main__":
    main()
