"""Commit contact estimates, nominal directional derivatives and actual path differences."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_tangent_fit as train
from mqr.jepa import contact_path as cp
from mqr.jepa import paired_path_loss as model

MODES = {k:(k,"keep") for k in train.VARIANTS}
MODES.update({a:("ring",a) for a in ("reset","current","swap","no_dream")})
seal,archive = train.seal,train.archive


def paths(pilot: int) -> tuple[Path,Path]:
    a,b = train.data.paths(0)
    if pilot:
        p = b/"evaluation"/f"trial{pilot}"
        return p,p/"arrays"
    return a/"evaluation",b/"evaluation"


def sources(pilot: int, gpu: str) -> tuple:
    trial = 2 if pilot else 0
    root,cache = train.paths(trial)
    bundle = train.panel(trial,gpu)
    trained,record = signed(root/"audit.json"),signed(root/"submitted.json")
    check(trained["submitted"]==sha(root/"submitted.json") and read(root/"design.json")==bundle[0]
          and record["parent"]==sha(root/"design.json") and set(record["records"])==set(trained["results"]),
          "Missing fitted model")
    refs = (Path(__file__),Path(cp.__file__),ROOT/"analysis/mqr_jepa_tangent_eval.py",
            ROOT/"analysis/mqr_jepa_tangent_eval_protocol.md",ROOT/"test_mqr_jepa_tangent_eval.py",
            ROOT/"analysis/mqr_jepa_tangent_fit.py")
    design = dict(pilot=pilot,source=sha(root/"audit.json"),parts=["fit"] if pilot
                  else ["validation","diagnostic"],modes={k:list(v) for k,v in MODES.items()},
                  weights=bundle[0]["weights"],files={str(f.relative_to(ROOT)):sha(f) for f in refs})
    return design,bundle,root,cache,record


def restore(source: tuple, w: int, name: str) -> tuple:
    _,_,root,cache,book = source
    file = root/f"{w}-{name}.json"
    record = signed(file)
    check(book["records"][file.stem]==sha(file) and record["name"]==name and
          train.VARIANTS[name]==record["kind"] and record["info"]["weight"]==w,
          "Swapped weights")
    params = archive.retrieve(cache/file.stem/"net.npz",record["final"])
    net = train.state.build(w,record["kind"],record["info"]["scale"],"cpu")
    net.load_state_dict({k:torch.from_numpy(v) for k,v in params.items()})
    return net.eval().requires_grad_(False).double().cuda(),params,record["info"]["motion"]


def direction(paths: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
    """Project half the physical request difference into the four supported blocks."""
    if paths.ndim!=4 or paths.shape[1:]!=(3,25,2) or not torch.isfinite(paths).all():
        raise ValueError("Expected a nominal and two finite contact plans")
    change = (paths[:,1].double()-paths[:,2].double())*.5
    means = change[:,:20].reshape(-1,4,5,2).mean(2)
    flat = means.flatten(1)
    delta = cp.project(flat)
    if (delta-change).abs().max()>1.e-6:
        raise ValueError("Command perturbation outside the supported path family")
    return flat,delta


def ordinary(raw: tuple, response: cp.od.Motion) -> tuple:
    img,u,z,p = (torch.from_numpy(t).cuda() for t in raw)
    init = img[:,1:6].reshape(-1,2,9)
    a = torch.stack([u[:,i:i+25] for i in (5,10,15,20,25)],1).reshape(-1,25,2)
    obs = cp.od.trajectory(init,u[:,4:25:5].reshape(-1,2),a,response)
    path = cp.od.geometry(obs)
    dz = cp.od.increments(z.reshape(-1,192),p.reshape(-1,5,192))
    return torch.where(cp.od.observed(init)[:,None,None],path,0.).double(),dz.double()


def features(x: dict, response: cp.od.Motion) -> dict:
    """No intervention outcome images, masks, labels or simulator state."""
    initial,previous,commands,z,path = (torch.from_numpy(x[k]).cuda() for k in
                                       ("initial","last","actions","start","nominal"))
    h = initial.double()
    previous,commands = previous.double(),commands.double()
    dz = cp.od.increments(z,path).double()
    standard = all(torch.isfinite(t).all() for t in (h,previous,commands,dz))
    check(standard,"Unavailable feature")
    blocks,du = direction(commands)
    def sensor(u):
        return cp.od.geometry(cp.od.trajectory(h,previous,u,response))
    geometry = torch.stack([sensor(v) for v in commands.unbind(1)],1)
    velocity = .5*(sensor(commands[:,0]+du)-sensor(commands[:,0]-du))
    mask = cp.od.observed(h)
    return dict(p=torch.where(mask[:,None,None,None],geometry,0.),
                dp=torch.where(mask[:,None,None],velocity,0.), z=z.double(),dz=dz,initial=h,
                before=previous,actions=commands,block=blocks,valid=mask)


@torch.enable_grad()
def propose(net, method: str, x: dict, response: cp.od.Motion, scale: float) -> dict:
    """Check the derivative used by the actual constrained controller against a full JVP."""
    def predict(path):
        return net(path,x["dz"],method).pose
    center = x["p"][:,0]
    prediction,derivative = torch.autograd.functional.jvp(predict,center,x["dp"])
    # The target affects only the desired displacement, never the Jacobian.
    controller = cp.linearize(net,x["initial"],x["initial"],x["before"],x["actions"][:,0],
                              x["z"],x["dz"],response,scale,method)
    projected = (controller.derivative@(x["block"]/scale)[...,None]).squeeze(-1)
    check(torch.equal(controller.valid,x["valid"]) and
          torch.allclose(projected,derivative[:,-1],atol=1.e-9,rtol=1.e-9),
          "Deployed Jacobian and motion units differ")
    with torch.no_grad():
        p = torch.stack((prediction,predict(x["p"][:,1]),predict(x["p"][:,2])),1)
    return dict(pose=p.cpu().numpy(),velocity=derivative.cpu().numpy(),control=projected.cpu().numpy())


def main() -> None:
    a,gpu = train.options(),archive.bind()
    sources_bag = sources(a.pilot,gpu)
    design,bundle = sources_bag[:2]
    root,cache = paths(a.pilot)
    seal(root/"design.json",design,False)
    records = {}
    std = train.data.inputs.stats("pusht")[1]
    scale = float(np.sqrt(np.mean(std**2)))
    for w in design["weights"]:
        nets = {k:restore(sources_bag,w,k) for k in train.VARIANTS}
        params = nets["ring"][-1]
        check(all(v[-1]==params for v in nets.values()),"Unmatched kinematics")
        response = cp.od.Motion(*params)
        part = "fit" if a.pilot else "evaluation"
        path,world = ordinary(train.ordinary(w,bundle,part),response)
        features_by_split = {k:features(train.paired(w,bundle,k),response) for k in design["parts"]}
        for name,(arm,method) in MODES.items():
            net = nets[arm][0]
            key = f"{w}-{name}"
            with torch.no_grad():
                standard = net(path,world,method)
            results = dict(ordinary=standard.pose.cpu().numpy(),states=standard.state.cpu().numpy())
            for split,x in features_by_split.items():
                packet = propose(net,method,x,response,scale)
                results.update({split+"_"+k:v for k,v in packet.items()})
            check(all(np.isfinite(t).all() for t in results.values()),"Unexpected nonfinite value")
            records[key] = archive.retain(cache/(key+".npz"),results,a.verify)
            print("Submitted contact response",key,flush=True)
    check(sources(a.pilot,gpu)[0]==design,"Changed contact evaluation")
    seal(root/"submitted.json",dict(design=sha(root/"design.json"),records=records,scale=scale),a.verify)


if __name__=="__main__":
    main()
