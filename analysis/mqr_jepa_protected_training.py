"""Check the controlled-input JEPA training, the original first gradient and the frozen predictor."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_motion_training as recurrence
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_protected_training as run

old, storage, sha = run.old, run.storage, run.sha


def projection(x: np.ndarray, name: str, parameters: dict) -> tuple[np.ndarray,dict]:
    mode = run.RECIPES[name].image
    if mode=="fixed":
        check(not parameters,"Fixed reference contains trainable coordinates")
        return x.astype(float),dict(slope=0.,radius=0.,theoretical=0.)
    p = {k:np.asarray(v,dtype=float) for k,v in parameters.items()}
    check(set(p)=={"angle","gain","bias"} and p["angle"].shape==(2,192) and
          p["gain"].shape==p["bias"].shape==(192,) and (mode!="diagonal" or not p["angle"].any()),
          "Malformed image snapshot")
    z,error = run.proof.reconstruct(x,p,mode!="free",.25)
    check(error<=1.e-12,"Non-orthogonal image rotation")
    slope = np.max(np.abs(p["gain"] if mode=="free" else np.tanh(p["gain"])))
    return z,dict(slope=float(slope),radius=float(.25*slope),theoretical=None if mode=="free" else .25)


def snapshot(data: dict, name: str, detail: dict) -> dict:
    c = data["target"][:32].astype(float)
    z,expected = projection(c,name,detail["parameters"])
    radius = expected["radius"]
    fraction = np.linalg.norm(z-c)/np.linalg.norm(c)
    check(detail["bound"]["theoretical"]==expected["theoretical"]
          and all(abs(detail["bound"][k]-expected[k])<1.e-12 for k in ("slope","radius"))
          and abs(fraction-detail["displacement"])<1.e-6,"Unverified image displacement")
    mode = run.RECIPES[name].image
    if mode!="fixed":
        model = run.protected.ProtectedContent(bounded=mode!="free")
        model.load_state_dict({k:torch.tensor(a,dtype=torch.float32) for k,a in detail["parameters"].items()})
        model = model.to(run.DEVICE).eval()
        with torch.no_grad():
            actual = model(torch.from_numpy(c).float().to(run.DEVICE)).cpu().numpy()
    else:
        actual = c.astype("f")
    error = float(np.max(abs(actual-z)))
    check(digest(actual)==detail["z"] and error<=5.e-6,"Measured projection mismatch")
    # Verify the 32 complete input trajectories using float64 trigonometry,
    # separately from deployment rounding in the FP32 implementation.
    scores = run.proof.assess(c,z,radius) if radius<1. else None
    return dict(**expected,displacement=float(fraction),error=error,measures=scores)


def trace(data: dict, entry: dict, name: str, w: int, pilot: bool) -> dict:
    history = entry["history"]
    steps = 2 if pilot else 128
    snapshots = (0,1,2) if pilot else (0,32,64,128)
    check(entry["seed"]==w and entry["name"]==name and len(history)==steps
          and set(entry["snapshots"])==set(map(str,snapshots)),"Incomplete short training")
    maximum = {}
    norm_error = loss_error = 0.
    indices = torch.randperm(4096,generator=torch.Generator().manual_seed(117043+w)).reshape(-1,32)
    for t,row in enumerate(history):
        check(row["step"]==t and row["seed"]==93001+1024*w+t and row["ids"]==digest(indices[t].numpy())
              and set(row["outputs"])=={"z","adjacent","roll"} and bool(row["first"])==(t==0),
              "Wrong randomization or missing update")
        v = row["stats"]
        loss = .5*(v["single"]+v["roll"])+.02*v["sigreg"]+v["intent"]
        check(np.isfinite(list(v.values())).all() and abs(v["intent"]-.1*v["local"]-.05*v["goal"])
              <.012*(1+abs(v["intent"])) and row["norm"]>0. and np.isfinite(row["norm"]),
              "Unverified actor objective")
        loss_error = max(loss_error,abs(loss-v["loss"])/(1.+abs(loss)))
        parts = row["gradients"]
        norms = {k:np.linalg.norm(list(s.values())) for k,s in parts.items()}
        check(set(norms)=={"projection","action","prediction","output","actor","memory"} and
              np.isfinite(list(norms.values())).all(),"Invalid gradient statistics")
        norm_error = max(norm_error,abs(np.linalg.norm(list(norms.values()))-row["norm"])/(1.+row["norm"]))
        for k,n in norms.items():
            maximum[k] = max(maximum.get(k,0.),float(n))
    silent = {"memory"} if run.RECIPES[name].memory=="frozen" else set()
    if run.RECIPES[name].image=="fixed":
        silent.add("projection")
    check({k for k,n in maximum.items() if n==0}==silent and loss_error<2.e-6 and norm_error<1.e-5,
          "Incorrect coverage, norm or total loss")
    frames = {k:snapshot(data,name,item) for k,item in entry["snapshots"].items()}
    return dict(loss=loss_error,norm=norm_error,peak=maximum,snapshots=frames)


def first(data: dict, entry: dict, name: str, w: int, modules: tuple) -> None:
    """Recover original random weights, batch order and the first full-parameter gradient."""
    model,net,_ = modules
    check([storage.hashes(m) for m in (model,net)]==entry["initial"] and
          [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in (model,net)]==entry["trainable"],
          "Non-random initial weights")
    reg = old.regularizer().to(run.DEVICE).output_regularizer
    idx = torch.randperm(4096,generator=torch.Generator().manual_seed(117043+w))[:32]
    h,u,past = run.batch(data,idx)
    torch.manual_seed(93001+1024*w)
    loss,outputs,s = run.objective(modules,reg,h,u,past)
    check(torch.equal(outputs["z"],h) and torch.equal(outputs["adjacent"],h[:,:-1]) and
          torch.equal(outputs["roll"],h[:,:1].expand(-1,5,-1)) and
          torch.equal(s["single"],h.diff(dim=1).square().mean()) and
          torch.equal(s["roll"],(h[:,1:6]-h[:,:1]).square().mean()),"Wrong first displacement or horizon")
    loss.backward()
    reference = entry["history"][0]
    check(run.signatures(outputs)==reference["outputs"] and
          run.baseline.shared_hash(model,True)==reference["first"] and
          run.common_gradients(model)==reference["common"] and
          run.common_gradients(net)==reference["memory"] and
          run.gradients(model,net)==reference["gradients"],"Wrong first gradient")
    for m in (model,net):
        m.zero_grad(set_to_none=True)


@torch.no_grad()
def deployment(data: dict, modules: tuple, entry: dict) -> dict:
    """Check inference on actual input pixels, then use explicit recurrence reconstruction."""
    model,net,_ = modules
    model.eval()
    net.eval()
    pixels = data["pixels"][:32,0]
    image = run.inputs.normalize(pixels[:,None])[:,0].contiguous().to(run.DEVICE)
    h = old.visual.extract(model.encoder,image)
    z = model.projector(h)
    final = entry["snapshots"][str(len(entry["history"]))]["parameters"]
    check({k:v.tolist() for k,v in storage.state(model.projector).items()}==final,
          "Final projector differs from the reported snapshot")
    expected,stats = projection(data["target"][:32,0],entry["name"],final)
    err_c = float(np.max(abs(h.cpu().numpy()-data["target"][:32,0])))
    err_z = float(np.max(abs(z.cpu().numpy()-expected)))
    check(err_c<3.e-6 and err_z<5.e-6,"Input or latent projection mismatch")
    u = torch.from_numpy(data["command"][:32,:5].copy()).to(run.DEVICE)
    p = run.baseline.spatial.rollout(model,net,z,u)
    check(torch.equal(p,net.imagine(model,z,u)) and not torch.equal(p,z[:,None].expand_as(p)),
          "Deployment and training disagree")
    for t in (1,3):
        future = u.clone()
        future[:,t:] *= -1.
        check(torch.equal(net.imagine(model,z,future)[:,:t],p[:,:t]),"Noncausal rollout")
    test = recurrence.correction(model,z,u,p,storage.state(net),net.kind,"keep")
    interventions = {}
    if net.kind!="frozen":
        check(not torch.equal(p,net.imagine(model,z,u,"off")),"Silent memory path")
        goal = model.projector(torch.from_numpy(data["target"][:32,5].copy()).to(run.DEVICE))
        past = torch.from_numpy(data["previous"][:32,0].copy()).to(run.DEVICE)
        reference = net.plan(model,z,goal,past)
        check(torch.equal(reference.prediction,net.imagine(model,z,reference.actions)),
              "Actor and open-loop predictor disagree")
        for key,blocks in (("off",1),("current",1),("reset",2),("swap",3)):
            alternative = net.plan(model,z,goal,past,method=key)
            check(torch.equal(reference.actions[:,:blocks],alternative.actions[:,:blocks]) and
                  torch.equal(reference.prediction[:,:blocks-1],alternative.prediction[:,:blocks-1]),
                  "Intervened before a state was available")
            interventions[key] = dict(actions=(reference.actions!=alternative.actions).any(-1).sum(0).tolist(),
                                      latents=(reference.prediction!=alternative.prediction).any(-1).sum(0).tolist())
    return dict(pixel=err_c,projector=err_z,slopes=stats,recurrence=test,actor=interventions)


def audit(args) -> None:
    gpu = old.bind()
    from sdpa_policy import sdpa_kernel_context

    design = run.design(gpu)
    if not args.pilot:
        book = run.rgb.verified(run.OUT/"training.json")
        check(design==read(run.OUT/"design.json") and sha(run.OUT/"design.json")==book["design"]
              and set(book["receipts"])==set(map(str,TRAIN)) and
              all(set(v)==set(run.RECIPES) for v in book["receipts"].values()),"Incomplete protected training")
    data = run.samples(gpu)
    raw = read(run.clips.OUT/"raw.json")["samples"]["fit-000"]
    data["pixels"] = run.clips.load(run.clips.CACHE/"pixels/fit-000.npy",raw["pixels"])
    result = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if args.pilot else TRAIN:
            result[str(w)] = {}
            paired = {}
            for name in run.RECIPES:
                if args.pilot:
                    modules = run.build(w,name,data,run.DEVICE)
                    entry = run.fit_one(w,name,data,False,True,modules)
                else:
                    path = run.OUT/f"s{w}-{name}.json"
                    for stage in ("first","repeat"):
                        marker = read(run.OUT/stage/path.name)
                        check(marker==dict(record=sha(path),design=book["design"]),"Missing or changed fit")
                    entry = read(path)
                    modules = run.restore(w,name,data,book)
                run.paired_start(entry,paired)
                values = trace(data,entry,name,w,args.pilot)
                values["deployment"] = deployment(data,modules,entry)
                del modules
                fresh = run.build(w,name,data,run.DEVICE)
                first(data,entry,name,w,fresh)
                del fresh
                result[str(w)][name] = values
                print("Rebuilt protected training",w,name,flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if not args.pilot:
        check(design==run.design(gpu) and book==run.rgb.verified(run.OUT/"training.json"),"Fitted data changed")
        run.rgb.seal(run.OUT/"checks.json",dict(training=sha(run.OUT/"training.json"),checks=result),args.verify)
    print("Verified protected input models",len(result),len(run.RECIPES),flush=True)


if __name__=="__main__":
    audit(run.baseline.options())
