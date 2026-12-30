"""Check every protected observation and causal correction before fitting scoring probes."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_projection_precision as precision
from analysis import mqr_jepa_protected_training as training
from analysis import mqr_jepa_rgb_content as scoring
from analysis import mqr_jepa_spatial_content as spatial
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_protected_forecasts as run

fit, rgb, storage, sha = run.fit, run.rgb, run.storage, run.sha
PRIMARY = run.PRIMARY


def recover(z: np.ndarray, name: str, parameters: dict) -> tuple:
    """Invert one frozen map. Return a relative Frobenius error bound and no score on failure."""
    y = z.astype(float)
    check(y.ndim>=2 and y.shape[-1]==192 and np.isfinite(y).all(),"Invalid latent input")
    _,info = training.projection(y.reshape(-1,192)[:1],name,parameters)
    radius = info["radius"]
    if radius >= 1.:
        return None,dict(reason="uncertified",radius=radius)
    if radius==0.:
        return y,dict(steps=0,bound=0.,radius=radius)
    angle = np.asarray(parameters["angle"],float)
    bias = np.asarray(parameters["bias"],float)
    gain = np.asarray(parameters["gain"],float)
    if fit.RECIPES[name].image!="free":
        gain = np.tanh(gain)
    perm = np.arange(192).reshape(2,-1).T.ravel()
    u = fit.proof.matrix(angle[0])[:,np.argsort(perm)]
    v = fit.proof.matrix(angle[1])[np.argsort(perm)]
    target = y.reshape(-1,192)
    divisor = (1.-radius)*max(np.linalg.norm(target),1.e-30)
    current = target
    for t in range(65):
        residual = .25*((np.tanh(current@u.T+bias)-np.tanh(bias))*gain)@v.T
        new = target-residual
        error = float(np.linalg.norm(current-new)/divisor)
        if error<=1.e-8:
            return current.reshape(y.shape),dict(steps=t,bound=error,radius=radius)
        current = new
    return None,dict(reason="nonconverged",bound=error,radius=radius)


def restored_metrics(data: dict, name: str, params: dict) -> tuple[dict,dict]:
    """The same input coordinates for every variant, including the untrained hold."""
    target = data["evaluation_h"].astype(float)
    actual,original = recover(data["evaluation_z"],name,params)
    estimated,forecast = recover(data["keep"][:,4],name,params)
    details = dict(observed=original,predicted=forecast)
    if actual is None or estimated is None:
        return details,{}
    error = float(np.max(abs(actual-target)))
    # Use norms rather than assuming the iteration tolerance holds per element.
    relative = np.linalg.norm(actual-target)/max(1.e-30,np.linalg.norm(target))
    check(relative < 2.e-6,"Inverse observation does not recover the input code")
    rows = dict(code_mse=np.square(estimated-target[:,5]).mean(-1),
                code_hold=np.square(target[:,0]-target[:,5]).mean(-1))
    details.update(maximum=error,relative=float(relative),**{k:float(x.mean()) for k,x in rows.items()})
    return details,rows


def representations(data: dict, codes: dict, name: str, params: dict) -> dict:
    """Independent full-sample certificates use the exact FP64 transformation of the FP32 input."""
    arms = rgb.ARMS + (rgb.MEMORY if name==PRIMARY else ())
    check(set(data)==set(arms)|{p+"_"+f for p in rgb.PARTS for f in ("h","z")} and
          all(x.dtype==np.float32 and np.isfinite(x).all() for x in data.values()),"Incomplete protected record")
    rgb.behavior({k:data[k] for k in arms},len(codes["evaluation"]),name==PRIMARY)
    result = {}
    for part in rgb.PARTS:
        h,z = (data[part+"_"+k] for k in ("h","z"))
        check(h.shape==z.shape==codes[part].shape and h.shape[1:]==(8,192) and len(h)>=16,
              "Wrong image grid or small spectral panel")
        expected,bound = training.projection(h.astype(float),name,params)
        pixel = float(np.max(abs(h-codes[part])))
        projection = float(np.max(abs(expected-z)))
        check(pixel<3.e-6 and projection<5.e-6,"Bad input or unverified projection")
        result[part] = dict(pixel=pixel,projector=projection)
    result["snapshot"] = bound
    radius = bound["radius"]
    if radius<1.:
        reference = h.astype(float)
        limits = {k:fit.proof.bound(x,radius) for k,x in fit.proof.views(reference).items()}
        result["limits"] = {k:{f:s for f,s in row.items() if f!="cumulative"}
                            for k,(_,row) in limits.items()}
        result["real"] = fit.proof.assess(reference,expected,radius,limits)
        result["measured"] = fit.proof.assess(reference,z.astype(float),radius,limits,tol=3.e-6)
    return result


def audit_actions(actions: np.ndarray, stats: dict) -> dict:
    """Use only outgoing commands up to each target and the same action scale."""
    check(actions.dtype==np.float32 and actions.shape[1:]==(8,10),"Invalid command panel")
    keep = actions[:,:7].copy()
    zero = np.zeros_like(keep).reshape(len(keep),7,5,2)
    zero -= np.array(stats["mean"],dtype=np.float32)
    zero /= np.array(stats["std"],dtype=np.float32)
    return dict(keep=keep,mismatch=keep[np.arange(len(keep))-1],neutral=zero.reshape(keep.shape))


@torch.inference_mode()
def replay(model,net,data: dict,actions: dict) -> dict:
    start = data["evaluation_z"][:,0]
    parameters = storage.state(net)
    results = {}
    for k in (*rgb.ARMS,*(rgb.MEMORY if "swap" in data else ())):
        method = k if k in rgb.MEMORY else "keep"
        chunks = []
        for i in range(0,len(start),rgb.MICRO):
            def tensor(x):
                return torch.tensor(x[i:i+rgb.MICRO].copy(),device=fit.DEVICE)
            chunks.append(precision.correction(model,tensor(start),tensor(actions.get(k,actions["keep"])),
                                                tensor(data[k]),parameters,net.kind,method))
        check(sum(r["total"] for r in chunks)==len(start)*7*192,"Missing prediction rows")
        results[k] = {field:(sum if field in ("total","exceeded") else max)(r[field] for r in chunks)
                      for field in chunks[0]}
    return results


def compare(ends: dict) -> dict:
    """Conditional paired differences. Keep three weight rows for every source."""
    def block(name,field):
        values = np.stack([ends[w][name][field] for w in TRAIN])
        check(values.shape==(3,372) and np.isfinite(values).all(),"Incomplete paired error data")
        return values

    result = {}
    for field in ("image","forecast","code_mse"):
        section = result[field] = {}
        methods = [name for name in (*fit.RECIPES,*run.BASES)
                   if all(field in ends[w][name] for w in TRAIN)]
        if PRIMARY not in methods:
            continue
        x = block(PRIMARY,field)
        for name in methods:
            if name!=PRIMARY:
                section[PRIMARY+"_minus_"+name] = scoring.metric.contrast(x-block(name,field))
        if all(k in methods for k in ("fixed","fixed_ring","bounded")):
            base = block("fixed_ring",field)-block("fixed",field)
            section["fixed_ring_minus_fixed"] = scoring.metric.contrast(base)
            section["difference_of_ring_effects"] = scoring.metric.contrast(x-block("bounded",field)-base)
        arms = {"image":(),"forecast":("hold","mismatch","neutral",*rgb.MEMORY),"code_mse":("code_hold",)}
        for arm in arms[field]:
            section[PRIMARY+"_minus_"+arm] = scoring.metric.contrast(x-block(PRIMARY,arm))
    return result


def originals(gpu: str, receipt: dict) -> tuple:
    plan,raw = rgb.registered(gpu)
    old = rgb.verified(rgb.OUT/"receipts.json")
    check(receipt["design"]==sha(run.OUT/"design.json") and run.design(gpu)==read(run.OUT/"design.json")
          and receipt["origins"]==old["origins"]==plan["windows"][4096:] and
          old["design"]==sha(rgb.OUT/"design.json")==run.spatial.FROZEN and
          set(receipt["models"])==set(map(str,TRAIN)) and
          all(set(r)==set(fit.RECIPES) for r in receipt["models"].values()),"Changed evaluation protocol")
    samples = rgb.probe_inputs(raw,False)
    check(receipt["inputs"]==run.inputs(samples)==old["inputs"],"Original image or command mismatch")
    stats = run.normalization()
    codes = {}
    for part,batch in samples.items():
        images = batch["pixels"]
        chunks = [fit.inputs.reference(images[i:i+16]) for i in range(0,len(images),16)]
        codes[part] = (np.concatenate(chunks)-stats["center"])/stats["denominator"]
    actions = audit_actions(samples["evaluation"]["command"],plan["normalization"])
    return raw,old,actions,codes,stats


def checked(gpu: str, book: dict, receipt: dict) -> tuple:
    from sdpa_policy import sdpa_kernel_context

    raw,old,actions,codes,stats = originals(gpu,receipt)
    readings = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            grid = readings[str(w)] = {}
            for name in fit.RECIPES:
                data = storage.retrieve(run.path(w,name),receipt["models"][str(w)][name])
                model,net,_ = fit.restore(w,name,stats,book)
                params = storage.state(model.projector)
                row = representations(data,codes,name,params)
                row["replay"] = replay(model,net,data,actions)
                grid[name] = row
                print("Rebuilt protected forecasts",w,name,flush=True)
                del model,net,data
            gc.collect()
            torch.cuda.empty_cache()
    return raw,old,readings


def measure(data: dict, cal: np.ndarray, truth: np.ndarray, name: str, params: dict) -> tuple:
    item,rows,ends = scoring.evaluate(data,cal,truth,name==PRIMARY)
    item["standardized"] = spatial.standardized(data)
    item["inverse"],extra = restored_metrics(data,name,params)
    rows.update(extra)
    ends.update(extra)
    return item,rows,ends


def pilot() -> None:
    rng = np.random.default_rng(86933)
    codes = {k:rng.standard_normal((16,8,192)).astype(np.float32) for k in rgb.PARTS}
    p = dict(bias=rng.normal(size=192),angle=rng.normal(size=(2,192)),gain=rng.normal(size=192))
    data = {k+"_h":v for k,v in codes.items()}
    data.update({k+"_z":training.projection(v,PRIMARY,p)[0].astype("f") for k,v in codes.items()})
    data.update({k:data["evaluation_z"][:,1:].copy() for k in (*rgb.ARMS,*rgb.MEMORY)})
    representations(data,codes,PRIMARY,p)
    item,rows,ends = measure(data,*(x[:,:,:8].astype(float) for x in codes.values()),PRIMARY,p)
    check(ends["code_mse"].max()<1.e-12 and np.array_equal(ends["forecast"],rows["keep_geometry"][:,4])
          and item["inverse"]["relative"]<1.e-6,"Synthetic forecast mismatch")
    print("Verified protected scoring on synthetic inputs",flush=True)


def audit(args) -> None:
    check(not args.resume,"No partial scoring")
    if args.pilot:
        pilot()
        return
    gpu = fit.old.bind()
    book = run.trained(gpu)
    path = run.OUT/"receipts.json"
    receipt = rgb.verified(path)
    raw,original,checks = checked(gpu,book,receipt)
    # No scoring labels or older scores before the complete recurrence and input checks.
    cal,truth = (scoring.target(k,raw) for k in rgb.PARTS)
    old = rgb.verified(rgb.OUT/"scores.json")
    labels = dict(probe=digest(cal),evaluation=digest(truth))
    check(labels==old["labels"] and old["receipt"]==sha(rgb.OUT/"receipts.json"),"Different probe data")
    grid,rows = {},{}
    for w in TRAIN:
        panel,ends = {},{}
        for name in run.BASES:
            ends[name] = spatial.matched(original,w,128,name,cal,truth,old)
        for name in fit.RECIPES:
            data = storage.retrieve(run.path(w,name),receipt["models"][str(w)][name])
            entry = fit.OUT/f"s{w}-{name}.json"
            check(sha(entry)==book["receipts"][str(w)][name],"Modified image weights")
            params = read(entry)["snapshots"]["128"]["parameters"]
            item,values,ends[name] = measure(data,cal,truth,name,params)
            item["rows"] = storage.retain(run.CACHE/f"s{w}-{name}-scores.npz",values,args.verify)
            panel[name] = item
        grid[str(w)],rows[w] = panel,ends
        print("Checked protected forecasts",w,flush=True)
    result = dict(receipt=sha(path),prior=sha(rgb.OUT/"scores.json"),labels=labels,checks=checks,
                  models=grid,comparisons=compare(rows))
    check(book==run.trained(gpu) and receipt==rgb.verified(path) and
          run.design(gpu)==read(run.OUT/"design.json") and old==rgb.verified(rgb.OUT/"scores.json"),
          "Changed records during scoring")
    rgb.seal(run.OUT/"scores.json",result,args.verify)
    print("Verified protected scoring",len(grid),flush=True)


if __name__=="__main__":
    audit(fit.baseline.options())
