"""Measure task content, scale, rank, motion and paired RGB representation differences."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_predictor_content as metric
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from analysis.mqr_jepa_predictor_forecasts import target
from experiments import mqr_jepa_rgb_content as run

sha,fit,storage = run.sha,run.fit,run.storage
PRIMARY = fit.PRIMARY
MAIN = ("intact","sadl","content","content_gru","content_instant","ring")
FIELDS = ("pusher","object","yaw","speed")
KEYS = ("image","forecast")


def check_training(w: int, book: dict) -> dict:
    """Confirm every shared initialization and the total gradient norm across all modules."""
    memory = None
    largest = 0.
    methods = {}
    for name,kind in fit.RECIPES.items():
        path = fit.OUT/f"s{w}-{name}.json"
        check(sha(path)==book["receipts"][str(w)][name],"Changed RGB training record")
        record = read(path)
        init = record["snapshots"]["0"]
        params = {k:v for k,v in init.items() if k.startswith("1.") and k!="1.recurrent.initial"}
        if kind=="frozen":
            check(not params,"Unexpected parameters on original network")
        else:
            check(params and "1.recurrent.initial" in init,"Missing memory initialization")
            if memory is None:
                memory = params
            check(params==memory,"Inconsistent trainable memory initialization")
            vector = np.zeros(32,dtype=np.float32)
            if kind!="gru":
                vector[::2] = np.sqrt(2.)
            check(digest(vector)==init["1.recurrent.initial"],"Wrong fixed initial state")
        for step in record["trace"]:
            norm = np.linalg.norm(list(step["gradients"].values()))
            largest = max(largest,abs(norm-step["norm"])/max(1.,norm))
        methods[name] = len(params)
    check(largest<1.e-5,"Missing or repeated parameter gradient norm")
    return dict(parameters=methods,maximum_norm_relative_error=float(largest))


def scale(x: np.ndarray) -> dict:
    """Absolute scale cannot be inferred from entropy rank or retrieval alone."""
    x = np.asarray(x,dtype=np.float64)
    desc = metric.spectrum(x)
    raw = float(np.sqrt(np.square(x).mean()))
    ratio = (desc["rms"]/raw)**2 if raw else 0.
    return dict(raw_rms=raw,centered_rms=desc["rms"],centered_fraction=ratio,
                leading=desc["leading"],rank=desc["rank"],ceiling=desc["ceiling"])


def health(image: np.ndarray, start: np.ndarray | None=None) -> dict:
    check(image.ndim==3 and min(image.shape)>1 and np.isfinite(image).all(),"Invalid evaluation signal")
    chain = image if start is None else np.concatenate([start[:,None],image],axis=1)
    return dict(full=scale(image),times=[scale(x) for x in image.swapaxes(0,1)],
                motion=scale(np.diff(chain.astype(float),axis=1)))


def grouped(errors: np.ndarray) -> dict:
    """Standardized residuals [source,time,8] -> four physically distinct diagnostics."""
    check(errors.ndim==3 and errors.shape[-1]==8 and np.isfinite(errors).all(),"Bad state rows")
    loss = (errors**2).reshape(*errors.shape[:2],4,2).mean(-1)
    return {k:loss[:,:,i] for i,k in enumerate(FIELDS)}


def combined(item: dict) -> np.ndarray:
    return .5*(item["object"]+item["yaw"])


def controls(probe: np.ndarray, evaluation: np.ndarray, actions: dict) -> dict:
    """Physical-label references. Only the scorer sees these labels."""
    check(probe.shape[1:]==evaluation.shape[1:]==(8,8),"Invalid target grid")
    mu = probe.mean((0,1))
    std = probe.std((0,1)).clip(1.e-10)
    mean = grouped((evaluation-mu)/std)
    constant = grouped((evaluation[:,:1]-evaluation[:,1:])/std)
    predictions = []
    for t in range(1,8):
        x,z = (actions[p][:,:t].reshape(len(actions[p]),1,-1) for p in run.PARTS)
        # Fit each horizon separately, but express all losses in the common eight-frame units.
        fit_y = probe[:,t:t+1]
        reader = metric.StateProbe.fit(x,fit_y)
        values = (z-reader.center)/reader.scale@reader.coefficients
        predictions.append(reader.location+reader.spread*values)
    action = grouped((np.concatenate(predictions,axis=1)-evaluation[:,1:])/std)
    return dict(mean=mean,command=action,physical_start=constant)


def compact(values: dict) -> dict:
    result = {}
    for key,v in values.items():
        check(v.ndim==2 and v.shape[1] in (7,8) and np.isfinite(v).all(),"Wrong per-source metric")
        result[key] = dict(mean=float(v.mean()),times=v.mean(0).tolist())
    return result


def observed(ref: np.ndarray, actual: np.ndarray, probe: np.ndarray, y: np.ndarray) -> tuple:
    readout = metric.StateProbe.fit(ref,probe)
    data = readout.error(actual,y)
    data["geometry"] = combined(data)
    past = actual[:,1:]
    upper = metric.retrieval(past,past)
    return readout,data,dict(health=health(actual),states=compact(data),probe=digest(readout.coefficients),
                            temporal=float(upper[0].mean()),across=float(upper[1].mean()))


def predicted(z: np.ndarray, p: np.ndarray, reader: metric.StateProbe, y: np.ndarray,
              baseline: np.ndarray) -> tuple:
    """Score predictions only against the same model's actual latent gallery and readout."""
    check(z.shape[1:]==(8,192) and p.shape==z[:,1:].shape,"Mismatched representation")
    data = metric.row_metrics(z[:,0],p,z[:,1:])
    physical = reader.error(p,y[:,1:])
    data.update(physical,geometry=combined(physical))
    denom = baseline.mean(0)
    ratio = [float(a/b) if b>1.e-20 else None for a,b in zip(data["mse"].mean(0),denom,strict=True)]
    return data,dict(health=health(p,z[:,0]),metrics=compact(data),ratio_to_holding=ratio)

def evaluate(data: dict, cal: np.ndarray, y: np.ndarray, primary: bool) -> tuple:
    arms = run.ARMS+(run.MEMORY if primary else ())
    check(set(data)==set(arms)|{p+"_"+f for p in run.PARTS for f in ("h","z")},"Incomplete forecast arms")
    run.behavior({k:data[k] for k in arms},len(y),primary)
    images,plans,rows,endpoints = {},{},{},{}
    for k in ("h","z"):
        pair = [data[p+"_"+k] for p in run.PARTS]
        check(all(a.shape==(len(b),8,192) and a.dtype==np.float32 and np.isfinite(a).all()
                  for a,b in zip(pair,(cal,y),strict=True)),"Invalid feature records")
        reader,record,images[k] = observed(*pair,cal,y)
        rows.update({k+"_"+t:v for t,v in record.items()})
    endpoints["image"] = rows["z_geometry"].mean(1)
    z = data["evaluation_z"].astype(float)
    constant = np.repeat(z[:,:1],7,axis=1)
    baseline = ((constant-z[:,1:])**2).mean(-1)
    for arm in ("hold",*arms):
        p = constant if arm=="hold" else data[arm].astype(float)
        record,plans[arm] = predicted(z,p,reader,y,baseline)
        rows.update({arm+"_"+k:v for k,v in record.items()})
        endpoints[arm] = record["geometry"][:,4]
    endpoints["forecast"] = endpoints["keep"]
    return dict(images=images,predictions=plans),rows,endpoints


def compare(endpoints: dict) -> dict:
    """Every contrast uses common episode origins across all three training runs."""
    results = {}
    def block(name,field):
        d = np.stack([endpoints[w][name][field] for w in TRAIN])
        check(d.shape==(3,372) and np.isfinite(d).all(),"Incomplete paired RGB grid")
        return d
    for field in KEYS:
        x = block(PRIMARY,field)
        for ref in (*MAIN,"no_sigreg"):
            results[field+"_minus_"+ref] = metric.contrast(x-block(ref,field))
        if field=="forecast":
            for arm in ("hold","neutral","mismatch",*run.MEMORY):
                results[field+"_minus_"+arm] = metric.contrast(x-block(PRIMARY,arm))
        for name in fit.RECIPES:
            results[field+"_"+name+"_relative_to_intact"] = metric.contrast(block(name,field)-block("intact",field))
    return results


def ensure(receipt: dict, gpu: str) -> tuple:
    plan,raw = run.registered(gpu)
    origins = plan["windows"][4096:]
    check(receipt["origins"]==origins and len(origins)==756 and
          len(set(e for e,_ in plan["windows"]))==4852 and receipt["design"]==sha(run.OUT/"design.json")
          and read(run.OUT/"design.json")==run.design(gpu),"Changed sampling or scoring design")
    models = receipt["models"]
    check(set(models)==set(map(str,TRAIN)) and
          all(set(v)==set(map(str,fit.SNAPSHOTS)) for v in models.values()) and
          all(set(tab)==set(fit.RECIPES) for g in models.values() for tab in g.values()),
          "All predictions must precede scoring")
    samples = run.probe_inputs(raw,False)
    check({k:{f:digest(t) for f,t in a.items()} for k,a in samples.items()}==receipt["inputs"],
          "Different origin data")
    codes = storage.retrieve(run.CACHE/"codes.npz",receipt["codes"])
    refs = read(run.inputs.OUT/"references.json")
    scale = storage.retrieve(run.inputs.CACHE/"references.npz",refs["arrays"])
    for k,x in samples.items():
        code = np.concatenate([run.inputs.reference(x["pixels"][i:i+run.MICRO])
                               for i in range(0,len(x["pixels"]),run.MICRO)])
        reference = ((code-scale["center"])/scale["denominator"]).astype(np.float32)
        check(np.max(abs(reference-codes[k]))<1.e-6,"Different DCT projection")
    for g in models.values():
        base = g["0"]["intact"]
        for name,data in g["0"].items():
            check(all(data[k]==v for k,v in base.items()) and all(k not in data or data[k]==data["keep"]
                  for k in run.MEMORY),"Original rollout mismatch")
    for w,panel in models.items():
        for idx,methods in panel.items():
            for name,signatures in methods.items():
                storage.retrieve(run.path(int(w),name,int(idx)),signatures)
    return raw,codes,{k:d["command"] for k,d in samples.items()}


def audit(verify: bool) -> None:
    gpu = fit.bind()
    book = run.trained(gpu)
    path = run.OUT/"receipts.json"
    receipt = run.verified(path)
    raw,codes,actions = ensure(receipt,gpu)
    norms = {str(w):check_training(w,book) for w in TRAIN}
    # All original predictions, inputs, image references and initialization must be complete by this point.
    probe,y = (target(k,raw) for k in run.PARTS)
    labels = dict(probe=digest(probe),evaluation=digest(y))
    base = controls(probe,y,actions)
    _,values,ref = observed(codes["probe"],codes["evaluation"],probe,y)
    for data in base.values():
        data["geometry"] = combined(data)
    save = {k+"_"+j:v for k,d in dict(base,dct=values).items() for j,v in d.items()}
    refs = storage.retain(run.CACHE/"references-scores.npz",save,verify)
    panels = {}
    for idx in fit.SNAPSHOTS:
        plans,ends = {},{}
        for w in TRAIN:
            group = receipt["models"][str(w)][str(idx)]
            methods,records = {},{}
            for name in fit.RECIPES:
                data = storage.retrieve(run.path(w,name,idx),group[name])
                item,rows,records[name] = evaluate(data,probe,y,name==PRIMARY)
                filename = run.CACHE/f"s{w}-{name}-{idx:03}-scores.npz"
                item["rows"] = storage.retain(filename,rows,verify)
                methods[name] = item
            plans[str(w)],ends[w] = methods,records
            print("Checked RGB content",idx,w,flush=True)
        panels[str(idx)] = dict(models=plans,comparisons=compare(ends))
    check(receipt==run.verified(path) and book==run.trained(gpu) and run.design(gpu)==read(run.OUT/"design.json"),
          "Receipt changed during scoring")
    result = dict(receipt=sha(path),labels=labels,norms=norms,panels=panels,reference=ref,
                  baselines={k:compact(v) for k,v in base.items()},rows=refs)
    run.seal(run.OUT/"scores.json",result,verify)
    print("Verified physical RGB probes",len(panels),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
