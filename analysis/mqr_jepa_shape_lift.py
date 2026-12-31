"""Independently reconstruct the color calibration, shape moments, and frozen linear probes."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
from scipy.fft import dctn
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,digest,read
from experiments import mqr_jepa_shape_lift as run

rgb,clips,storage,sha = run.rgb,run.clips,run.storage,run.sha
VARIANTS = ("full","mass","no_heading","heading","replace")
NAMES = ("code","rotated",*(p+"_"+v for p in ("low","raw","complete") for v in VARIANTS))
ROTATION = np.array([[1.,1.,1.],[0.,-1.,1.],[-2.,1.,1.]])/np.sqrt([[3.],[2.],[6.]])


def compare(actual: np.ndarray, expected: np.ndarray, note: str) -> float:
    check(actual.shape==expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
          and np.allclose(actual,expected,atol=1.e-8,rtol=1.e-8),note)
    return float(np.max(abs(actual-expected)))


def pixels(raw: dict, split: str, pilot: int, signatures: dict, source: dict) -> tuple:
    codes,parts = [],[]
    names = [f"fit-{('fit','probe','evaluation').index(split):03}"] if pilot else [
        f"{split}-{i:03}" for i in range((clips.PARTS[split]+63)//64)]
    check(set(signatures)==set(names),"Wrong partitions")
    err = 0.
    for key in names:
        images = clips.load(clips.CACHE/"pixels"/(key+".npy"),raw["samples"][key]["pixels"])
        n = len(images)
        sums = np.zeros((n,8,56,56,3),dtype=np.int32)
        for dy in range(4):
            for dx in range(4):
                sums += images[:,:,dy::4,dx::4]
        block = np.right_shift(sums+8,4).astype(np.uint8)
        check(digest(block)==signatures[key]["grid"],"Rounded image changed")
        grid = images.reshape(-1,16,14,16,14,3).sum(axis=(2,4))/(196.*255)
        low = dctn(grid,axes=(1,2),norm="ortho")[:,:8,:8].transpose(0,3,1,2).reshape(n,8,192)
        expected = (low-source["center"])/source["denominator"]
        # Reproduce the submitted FP32 rounding only after a separate SciPy check.
        code = ((run.visual.image_code(images)-source["center"])/source["denominator"]).astype(np.float32)
        err = max(err,float(abs(expected-code).max()))
        check(err<2.e-6 and digest(code)==signatures[key]["code"],"Low-pass code drift")
        codes.append(code)
        parts.append(block)
    x = np.concatenate(codes)
    if split=="fit":
        check(np.array_equal(x,source["target"][:len(x)]),"Changed training codes")
    check(len(x)==(64 if pilot else clips.PARTS[split]),"Missing sources")
    return x.astype(float),np.concatenate(parts),err


def calibration(images: np.ndarray) -> dict:
    freq = np.zeros(32768,np.int64)
    change = np.zeros_like(freq)
    bitmap = np.zeros((56,56),bool)
    for i in range(0,len(images),32):
        p = images[i:i+32].astype(np.int32)
        ids = (p//8)@np.array([1024,32,1])
        moved = (np.diff(p,axis=1)**2).sum(-1)>256
        freq += np.bincount(ids.ravel(),minlength=len(freq))
        coords = np.nonzero(moved)
        bins = np.concatenate((ids[:,:-1][coords],ids[:,1:][coords]))
        change += np.bincount(bins,minlength=len(change))
        bitmap |= moved.any(axis=(0,1))
    values = np.indices((32,32,32)).reshape(3,-1).T
    chosen = [freq.argmax()]
    dist = np.full(len(freq),np.iinfo(np.int32).max)
    for _ in range(4):
        dist = np.minimum(dist,((values-values[chosen[-1]])**2).sum(1))
        chosen.append((dist*change).argmax())
    check(len(set(chosen))==5,"Insufficient training colors")
    return dict(centers=8.*values[chosen]+3.5,active=bitmap,frequency=freq,changing=change)


def reconstruct(anchor: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    code = (anchor if anchor.shape[1]==192 else
            np.einsum("ac,naj->ncj",ROTATION[:2],anchor.reshape(-1,2,64)).reshape(-1,192))
    coeffs = (code*scale+center).reshape(-1,3,8,8)
    # Evaluate the same Fourier interpolant on a 56x56 grid using inverse cosine transforms.
    from scipy.fft import idctn
    p = idctn(coeffs,s=(56,56),axes=(-2,-1),norm="ortho")*(56./16.)
    return np.clip(p.transpose(0,2,3,1)*255.,0.,255.)


def moments(weights: np.ndarray) -> np.ndarray:
    """Use sparse complex coordinates. Each weight maps to one image and one color."""
    n = len(weights)
    count = weights.sum((1,2))
    keep = count>1.e-12
    count = np.where(keep,count,0.)
    i,r,c = np.nonzero(weights*keep[:,None,None])
    p = weights[i,r,c]/count[i]
    z = ((c+.5)+1j*(r+.5))/28.-(1.+1.j)
    def avg(a):
        return (np.bincount(i,p*a.real,minlength=n)
                +1j*np.bincount(i,p*a.imag,minlength=n))
    center = avg(z)
    z -= center[i]
    def power(k):
        return avg(abs(z)**k).real
    m = {k:avg(z**k)/np.maximum(power(k),56.**(-k)) for k in (2,3,4)}
    v = avg(z*abs(z)**2)/np.maximum(power(3),56.**-3)
    columns = [count/56.**2,center.real,center.imag,np.sqrt(power(2))]
    for value in [m[2],m[3],m[4],v,m[3]*m[2].conj(),m[4]*m[3].conj()]:
        if len(columns)>=12:
            value = value/np.maximum(.01,abs(value))
        columns.extend((value.real,value.imag))
    return np.stack(columns,1)


def descriptors(image: np.ndarray, stats: dict) -> np.ndarray:
    prototypes = stats["centers"]
    terms = []
    for c in prototypes[1:]:
        dist = ((prototypes-c)**2).sum(1)
        r = min(dist[dist>0])
        diff = image.astype(float)-c
        squared = np.einsum("nhwc,nhwc->nhw",diff,diff)
        weights = np.maximum(0.,1.-2.*squared/r)**2*stats["active"]
        terms.append(moments(weights))
    return np.stack(terms,1)


def maps(x: np.ndarray, grid: np.ndarray, params: dict, fit: bool, data: dict) -> dict:
    """Rebuild all variants from the exact anchor, including the rounded inverse input."""
    head = x.shape
    x = x.reshape(-1,192)
    rotated = (ROTATION@x.reshape(-1,3,64)).reshape(-1,192)
    grid = grid.reshape(-1,56,56,3)
    info = {}
    expected = {} if fit else dict(code=x,rotated=rotated)
    for branch in ("low","raw","complete"):
        groups = []
        for i in range(0,len(x),64):
            if branch=="raw":
                image = grid[i:i+64]
            else:
                rgb = x[i:i+64] if branch=="complete" else rotated[i:i+64,:128]
                image = reconstruct(rgb,params["center"],params["scale"])
            groups.append(descriptors(image,params))
        v = np.concatenate(groups)
        info[branch+"_coverage"] = (v[...,0]>0.).mean(0).tolist()
        mean,scale = (params[branch+"_"+k] for k in ("mean","scale"))
        if fit:
            info[branch+"_mean"] = compare(v.mean(0),mean,"Calibration mean differs")
            info[branch+"_scale"] = compare(v.std(0).clip(.01),scale,"Calibration scale differs")
            if branch=="complete":
                continue
        norm = ((v-mean)/scale).clip(-4.,4.)
        for mode in (("full",) if fit else VARIANTS):
            mask = np.ones(16)
            if mode=="mass":
                mask[4:] = 0.
            if mode=="no_heading":
                mask[10:] = 0.
            if mode=="heading":
                mask[:10] = 0.
            y = rotated.copy()
            y[:,128:] = (0. if mode=="replace" else rotated[:,128:])+(norm*mask).reshape(-1,64)
            expected[branch+"_"+mode] = y
    if not fit:
        expected["restored"] = x
        unlift = data["low_full"].reshape(-1,192).astype(np.float32).astype(float)
        features = []
        for i in range(0,len(x),64):
            frame = reconstruct(unlift[i:i+64,:128],params["center"],params["scale"])
            features.append(descriptors(frame,params))
        f = ((np.concatenate(features)-params["low_mean"])/params["low_scale"]).clip(-4.,4.)
        unlift[:,128:] -= f.reshape(-1,64)
        expected["roundtrip32"] = (ROTATION.T@unlift.reshape(-1,3,64)).reshape(-1,192)
        info["roundtrip32"] = float(abs(data["roundtrip32"].reshape(-1,192)-x).max())
        info["inverse"] = float(abs(data["restored"].reshape(-1,192)-x).max())
    check(expected.keys()==data.keys(),"Unregistered feature variants")
    info["output"] = max(compare(v.reshape(head),data[k],"Different visual encoding "+k)
                         for k,v in expected.items())
    return info


def probe(x: np.ndarray, y: np.ndarray, q: np.ndarray) -> tuple:
    a,b = x.reshape(-1,x.shape[-1]),y.reshape(-1,8)
    u,s = a.mean(0),a.std(0).clip(1.e-10)
    v,t = b.mean(0),b.std(0).clip(1.e-10)
    a,b = (a-u)/s,(b-v)/t
    lhs = a.T@a
    penalty = max(1.e-10,.01*np.trace(lhs)/len(lhs))
    w = solve(lhs+penalty*np.eye(len(lhs)),a.T@b,assume_a="pos")
    return ((q-u)/s)@w,np.stack((v,t))


def check_predictions(inputs: dict, saved: dict, labels: np.ndarray) -> float:
    def extra(x,mode):
        if mode=="single":
            return x
        if mode=="aligned":
            return x[:,1:]
        return np.concatenate((x[:,1:],np.diff(x,axis=1)),axis=2)
    rebuilt = {}
    for key in NAMES:
        for method in ("single","aligned","history"):
            x,y = (extra(inputs[part][key],method) for part in ("probe","evaluation"))
            name = key+"_"+method
            rebuilt[name],rebuilt[name+"_stats"] = probe(x,labels[:,-x.shape[1]:],y)
    check(rebuilt.keys()==saved.keys(),"Missing held-out predictions")
    return max(compare(v,saved[k],"Probe disagrees "+k) for k,v in rebuilt.items())


def errors(x: np.ndarray, prediction: np.ndarray, labels: np.ndarray, stats: np.ndarray) -> tuple:
    expected = (labels[:,-prediction.shape[1]:]-stats[0])/stats[1]
    raw = (prediction-expected)**2
    grouped = raw.reshape(*raw.shape[:2],4,2).mean(-1)
    rows = {k:grouped[:,:,i].mean(-1) for i,k in enumerate(("pusher","object","yaw","speed"))}
    rows["geometry"] = .5*(rows["object"]+rows["yaw"])
    scores = {k:float(v.mean()) for k,v in rows.items()}
    z = x.reshape(-1,192)
    c = z-z.mean(0)
    p = np.maximum(0.,np.linalg.eigvalsh(c.T@c))
    check(p.sum()>0,"Completely collapsed visual feature")
    p = p[p>0]/p.sum()
    scores.update(rank=float(np.exp(-np.dot(p,np.log(p)))),leading=float(p.max()),
                  rms=float(np.sqrt(np.mean(c*c))))
    return scores,rows


def table(inputs: dict, estimates: dict, truth: np.ndarray) -> tuple:
    results,records = {},{}
    for name in NAMES:
        for method in ("single","aligned","history"):
            key = name+"_"+method
            s,d = estimates[key],estimates[key+"_stats"]
            result,rows = errors(inputs[name],s,truth,d)
            if method=="single":
                results[name] = result
                records[name] = rows
            else:
                results[name][method+"_speed"] = result["speed"]
    comparisons = {}
    index = np.random.default_rng(420713).integers(372,size=(10000,372))
    decisions = {}
    for prefix in ("raw","low"):
        key = prefix+"_full"
        tests = ["code","rotated",prefix+"_mass",prefix+"_no_heading","complete_full"]
        if prefix=="raw":
            tests.append("low_full")
        for alt in tests:
            contrasts = {}
            for field in ("object","yaw","pusher","geometry"):
                d = records[key][field]-records[alt][field]
                check(d.shape==(372,) and np.isfinite(d).all(),"Expected 372 source differences")
                contrasts[field] = dict(mean=float(d.mean()),wins=int((d<0.).sum()),
                                        interval=np.quantile(d[index].mean(1),[.025,.975]).tolist())
            comparisons[key+"_minus_"+alt] = contrasts
        delta = comparisons[key+"_minus_code"]
        decisions[key] = (delta["yaw"]["mean"]<=-.10 and delta["geometry"]["mean"]<0.
                          and max(delta[k]["mean"] for k in ("pusher","object"))<=.02)
    return results,comparisons,decisions,{k:{f:v.tolist() for f,v in r.items()} for k,r in records.items()}


def audit(args) -> None:
    root,cache = run.paths(args.pilot)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    config = run.design(gpu,args.pilot)
    check(read(root/"design.json")==config and tuple(config["features"])==NAMES, "Changed design")
    first = rgb.verified(root/"encoded.json")
    second = rgb.verified(root/"readouts.json")
    check(first["design"]==second["design"]==sha(root/"design.json")
          and second["parent"]==sha(root/"encoded.json"),"Unverified submission path")
    _,raw = rgb.registered(gpu)
    source = storage.retrieve(run.inputs.CACHE/"references.npz",read(run.inputs.OUT/"references.json")["arrays"])
    params = storage.retrieve(cache/"calibration.npz",first["parameters"])
    for name,field in (("center","center"),("scale","denominator")):
        check(np.array_equal(params[name],source[field]),"Different calibration")
    check(set(first["files"])==set(first["hashes"])=={"fit","probe","evaluation"},"Incorrect splits")
    saved,checks = {},{}
    for part in ("fit","probe","evaluation"):
        code,grid,gap = pixels(raw,part,args.pilot,first["hashes"][part],source)
        if part=="fit":
            reconstructed = calibration(grid)
            check(all(np.array_equal(params[k],v) for k,v in reconstructed.items()),"Different prototype history")
        arrays = storage.retrieve(cache/(part+".npz"),first["files"][part])
        checks[part] = dict(maps(code,grid,params,part=="fit",arrays),low_pass_gap=gap)
        if part!="fit":
            saved[part] = arrays
        del arrays
        print("Rebuilt spatial moments",part,len(code),flush=True)
    predictions = storage.retrieve(cache/"readouts.npz",second["submitted"])
    labels = (np.random.default_rng(45191).normal(size=(64,8,8)) if args.pilot else run.target("probe",raw))
    check(digest(labels)==second["labels"],"Wrong probe labels")
    checks["prediction"] = check_predictions(saved,predictions,labels)
    book = dict(inputs=sha(root/"encoded.json"),submission=sha(root/"readouts.json"),checks=checks)
    if not args.pilot:
        # Do not read evaluation labels until every label-free output and diagnostic readout is verified.
        truth = run.target("evaluation",raw)
        check(truth.shape==(372,8,8) and labels.shape==(384,8,8),"Unregistered state windows")
        previous = rgb.verified(rgb.OUT/"scores.json")
        check(previous["labels"]==dict(probe=digest(labels),evaluation=digest(truth)),"Different state archive")
        rows,comparisons,decisions,values = table(saved["evaluation"],predictions,truth)
        book.update(rows=rows,comparisons=comparisons,decisions=decisions,sources=values)
    check(run.design(gpu,args.pilot)==config and first==rgb.verified(root/"encoded.json")
          and second==rgb.verified(root/"readouts.json"),"Changed while scoring")
    rgb.seal(root/"scores.json",book,args.verify)
    print("Verified shape readouts",len(NAMES),flush=True)


if __name__=="__main__":
    audit(run.options(False))
