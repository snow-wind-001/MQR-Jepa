"""Independently check real-camera codes, then score pose and action retrieval by episode."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_marker_response as optical
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_recorded_content as run

proof = run.baseline.fit.proof
sha,sim = run.sha,run.sim
VIEW = ("current","difference","pair")


def check_gates(tracks: np.ndarray, frames: np.ndarray) -> np.ndarray:
    checks = []
    for images,thrust in zip(tracks,frames,strict=True):
        n,p,m = images[:,2:5].T
        dx,dy = images[2,:2]-images[0,:2]
        u = complex(*thrust)
        v = complex(dx,dy)
        row = (min(p)>=64,min(n)>=16 and max(n)<=2048,min(n/(m+1./6))>=1.3*np.pi,
               optical.visible(images),abs(v)>=np.sqrt(max(n)/np.pi),
               abs(u)>1.e-6 and (v*u.conjugate()).real>=np.cos(np.pi/6)*abs(v)*abs(u))
        checks.append([all(row[:j+1]) for j in range(len(row))])
    return np.array(checks,bool)


def history(starts: np.ndarray) -> np.ndarray:
    import pyarrow.parquet as pq
    tab = pq.read_table(run.assets.BASE/run.assets.DATA,columns=["episode_index","action"])
    x = np.asarray(tab["action"].to_pylist())[:,:2]
    ep = tab["episode_index"].to_numpy()
    result = []
    for e,t in starts:
        ids = np.flatnonzero(ep==e)
        prior = x[ids[t-1]] if t else np.zeros(2)
        a = x[ids[t:t+25]]
        result.append(sum(a)+(prior-a[24])*.25)
    return np.stack(result)


def rebuild(view: str, book: dict) -> tuple[dict,dict]:
    from scipy.fft import dctn
    data = run.fit.retrieve(run.CACHE/(view+".npz"),book["views"][view])
    source = run.corpus(view)
    check(all(np.array_equal(data[k],source[k]) for k in ("frames","starts")),"Changed video order")
    pixels,idx = run.decoded(view,source["frames"])
    codes,points = [],[]
    for i in range(0,len(pixels),64):
        block = pixels[i:i+64]
        pooled = block.reshape(-1,16,14,16,14,3).sum((2,4),dtype=float)/(196*255.)
        coefficients = dctn(pooled,axes=(1,2),norm="ortho")[:,:8,:8]
        codes.append(coefficients.transpose(0,3,1,2).reshape(len(block),192))
        points.append(optical.markers(block))
    c = np.concatenate(codes)[idx]
    p = np.concatenate(points)[idx[:,[0,10,5]]]
    scale = run.baseline.normalization()
    normalized = (c-scale["center"])/scale["denominator"]
    check(np.max(abs(c-data["raw"]))<1.e-11 and np.max(abs(p-data["markers"]))<1.e-10
          and np.allclose(normalized,data["reference"],rtol=1.e-7,atol=1.e-7),
          "Unverified real RGB code")
    moves = history(data["starts"])
    check(np.array_equal(check_gates(p,moves),data["mask"]) and
          np.max(abs(moves-run.motion(source)))<1.e-11,"Different translation gate or prior action")
    return data,source


def matches(x: np.ndarray) -> np.ndarray:
    """All pairwise distances accumulated explicitly, with support row as secondary sort key."""
    start,goal = x[:,5].astype(float),x[:,10].astype(float)
    result = []
    for values in (start,goal-start,np.column_stack((start,goal))):
        neighbors = []
        for query in values[558:]:
            distance = np.square(values[:558]-query).sum(1)
            neighbors.append(np.lexsort((np.arange(558),distance))[:5])
        result.append(np.array(neighbors))
    return np.stack(result,1)


def unique_representation(x: np.ndarray, frames: np.ndarray, origins: np.ndarray) -> tuple:
    check(x.ndim==3 and x.shape[:2]==frames.shape and origins.shape==(len(x),2)
          and np.isfinite(x).all(),"Changed image codes")
    _,idx,reverse = np.unique(frames.ravel(),return_index=True,return_inverse=True)
    original = x.reshape(-1,x.shape[2]).astype(float)
    ep = np.repeat(origins[:,0],frames.shape[1])
    result = original[idx]
    check(np.array_equal(result[reverse],original) and np.array_equal(ep[idx][reverse],ep),
          "One raw frame has conflicting representations")
    return result,ep[idx]


def spectra(values: np.ndarray, episode: np.ndarray, certify: bool) -> dict:
    local = values.copy()
    for i in np.unique(episode):
        local[episode==i] -= values[episode==i].mean(0)
    info = dict(n=len(values))
    for name,x in (("global",values-values.mean(0)),("within",local)):
        spectrum = proof.theory.spectrum(x)
        info[name] = dict(rank=proof.theory.entropy_rank(spectrum),top=float(spectrum[0]),
                          rms=float(np.sqrt(np.mean(x*x))))
        if certify:
            _,entry = proof.bound(x,.25)
            info[name].update(min_rank=entry["min_entropy_rank"],max_top=entry["max_top"])
    return info


def trial(y: np.ndarray, idx: np.ndarray, episodes: np.ndarray, position: bool) -> tuple:
    """Estimate by five support neighbors. Weight windows equally within, then episodes equally."""
    check(idx.shape==(351,5) and np.issubdtype(idx.dtype,np.integer) and np.all((idx>=0)&(idx<558))
          and len(y)==len(episodes)==909 and np.all(episodes[558:]>=80) and np.all(episodes[:558]<80)
          and np.all(np.diff(np.sort(idx,1),axis=1)>0),"Invalid support neighbors")
    features = y.astype(float).reshape(909,-1)
    ref = features[:558].mean(0) if position else np.zeros(features.shape[-1])
    pred = features[idx].mean(1)
    truth = features[558:]
    mse_by_window = np.mean((pred-truth)**2,axis=1)
    default = np.mean((truth-ref)**2,axis=1)
    diversity = np.array([len(set(g)) for g in episodes[idx]])
    result = run.prior.by_episode(np.column_stack((mse_by_window,default,diversity)),episodes[558:])
    mse,base,distinct = result.mean(0)
    check(result.shape==(56,3) and base>0.,"Invalid units or no baseline variation")
    return dict(mse=float(mse),baseline=float(base),relative=float(mse/base),
                neighbors=float(distinct),better=int((result[:,0]<result[:,1]).sum())),result


def metrics(x: np.ndarray, idx: np.ndarray, source: dict, certify: bool=False) -> tuple:
    check(np.array_equal(idx,matches(x)),"Nearest neighbors changed")
    states = source["score_state"]
    goals = {"position":states[:,5],"displacement":states[:,10]-states[:,5],
             "command":source["raw"][:,25:]}
    features,ep = unique_representation(x[558:],source["frames"][558:],source["starts"][558:])
    table = dict(spectra=spectra(features,ep,certify))
    episodes = {}
    for j,key in enumerate(VIEW):
        table[key] = {}
        for target,values in goals.items():
            if (target=="position")!=(j==0):
                continue
            stats,detail = trial(values,idx[:,j],source["starts"][:,0],j==0)
            table[key][target] = stats
            episodes[key+"_"+target] = detail.tolist()
    return table,episodes


def coverage(mask: np.ndarray, ids: np.ndarray) -> dict:
    check(mask.shape==(len(ids),6) and mask.dtype==np.bool_ and not ((~mask[:,:-1])&mask[:,1:]).any(),
          "Gate should be nested")
    result = dict(n=len(ids),episodes=len(set(ids)))
    for name,active in zip(run.VISIBILITY,mask.T,strict=True):
        result[name] = dict(windows=int(active.sum()),episodes=len(set(ids[active])))
    return result


def audit(verify: bool) -> None:
    path = run.OUT/"submitted.json"
    receipt = read(path)
    check(read(path.with_suffix(".verified.json"))==dict(record=sha(path)) and
          receipt["design"]==sha(run.OUT/"design.json") and run.design()==read(run.OUT/"design.json")
          and set(receipt["views"])==set(run.VIEWS),"Incomplete real input pass")
    details = {}
    for view in run.VIEWS:
        data,source = rebuild(view,receipt)
        table = dict(coverage={},evaluation={},per_episode={})
        for part,sl in (("support",slice(0,558)),("evaluation",slice(558,None))):
            table["coverage"][part] = coverage(data["mask"][sl],data["starts"][sl,0])
        for j,name in enumerate(run.KINDS):
            x = data[name] if name in ("raw","reference") else source[name]
            score,entries = metrics(x,data["closest"][j],source,name=="reference")
            table["evaluation"][name] = score
            table["per_episode"][name] = entries
        details[view] = table
        print("Checked camera representations",view,len(data["starts"]),flush=True)
    check(receipt==read(path) and run.design()==read(run.OUT/"design.json"),"Changed source")
    sim.write(run.OUT/"scores.json",dict(submitted=sha(path),views=details),verify)
    print("Verified frozen content, translations and episode retrieval",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    audit(p.parse_args().verify)
