"""Check the raw-frame similarity fit and time profile in independent double precision."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_content_update as audit
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_marker_response as run

sha,sim,fit = run.sha,run.sim,run.fit


def markers(images: np.ndarray) -> np.ndarray:
    points = []
    for frame in images.reshape(-1,224,224,3):
        c = np.ptp(frame.astype(float),axis=2)
        mask = c>=.9*c.max()
        xy = np.argwhere(mask)[:,::-1]
        mean = xy.mean(0)
        trace = ((xy-mean)**2).sum()/len(xy)
        points.append([*mean,len(xy),np.max(c),trace,*frame[mask].sum(0)/len(xy)])
    return np.array(points).reshape(*images.shape[:-3],8)


def visible(tracks: np.ndarray) -> bool:
    if len(tracks)==0 or tracks.shape[1]!=8:
        raise ValueError("Missing marker")
    color = tracks[:,5:].copy()
    color -= color.mean(axis=1)[:,None]
    color /= np.maximum(np.linalg.norm(color,axis=1)[:,None],1.e-12)
    size,peak,spread = tracks[:,2:5].T
    return bool(min(peak)>=64 and min(size)>=16 and max(size)<=2048 and max(size)<=2*min(size)
                and min(size/(2*np.pi*(spread+1./6)))>=.65 and np.min(color@color.T)>=.9)


def shape(v,kind: str) -> np.ndarray:
    n = len(v.start)
    keys = []
    for j in (0,1):
        z = np.column_stack((v.start[:,j],v.predictions[:,j].reshape(n,-1))).astype(float).reshape(n,6,-1)
        u = v.actions[:,j].astype(float).reshape(n,5,5,-1).mean(2)
        sensory = np.diff(z,axis=1)/np.sqrt(2*z.shape[-1])
        motor = u/np.sqrt(2*u.shape[-1])
        q = sensory if kind=="vision" else motor if kind=="command" else np.concatenate((sensory,motor),2)
        # Each profile reads post-event states. Reconstruct all visible prefixes.
        keys.append(post_states(q,kind))
    scale = np.ones((n,25))
    if kind!="uniform":
        similarity = np.einsum("bd,btd->bt",keys[0][:,-1],keys[1])
        scale = np.repeat(np.exp(similarity),5,axis=1)
    return scale*np.arange(1,26)


def post_states(q: np.ndarray,kind: str) -> np.ndarray:
    states = []
    for j in range(1,6):
        if kind=="lag":
            b = np.zeros_like(q)
            b[:,:j] = q[:,:j][:,::-1]
            feature = b.reshape(len(b),-1)
        elif kind=="sum":
            feature = q[:,:j].sum(1)
        elif kind=="instant":
            feature = q[:,j-1]
        else:
            h = np.zeros_like(q[:,0])
            s = np.ones(len(q))
            order = list(range(j))
            if kind=="swap" and j>=3:
                order[1:3] = [2,1]
            for t in order:
                amp = np.linalg.norm(q[:,t],axis=1)
                unit = np.divide(q[:,t],amp[:,None],out=np.zeros_like(h),where=amp[:,None]!=0)
                theta = np.arctan(amp)
                a = (h*unit).sum(1)
                h += ((np.cos(theta)-1)*a+np.sin(theta)*s)[:,None]*unit
                s = s*np.cos(theta)-a*np.sin(theta)
            states.append(np.column_stack((h,s)))
            continue
        h = np.column_stack((feature,np.ones(len(q))))
        states.append(h/np.linalg.norm(h,axis=1)[:,None])
    return np.stack(states,1)


def decision(points: np.ndarray, previous: np.ndarray, commands: np.ndarray, weights: np.ndarray,
             limit: float, kind: str) -> tuple:
    def two(v):
        return complex(float(v[0]),float(v[1]))

    k = 0. if kind=="plain" else .25
    u = [two(a) for a in commands[0]]
    plan = [two(a) for a in commands[1]]
    f = sum(u)+k*(two(previous)-u[-1])
    x,g,y = [two(p) for p in points]

    def close(z):
        return (abs(z)>=np.sqrt(max(points[:,2])/np.pi)
                and (z*f.conjugate()).real>=abs(z)*abs(f)*np.sqrt(.75))

    active = visible(points) and abs(f)>1.e-6 and close(y-x) and (kind!="goal" or close(g-x))
    coeff = ((g if kind=="goal" else y)-x)/f if active else 0j
    if kind=="scalar":
        coeff = complex(coeff.real)

    def integrate(j):
        return sum(plan[:j])+k*(u[-1]-plan[j-1])

    offset = (g-y)/coeff-integrate(25) if active else 0j
    factor = (-1 if kind=="reverse" else 1)*weights/(sum(weights)-k*weights[-1])
    shift = np.outer(factor,[offset.real,offset.imag])
    proposal = commands[1].copy()
    for j,row in enumerate(shift):
        proposal[j,:2] = proposal[j,:2].astype(float)+row/(max(1.,np.hypot(*row)/limit))
    predicted = [y+coeff*integrate(j) for j in (5,15,25)]
    return (proposal,active,[coeff.real,coeff.imag],[offset.real,offset.imag],weights,shift,
            [[p.real,p.imag] for p in predicted])


def verify(v, previous: np.ndarray, scale: np.ndarray, results: dict) -> float:
    points = markers(v.pixels)
    u = np.stack([audit.paired.physical.alternative.verify.ref.inverse(v.actions[:,j],scale) for j in (0,1)],1)
    check(np.array_equal(results["nominal"],u[:,1]),"Changed physical command units")
    peak = audit.gap(points,results["tracks"])
    limit = np.hypot(*scale[1,:2])/np.sqrt(2.)
    for i,kind in enumerate(run.net.MODES):
        weights = shape(v,kind)
        expect = [decision(p,a,r,b,limit,kind) for p,a,r,b in zip(points,previous,u,weights,strict=True)]
        for field,data in zip(run.net.Adjustment._fields,zip(*expect,strict=True),strict=True):
            submitted = results[field][:,i]
            if field in ("command","eligible"):
                check(np.array_equal(np.asarray(data),submitted),"Changed "+kind+" "+field)
            else:
                peak = max(peak,audit.gap(np.asarray(data),submitted))
    return peak


def source(args) -> tuple:
    root,cache = run.roots(args)
    spec = read(root/"design.json")
    entry = read(root/"requests.json")
    check(spec==run.design(args,spec["source"]["gpu"]) and entry["design"]==sha(root/"design.json")
          and entry["batches"].keys()==spec["source"]["sources"].keys()
          and (args.pilot or read(root/"requests.verified.json")==dict(record=sha(root/"requests.json"))),
          "Unverified marker input")
    return root,cache,entry


def inspect(args) -> None:
    root,cache,book = source(args)
    receipts = {}
    for key,active,v,old,scale in run.cases(args):
        record = fit.retrieve(cache/(key+".npz"),book["batches"][key])
        check(np.array_equal(active,record["live"]),"Changed eligible history")
        if active.any():
            check(record["command"].dtype==np.float32 and record["eligible"].dtype==np.bool_
                  and record["eligible"].shape==(int(active.sum()),len(run.net.MODES)),"Malformed proposal")
            error = verify(v,old,scale,record)
        else:
            check(set(record)=={"live"},"Fabricated proposal")
            error = 0.
        receipts[key] = dict(error=error,live=digest(active))
        print("Checked translational corrections",args.task,key,flush=True)
    check(book==source(args)[2] and receipts.keys()==book["batches"].keys(),"Missing proposals")
    sim.write(root/"audit.json",dict(source=sha(root/"requests.json"),batches=receipts),args.verify)
    print("Verified one-transition calibrations",args.task,len(receipts),flush=True)


if __name__=="__main__":
    inspect(run.inputs.options(__doc__))
