"""Independent checks for the on-trajectory JEPA call, the one-row fit, and motor proposals."""
from __future__ import annotations

import numpy as np
import torch

from analysis import mqr_jepa_object_reference as obj
from analysis import mqr_jepa_state_reference as state
from analysis.mqr_jepa_intact_audit import check
from experiments import mqr_jepa_contact_feedback as run

fb = run.fb


def match(x: np.ndarray, y: np.ndarray, tolerance: float, stage: str) -> float:
    check(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "Bad arrays at "+stage)
    gap = float(np.abs(x.astype(float)-y).max(initial=0.))
    check(gap<=tolerance, f"Discrepancy {stage} {gap:.10g}")
    return gap


@torch.no_grad()
def dream(model, start: np.ndarray, issued: np.ndarray, stats: np.ndarray, saved: np.ndarray) -> np.ndarray:
    """Manually reconstruct all 1,2,3,3,3 contexts from physical requests."""
    centered = (issued.astype(float)-stats[0]).astype(np.float32)
    x = torch.from_numpy((centered.astype(float)/stats[1]).astype(np.float32).reshape(len(start),5,10))
    frames = [torch.from_numpy(start)]
    for j in range(5):
        p = max(0,j-2)
        z = torch.stack(frames[p:],1)
        h = model.predictor(z,model.action_encoder(x[:,p:j+1].contiguous()))
        next_state = model.pred_proj(h.flatten(0,1)).reshape_as(z)
        frames.append(next_state[:,-1])
    match(torch.stack(frames[1:],1).numpy(),saved,2.e-5,"changed command rollout")
    return np.diff(np.concatenate((start[:,None],saved),1),axis=1).astype(float)


def predict(net: dict, spec, image: np.ndarray, prev: np.ndarray, issued: np.ndarray,
            dz: np.ndarray, coeff: list, first: bool) -> tuple[np.ndarray,np.ndarray]:
    motion = [coeff[0],0.] if first and not spec.boundary else coeff
    physical = obj.inputs(image,prev,issued.astype(float),*motion)
    pose,h,q = state.forward(net,spec.model,physical,dz,spec.left if first else spec.right)
    if first and (spec.pose_only_swap or spec.key_only_swap):
        alt = state.forward(net,spec.model,physical,dz,"swap")
        if spec.pose_only_swap:
            pose = alt[0]
        if spec.key_only_swap:
            h,q = alt[1:]
    if spec.key=="constant":
        return pose,np.ones((*pose.shape[:2],1))
    if spec.key=="fifo":
        raw = np.zeros((len(q),5,240))
        for j in range(5):
            raw[:,j,:(j+1)*48] = q[:,:j+1].reshape(len(q),-1)
    elif spec.key=="total":
        raw = np.cumsum(issued.astype(float),1)[:,4::5]
    elif spec.key=="history":
        raw = h-net["initial"]
    elif spec.key=="last":
        raw = q
    else:
        raise ValueError("Unknown kernel")
    den = np.linalg.norm(np.concatenate((raw,np.ones_like(raw[:,:,:1])),axis=-1),axis=-1,keepdims=True)
    return pose,raw/den


def identify(k: np.ndarray, forecast: np.ndarray, start: np.ndarray, arrived: np.ndarray,
             goal: np.ndarray, kind: str) -> tuple:
    usable = obj.valid(start)&obj.valid(arrived)&obj.valid(goal)
    response = obj.relative(start,arrived[:,None])[0][:,0]
    if kind=="target":
        forecast = obj.relative(start,goal[:,None])[0][:,0]
    r = response-forecast
    if kind=="remaining":
        r = -obj.relative(arrived,goal[:,None])[0][:,0]
    if kind=="transport":
        turn = obj.pair(start[:,1,4:6])*obj.pair(arrived[:,1,4:6]).conj()
        r = obj.coords(obj.pair(r.reshape(len(r),2,2))*turn[:,None]).reshape(len(r),4)
    r /= np.maximum(1.,2*np.linalg.norm(r,axis=1,keepdims=True))
    r[~usable] = 0.
    if kind=="zero":
        r[:] = 0.
    elif kind=="negate":
        r *= -1.
    elif kind=="mismatch":
        take = np.flatnonzero(usable)
        if len(take)>1:
            r[take] = r[np.r_[take[-1],take[:-1]]]
        else:
            r[:] = 0.
    # Solve the full primal system once per example. Production stores the dual vector.
    kernel = np.eye(k.shape[1])+k[:,:,None]*k[:,None,:]
    dual = np.linalg.solve(kernel,k[:,:,None])[:,:,0]
    dual[~usable] = 0.
    return dual,r,usable


def basis() -> np.ndarray:
    contrast = np.vstack([np.repeat(np.eye(4)-.25,5,axis=0),np.zeros((5,4))])
    return np.kron(contrast,np.eye(2)).T.reshape(8,25,2)


def derivative(net: dict, spec, image: np.ndarray, previous: np.ndarray, u: np.ndarray,
               dz: np.ndarray, coeff: list, unit: float, key: np.ndarray, error: np.ndarray) -> tuple:
    raw,query = predict(net,spec,image,previous,u,dz,coeff,False)
    a = np.einsum("btf,bf->bt",query,key)
    value = raw+a[:,:,None]*error[:,None]
    epsilon = 2.e-5
    direction = basis()*(unit*epsilon)
    pair = np.concatenate([u[None]+direction[:,None],u[None]-direction[:,None]],axis=0)
    n = len(u)
    def repeat(x):
        return np.tile(x,(16,)+(1,)*(x.ndim-1))
    pose,q = predict(net,spec,repeat(image),repeat(previous),pair.reshape(-1,25,2),repeat(dz),coeff,False)
    if spec.detach_query:
        q = repeat(query)
    gain = np.einsum("jbtf,bf->jbt",q.reshape(16,n,5,-1),key)
    pred = pose.reshape(16,n,5,4)+gain[...,None]*error[None,:,None]
    return value,a,((pred[:8,:,-1]-pred[8:,:,-1])/(2*epsilon)).transpose(1,2,0)


def solve(j: np.ndarray, target: np.ndarray, corrected: np.ndarray, usable: np.ndarray,
          nominal: np.ndarray, late: np.ndarray, unit: float, reverse: bool) -> tuple:
    """Solve in eight coordinates and bound both signs by bisection over the 25 commands."""
    jt = j.transpose(0,2,1)
    normal = jt@j+.125*np.eye(8)
    free = np.linalg.solve(normal,jt@(target-corrected)[:,:,None])[:,:,0]
    raw = np.einsum("bi,itc->btc",free,basis())
    on = (np.abs(raw).max((1,2))>0.) & usable
    prior = (late.astype(float)-nominal)/unit
    lo,hi = np.zeros(len(j)),on.astype(float)
    for _ in range(55):
        mid = (lo+hi)*.5
        trial = raw*mid[:,None,None]
        valid = (np.linalg.norm(trial,axis=2)<=.5).all(1)
        for branch in (prior+trial,prior-trial):
            valid &= ((np.linalg.norm(branch,axis=2)<=1.)|(raw==0).all(2)).all(1)
        lo,hi = np.where(valid,mid,lo),np.where(valid,hi,mid)
    return free,lo,raw*lo[:,None,None]*(-unit if reverse else unit)


def check_method(name: str, net: dict, initial: np.ndarray, previous: np.ndarray,
                 first: np.ndarray, x: np.ndarray, goal: np.ndarray, slots: np.ndarray,
                 left: dict, right: dict, da: np.ndarray, db: np.ndarray, coeff: list,
                 unit: float) -> dict:
    spec = fb.METHODS[name]
    def field(k):
        return right[name+"_"+k]
    pred,feature = predict(net,spec,initial,previous,first,da,coeff,True)
    pose = pred[:,-1]
    key = feature[:,-1]
    first_gap = max(match(v,left[name+"_"+k],2.e-10,"first "+k) for k,v in
                    dict(forecast=pose,key=key,valid=obj.valid(initial)).items())
    dual,r,ok = identify(key[slots],pose[slots],initial[slots],x,goal,spec.evidence)
    memory_gap = max(match(v,field(k),2.e-10,"memory "+k) for k,v in dict(key=dual,error=r,valid=ok).items())
    target = obj.relative(x,goal[:,None])[0][:,0]
    nominal,late = right["nominal"],right["late"]
    result,coefficient,j_fd = derivative(net,spec,x,first[slots,-1],late,db,coeff,unit,dual,r)
    j_fd[~ok] = 0.
    check(np.array_equal(field("available"),ok) and np.abs(coefficient).max()<=.5+1.e-12,
          "Invalid sensor support")
    terminal_gap = max(match(v,field(k),2.e-10,"second "+k) for k,v in
                       dict(predicted=result,target=target,multiplier=coefficient).items())
    jac = field("derivative")
    fd_gap = match(j_fd,jac,2.e-6,"query and geometry derivative "+name)
    free,gain,shift = solve(jac,target,result[:,-1],ok,nominal,late,unit,spec.reverse)
    projection = max(match(v,field(k),2.e-9,"damped step "+k) for k,v in
                     dict(free=free,gain=gain,shift=shift).items())
    plan = field("issue")
    rounding = np.abs(np.spacing(plan)).astype(float)
    check(plan.dtype==np.float32 and (np.abs(late.astype(float)+field("shift")-plan)<=.5*rounding+1.e-14).all()
          and np.array_equal(plan[~ok],late[~ok]) and np.array_equal(plan[:,20:],late[:,20:])
          and ((np.linalg.norm(plan.astype(float)-nominal,axis=2)/unit)<=1.+4.e-6).all()
          and np.abs(shift.sum(1)).max()<1.e-10,"Infeasible issued path")
    return dict(first=first_gap,memory=memory_gap,terminal=terminal_gap,derivative=fd_gap,
                projection=projection,rounded_sum=float(np.linalg.norm(
                    (plan.astype(float)-late).sum(1),axis=1).max()))
