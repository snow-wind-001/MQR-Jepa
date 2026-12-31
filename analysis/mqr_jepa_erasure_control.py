"""Reconstruct native states, causal replans, and upstream CEM check requests independently."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_erasure_data as camera
from analysis import mqr_jepa_erasure_forecast as observer
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import sha,signed
from experiments import mqr_jepa_erasure_control as run
from mqr.jepa import erasure_memory as mem

fit, data = run.fit,run.data


def verify_standardized(plan: np.ndarray, requests: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Rebuild actuator signals independently with sklearn's fit-time units."""
    from sklearn.preprocessing import StandardScaler
    check(plan.shape==(len(requests),5,10) and plan.dtype==np.float32 and
          requests.shape==(len(requests),25,2) and requests.dtype==np.float32 and
          np.isfinite(requests).all(), "Invalid native requests")
    if len(plan)==0:
        return np.empty((0,5,5,2),np.float32)
    scaler=StandardScaler()
    scaler.mean_,scaler.scale_=scale
    rebuilt=scaler.inverse_transform(plan.reshape(-1,2)).reshape(requests.shape)
    check(np.array_equal(rebuilt,requests),"Different action inverse scale")
    raw=scaler.transform(np.minimum(np.maximum(rebuilt,-1.),1.).reshape(-1,2))
    return raw.reshape(-1,5,5,2)


def replay(env,f,origins: list,stored: dict,visible: bool,hidden: str) -> tuple:
    """Independent native execution with every sample stopping at its first hit."""
    slots,images,records=[],[],[]
    first,second = stored["first_request"],stored["second_request"]
    for i,(e,t) in enumerate(origins):
        row=int(f["ep_offset"][e])+t
        env.reset(seed=11+i)
        env._set_state(f["proprio"][row])
        env._set_goal_state(f["proprio"][row+25])
        positions=[]
        frames=[]
        sent=[]
        for j in range(50):
            if j==25:
                slots.append(i)
                check(len(frames)==5 and len(second)>=len(slots)
                      and stored["slots"][len(slots)-1]==i,"Missing replan")
                if visible:
                    images.extend(frames)
            command = first[i,j] if j<25 else second[len(slots)-1,j-25]
            sent.append(command)
            _,_,hit,truncated,_ = env.step(command.copy())
            check(not truncated,"Unexpected truncation")
            positions.append(env.agent_position.numpy().copy())
            if hit:
                break
            if j<25 and j%5==4:
                image = env.render().copy() if visible else camera.hidden_image(env)
                if not visible:
                    check(digest(image)==hidden,"A hidden pixel leaked")
                frames.append(image)
        p=np.asarray(positions)
        # The environment uses the float32 norm and a strict 16-pixel threshold.
        dist=torch.linalg.vector_norm(torch.from_numpy(p)-env.target_position,dim=1)
        check(not (dist[:-1]<16.).any() and bool(dist[-1]<16.)==bool(hit), "Wrong native first hit")
        records.append(dict(slot=i,success=int(hit),stop=len(positions),issued=digest(np.array(sent)),
                            positions=digest(p),distance=float(dist[-1])))
    check(np.array_equal(np.asarray(slots),stored["slots"]) and len(slots)==len(second),
          "Unexpected active rows")
    return records,np.array(slots,np.int64),images


def independent_sensor(models,view: mem.Prefix,sensor: str) -> np.ndarray:
    if sensor=="visible":
        return view.images[:,-1].cpu().numpy()
    c = models.chart(view.images[:,:2].contiguous())
    v = (view.blocks[:,0]*models.stats[1]+models.stats[0]).clamp(-1.,1.).sum(1)/20.
    gain=(((v*(c[:,1]-c[:,0])).sum(1,keepdim=True)+1./64.)/
          (v.square().sum(1,keepdim=True)+1./64.)).clamp(.75,1.25)
    return observer.manual(models,view,sensor,gain).cpu().numpy()


def upstream(models,name: str,weight: int,slot: int,stage: int,idx: int,arr: dict) -> dict:
    """One actual native-solver request per phase and cell, including a real second solve."""
    code="first" if not stage else "second"
    x=torch.from_numpy(arr[code+"_current"][idx]).to("cuda:0")
    g=torch.from_numpy(arr["goal"][slot]).to("cuda:0")
    m=getattr(models,run.policy(name)[1])
    original=run.reference.official(m,x,g,run.SEED+1000*weight+2*int(slot)+stage)
    for key,a in original._asdict().items():
        check(np.array_equal(a.numpy(),arr[code+"_"+key][idx]),"Upstream solver changed "+key)
    return dict(slot=int(slot),stage=stage,action=digest(original.mean.numpy()))


def compare(new: dict,ref: dict,record: dict,anchor: dict) -> dict:
    """Use only the common portion of commands actually delivered to the motor."""
    i = record["slot"]
    check(i==anchor["slot"],"Unpaired action")
    length = min(record["stop"],anchor["stop"])

    def applied(plan):
        first=plan["first_request"][i]
        if length<=25:
            return first[:length]
        j,=np.flatnonzero(plan["slots"]==i)
        return np.concatenate((first,plan["second_request"][j,:length-25]))

    a,b=applied(new),applied(ref)
    delta=np.abs(a.astype(float)-b.astype(float))
    motor=np.abs(np.clip(a,-1.,1.)-np.clip(b,-1.,1.))
    diff=np.flatnonzero(motor.any(1))
    check((len(diff)>0 or (record["stop"]==anchor["stop"] and record["success"]==anchor["success"]
                        and record["positions"]==anchor["positions"])), "Effect with identical controls")
    return dict(first=int(diff[0]+1 if len(diff) else 0),peak=float(motor.max()),
                request_peak=float(delta.max()))


@torch.inference_mode()
def main() -> None:
    args=run.options()
    gpu=data.setup()
    cfg=run.design(args.pilot,gpu)
    folder,cache=run.folders(args.pilot)
    check(cfg==read(folder/"design.json"),"Changed control design")
    records, plans, audits, changed = {},{},{},{}
    n=cfg["n"]
    spec,hidden,views,models,expected=run.load(cfg,args.seed)
    scale=np.asarray(spec["scale"])
    references={}
    for name in run.NAMES:
        key=f"s{args.seed}-{name}"
        path=folder/"plans"/(key+".json")
        check(run.complete(folder,cache,name,args.seed,True),"Missing precommit")
        references[name]=sha(path)
        plans[name]=fit.archive.retrieve(cache/(key+".npz"),signed(path)["arrays"])
    with h5py.File(data.DB,"r",swmr=True) as f,run.native.simulator("tworoom") as env:
        for j,name in enumerate(run.NAMES):
            x=plans[name]
            visible=name=="visible"
            sensor,_=run.policy(name)
            original=views[visible]
            pre=independent_sensor(models,original.past,sensor)
            check(np.array_equal(original.goal[:n].cpu().numpy(),x["goal"])
                  and np.array_equal(pre[:n],x["first_current"])
                  and (visible or np.array_equal(pre,expected[sensor])), "Forecast or goal substitution")
            motion=verify_standardized(x["first_mean"],x["first_request"],scale)
            verify_standardized(x["second_mean"],x["second_request"],scale)
            records[name],slots,images=replay(env,f,spec["origins"][:n],x,visible,hidden)
            check(np.array_equal(motion[slots],x["applied"]), "Used unapplied commands at replan")
            first=(j*29+args.seed*23)%n
            audits[name]=[upstream(models,name,args.seed,first,0,first,x)]
            if len(slots):
                if visible:
                    buf = np.concatenate([camera.independent(models.frozen,np.stack(images[k:k+128]))
                                          for k in range(0,len(images),128)]).reshape(len(slots),5,192)
                    actual=torch.from_numpy(buf).to("cuda:0")
                else:
                    actual=models.empty.repeat(len(slots),5,1)
                check(np.array_equal(actual.cpu().numpy(),x["observed"]), "Different observations at replan")
                live=torch.as_tensor(slots,device=actual.device)
                history=mem.Prefix(torch.cat((original.past.images[live],actual),1),
                    torch.cat((original.past.blocks[live],torch.from_numpy(motion[slots]).to("cuda:0")),1))
                check(np.array_equal(independent_sensor(models,history,sensor),x["second_current"]),
                      "Unreplayable second state")
                index=(j*31+args.seed*7)%len(slots)
                audits[name].append(upstream(models,name,args.seed,slots[index],1,index,x))
            else:
                check(not x["observed"].size and not x["second_current"].size, "Considered stopped slots")
            changed[name]=[compare(x,plans["ring"],a,b) for a,b in zip(records[name],records["ring"],strict=True)]
            print("Replayed erased control",args.seed,name,flush=True)
    check(cfg==run.design(args.pilot,gpu),"Changed study")
    result=dict(design=sha(folder/"design.json"),seed=args.seed,sources=spec["origins"][:n],
                plans=references,rows=records,effects=changed,upstream=audits)
    fit.seal(folder/f"audit-{args.seed}.json",result,args.verify)
    print("Verified erased controls",args.seed,n,len(plans),flush=True)


if __name__=="__main__":
    main()
