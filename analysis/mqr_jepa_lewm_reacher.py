"""Independently execute native Reacher internals, controls, released CEM and endpoint memory."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_lewm_pusht as public
from analysis import mqr_jepa_coast_observer as manual
from analysis.mqr_jepa_coast_impulse import actuators,ticks
from analysis.mqr_jepa_erasure_effects import holm
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import sha,signed
from experiments import mqr_jepa_lewm_reacher as run


def verify_camera(f, spec: dict, raw: dict) -> None:
    choices = np.asarray(spec["selection"])
    ids = choices[:,0]
    check(np.array_equal(raw["pixels"],f["pixels"][ids])
          and np.array_equal(raw["goal"],f["pixels"][ids+25]),"Wrong current or target")
    order = np.arange(2010000).reshape(10000,201)[:,:176].ravel()
    selected = []
    for k in ("public","pilot","dev"):
        pool = order[~np.isin(order//201,selected)]
        pick = np.sort(np.random.default_rng(run.SEEDS[k]).choice(pool[:-1],size=run.COUNT[k],replace=False))
        points = np.c_[pick,pick//201,pick%201]
        if k==spec["part"]:
            check(np.array_equal(points,choices), "Changed cohort")
        selected.extend(points[:,1].tolist())
        check(digest(points)==spec["common"]["groups"][k], "Different sampling")


def observe(raw: dict, slots: np.ndarray, scale) -> dict:
    """Take no goal token, future action, camera between decisions or episode prefix."""
    if not len(slots):
        return {}
    cmd = raw["1_command"].reshape(-1,25,2).copy()
    cmd *= scale.scale_
    cmd += scale.mean_
    return dict(before=raw["pixels"][slots],after=raw["cameras"][4][slots],
                start=raw["0_path"][:,1][slots],pred=raw["0_path"][:,2:-1][slots],
                measured=raw["1_path"][:,1],normalized=raw["0_command"][slots],
                previous=np.zeros((len(slots),5,2),np.float32),
                first=raw["sent"].swapaxes(0,1)[slots,:25],queue=cmd)


def rebuild(x: dict, a: dict) -> float:
    if not x:
        check(a["queues"].shape==(len(run.NAMES),0,25,2),"Invented control")
        return 0.
    expected = manual.recover(x,["full","residual"])
    check(np.array_equal(expected["valid"],a["valid"]) and a["energy"].max()<1.e-12,
          "Invalid camera or energy identity")
    for k in ("full","recent","knots","bend"):
        check(np.allclose(expected[k],a[k],rtol=0.,atol=1.e-11),"Changed physical estimate "+k)
    plan = x["queue"]
    opposite = plan.copy()
    index = run.coast.model.METHODS.index("ring")
    v = expected["full"][:,index]
    pulse = v/np.maximum(5.,np.linalg.norm(v,axis=1,keepdims=True)/.12)
    opposite[:,:5] = opposite[:,:5].astype(float)+np.where(a["valid"][:,None],pulse,0.)[:,None]
    full = expected["plans"][:,0].transpose(1,0,2,3)
    test = np.stack((plan,*full,expected["plans"][:,1,index],plan,opposite))
    gap = float(abs(a["queues"]-test).max())
    check(gap<1.e-6 and np.array_equal(test[0],a["queues"][0]) and
          np.array_equal(a["queues"][0],a["queues"][run.NAMES.index("cleared")]) and
          np.all(a["queues"][:,:,5:]==plan[None,:,5:]),"Incorrect motor revision")
    return gap


def replay(f, env, spec: dict, raw: dict, x: dict, trace: dict) -> tuple:
    """Take the two 20 ms repeats separately. Never step past a native hit."""
    n = len(spec["selection"])
    hit = np.zeros((len(run.NAMES),n),np.int64)
    substeps = np.zeros_like(hit)
    motor = np.zeros((len(hit),n,100,2))
    sent = np.zeros((len(hit),n,50,2))
    poses = np.zeros_like(sent)
    check(env.action_repeat==2,"Wrong native speed")
    for i,(idx,_,_) in enumerate(spec["selection"]):
        initial = f["qpos"][idx],f["qvel"][idx]
        goal = f["qpos"][idx+25]
        after = np.flatnonzero(x["slots"]==i)
        for k in range(len(hit)):
            env.reset(seed=spec["config"]["seed"]+i)
            env.set_state(*initial)
            env.set_target_qpos(goal)
            p = env.env.physics
            for step in range(50):
                if step<25:
                    action = raw["sent"][step,i]
                else:
                    check(len(after)==1, "Missing new plan")
                    action = x["queues"][k,after[0],step-25]
                sent[k,i,step] = action
                for tick in range(2):
                    t = env.env.step(action.astype(env.action_spec_dtype))
                    torque = p.data.actuator_force.copy()
                    check(np.allclose(torque,np.clip(action,-1.,1.),rtol=0.,atol=1.e-12),
                          "Actuator transmission changed")
                    motor[k,i,2*step+tick] = torque
                    done = bool((abs(p.data.qpos-goal)<.05).all())
                    check(done==t.last(),"Changed qpos match")
                    if done:
                        break
                poses[k,i,step] = p.data.qpos
                if done:
                    hit[k,i] = step+1
                    break
                if not k and step==24:
                    check(np.array_equal(env.render(),raw["cameras"][4,i]),"Different replan RGB")
            substeps[k,i] = ticks(env,step+1,done)
    check(np.array_equal(trace["hit"],hit) and np.array_equal(trace["poses"],poses),
          "Changed terminal pose or physical hit")
    return substeps, motor, sent


class SharedPlans:
    """World playback of committed commands with a branch starting only at decision two."""
    def __init__(self, raw, slots, plans):
        self.raw, self.slots, self.plans, self.t = raw,slots,plans,0

    def set_env(self, env):
        self.env = env

    def get_action(self, info):
        i = self.t
        self.t += 1
        if i<25:
            return self.raw["sent"][i].copy()
        active = np.flatnonzero(~np.asarray(info["terminated"],bool).ravel())
        if i==25:
            check(np.array_equal(active,self.slots) and
                  np.array_equal(info["pixels"][active,-1],self.raw["cameras"][4,active]),
                  "Wrong online fork")
        u = np.zeros_like(self.raw["sent"][0])
        u[self.slots] = self.plans[:,i-25]
        return u


def effects(episodes: np.ndarray, hit: np.ndarray, steps: np.ndarray, motor: np.ndarray,
            sent: np.ndarray) -> dict:
    videos, ix = np.unique(episodes,return_inverse=True)
    sizes = np.bincount(ix)
    draw = np.random.default_rng(395589).integers(0,len(videos),size=(10000,len(videos)))
    stats, pairs = {},{}
    for k,name in enumerate(run.NAMES):
        stop = np.where(hit[k]>0,hit[k],50)
        stats[name] = dict(success=int((hit[k]>0).sum()),early=int(((hit[k]>0)&(hit[k]<=25)).sum()),
                           steps=int(stop.sum()),substeps=int(steps[k].sum()),first=hit[k].tolist(),
                           outside=int((np.abs(sent[k])>1.).any(-1).sum()))
        if name=="ring":
            continue
        m = run.NAMES.index("ring")
        d = (hit[m]>0).astype(int)-(hit[k]>0).astype(int)
        timed = np.arange(100)<np.minimum(steps[m],steps[k])[:,None]
        common = np.arange(50)<np.minimum(np.where(hit[m],hit[m],50),stop)[:,None]
        changed = ((motor[k]!=motor[m]).any(2)&timed).any(1)
        revised = ((sent[k]!=sent[m]).any(2)&common).any(1)
        check(np.all((d==0)|changed) and np.all(changed<=revised),"Physical effect without motor change")
        by_video = np.bincount(ix,weights=d).astype(int)
        boot = by_video[draw].sum(1)/sizes[draw].sum(1)
        pairs[name] = dict(net=int(d.sum()),saved=int((d>0).sum()),lost=int((d<0).sum()),
                           requested=int(revised.sum()),changed=int(changed.sum()),
                           interval=np.quantile(boot,[.025,.975]).tolist(),p=public.exact(by_video.tolist()))
    adjusted = holm({k:v["p"] for k,v in pairs.items()})
    for name,r in pairs.items():
        r["holm"] = adjusted[name]
    return dict(videos=len(videos),arms=stats,contrasts=pairs)


@torch.inference_mode()
def main() -> None:
    args = run.base.options()
    root,cache = run.paths(args)
    upstream,cfg,dataset,scale,spec = run.inputs(args)
    record, description = signed(root/"submitted.json"),signed(root/"plans.json")
    check(read(root/"design.json")==spec and record["design"]==description["design"]==sha(root/"design.json")
          and record["plans"]==sha(root/"plans.json"),"Invalid release or design")
    raw = run.archive.retrieve(cache/"world.npz",description["world"])
    a = run.archive.retrieve(cache/"estimates.npz",description["control"])
    trace = run.archive.retrieve(cache/"execution.npz",record["traces"])
    active = np.flatnonzero(raw["alive"][25]) if len(raw["alive"])>25 else np.empty(0,int)
    x = observe(raw,active,scale)
    check(np.array_equal(a["slots"],active) and description["inputs"]=={k:digest(v) for k,v in x.items()},
          "Different decision inputs")
    error = rebuild(x,a)
    net = upstream.swm.wm.utils.load_pretrained(cfg.policy).eval().requires_grad_(False).cuda()
    net.interpolate_pos_encoding = True
    power = torch.ones(25,device="cuda:0",dtype=torch.float64)
    calls = public.stages(raw,scale,"original",power,cfg.seed)
    checked = public.official(raw,cfg,upstream,"original",power,net,calls)
    with run.native.renderer() as gl:
        baseline = run.base.replay_world(upstream,cfg,dataset,spec,public.PhysicalReplay(raw))
    check(all(np.array_equal(raw[k],v) for k,v in baseline.items()) and gl==description["gl"],
          "Original World reproduction failed")
    k = run.NAMES.index("ring")
    with run.native.renderer() as other:
        main_arm = run.base.replay_world(upstream,cfg,dataset,spec,SharedPlans(raw,active,a["queues"][k]))
    check(np.array_equal(np.where(main_arm["success"],main_arm["hit"].argmax(0)+1,0),trace["hit"][k])
          and gl["gl"]==other["gl"],"Changed main-arm World score")
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    env = ReacherDMControlWrapper(task="qpos_match",seed=0)
    try:
        with h5py.File(run.DATA,"r",swmr=True) as f:
            verify_camera(f,spec,raw)
            env.reset(seed=0)
            actuators(env)
            substeps,motor,sent = replay(f,env,spec,raw,a,trace)
    finally:
        env.close()
    score = effects(np.asarray(spec["selection"])[:,1],trace["hit"],substeps,motor,sent)
    run.seal(root/"audit.json",dict(submitted=sha(root/"submitted.json"),active=active.tolist(),
             verified=checked, motor=digest(motor),peak=error, fallback=int((~a["valid"]).sum()) if len(active)
             else 0, **score),args.verify)
    print("Verified released planning and motor forces",len(spec["selection"]),len(run.NAMES))


if __name__=="__main__":
    main()
