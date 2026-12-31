"""Released LeWM Reacher under matched observation, command and CEM constraints."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import sha,signed
from experiments import mqr_jepa_lewm_pusht as base
from experiments import mqr_jepa_coast_observer as coast
from experiments import mqr_jepa_reacher_native as native
from mqr.jepa.coast import cancel_impulse

SEEDS = dict(public=42, pilot=194279, dev=194277)
COUNT = dict(public=50, pilot=3, dev=50)
NAMES = ("original",)+coast.model.METHODS+("residual","cleared","opposite")
DATA = base.HOME/"datasets/reacher.h5"
WEIGHTS = base.HOME/"lewm/reacher"
OUT,CACHE = base.released.BASE/"lewm_reacher",base.HOME/"cache/lewm_reacher"
seal,archive = base.seal, base.archive


def paths(args) -> tuple[Path,Path]:
    if args.pilot:
        path = CACHE/f"trial{args.pilot}"
        return path,path/"arrays"
    return OUT/args.part,CACHE/args.part


def partition(episodes: np.ndarray, steps: np.ndarray, lengths: np.ndarray) -> dict:
    """Use the original sampling endpoint and skip already allocated videos only in local groups."""
    rows = np.flatnonzero(steps<=lengths[episodes]-26)
    result, seen = {}, set()
    for k in ("public","pilot","dev"):
        pool = rows if not seen else rows[~np.isin(episodes[rows],list(seen))]
        pos = np.random.default_rng(SEEDS[k]).choice(len(pool)-1,COUNT[k],replace=False)
        q = np.sort(pool[pos])
        result[k] = np.column_stack((q,episodes[q],steps[q]))
        check(not seen.intersection(episodes[q]),"Overlapping groups")
        seen.update(episodes[q])
    return result


def release() -> dict:
    info = read(WEIGHTS/"receipt.json")
    check(info["revision"]=="62adae4b71dc474ddf8f794c476ebfe737a743ca"
          and info["repo"]=="quentinll/lewm-reacher" and
          sha(WEIGHTS/"weights.pt")=="eb70b1fd5409f8f81875d62f5ee5a20dd220a3128a477de66b5760f475f0f469"
          and sha(WEIGHTS/"config.json")==base.released.visual.CONFIG
          and all(sha(WEIGHTS/k)==v["sha256"] for k,v in info["files"].items()),"Unknown release")
    return info


def config(part: str):
    from hydra import compose,initialize_config_dir
    with initialize_config_dir(version_base=None,config_dir=str(base.REFERENCE/"config/eval")):
        cfg = compose(config_name="reacher",overrides=[f"cache_dir={base.HOME}",
            f"policy={WEIGHTS/'weights.pt'}",f"seed={SEEDS[part]}",f"eval.num_eval={COUNT[part]}"])
    cfg.world.max_episode_steps = 100
    check((cfg.eval.dataset_name,cfg.world.env_name,cfg.world.task,cfg.world.num_envs,cfg.seed,
           cfg.eval.eval_budget,cfg.eval.goal_offset_steps,cfg.plan_config.horizon,
           cfg.plan_config.receding_horizon,cfg.plan_config.action_block,cfg.solver.batch_size,
           cfg.solver.n_steps,cfg.solver.num_samples,cfg.solver.topk,cfg.solver.var_scale,cfg.solver.seed)
          == ("dmc/reacher_random","swm/ReacherDMControl-v0","qpos_match",COUNT[part],SEEDS[part],
              50,25,5,5,5,1,30,300,30,1.,SEEDS[part]),"Unmatched configuration")
    return cfg


def inputs(args) -> tuple:
    from omegaconf import OmegaConf
    from sklearn.preprocessing import StandardScaler
    gpu = base.released.visual.setup()
    egl = native.backend.nvidia_card()
    upstream,cfg = base.source(),config(args.part)
    dataset = upstream.get_dataset(cfg,"reacher")
    database = read(base.HOME/"meta/verified-reacher.json")
    check(database["output"]["datasets/reacher.h5"]==
          "85a7dddfa1801302abcb175a80a23bb69c78291dd977ce40d69aedcb9123da06","Different archive receipt")
    with h5py.File(DATA,"r",swmr=True) as f:
        ep,step,action = [dataset.get_col_data(k) for k in ("ep_idx","step_idx","action")]
        lengths,offset = f["ep_len"][:], f["ep_offset"][:]
        check(len(lengths)==10000 and (lengths==201).all() and "seed" not in f
              and np.array_equal(np.arange(len(ep)),offset[ep]+step)
              and np.array_equal(action,f["action"][:],equal_nan=True),"Different author dataset")
    groups = partition(ep,step,lengths)
    scale = StandardScaler().fit(action[~np.isnan(action).any(axis=1)])
    files = (Path(__file__),Path(base.__file__),Path(native.__file__),Path(coast.__file__),
             Path(coast.model.__file__),ROOT/"mqr/jepa/coast.py",ROOT/"mqr/jepa/temporal_trust.py",
             ROOT/"mqr/jepa/orthogonal_innovation.py",ROOT/"analysis/mqr_jepa_lewm_reacher.py",
             ROOT/"analysis/mqr_jepa_lewm_reacher_protocol.md",ROOT/"analysis/mqr_jepa_coast_observer.py",
             ROOT/"analysis/mqr_jepa_coast_impulse.py",ROOT/"analysis/mqr_jepa_lewm_pusht.py",
             ROOT/"analysis/mqr_jepa_marker_response.py",ROOT/"test_mqr_jepa_lewm_reacher.py",
             base.REFERENCE/"eval.py",base.REFERENCE/"config/eval/reacher.yaml",
             base.REFERENCE/"config/eval/solver/cem.yaml")
    modules = ["stable_worldmodel."+k for k in ("world.world","policy","envs.dmcontrol.reacher",
               "envs.dmcontrol.dmcontrol","envs.dmcontrol.custom_tasks.reacher")]
    common = dict(gpu=gpu,egl=egl,archive=database,release=release(),size=DATA.stat().st_size,
                  action=digest(action),scale=np.array([scale.mean_,scale.scale_]).tolist(),
                  groups={k:digest(v) for k,v in groups.items()},arms=list(NAMES),
                  libs={**base.released.libs(),**{k:sha(Path(import_module(k).__file__)) for k in modules}},
                  code={str(p.relative_to(ROOT)):sha(p) for p in files})
    details = dict(part=args.part,pilot=args.pilot,common=common,selection=groups[args.part].tolist(),
                   config=OmegaConf.to_container(cfg,resolve=True))
    if args.part=="public":
        root = OUT/"dev"
        check(signed(root/"audit.json")["submitted"]==sha(root/"submitted.json") and
              read(root/"design.json")["common"]==common,"Development and public settings differ")
    return upstream,cfg,dataset,scale,details


def accessible(raw: dict, scale) -> tuple:
    """Discard full goals, diagnostics, unused actions and the demonstration history."""
    live = np.flatnonzero(raw["alive"][25]) if len(raw["alive"])>25 else np.empty(0,int)
    if not len(live):
        return live, {}
    queue = scale.inverse_transform(raw["1_command"].copy().reshape(-1,2)).reshape(len(live),25,2)
    x = dict(before=raw["pixels"][live].copy(),after=raw["cameras"][4,live].copy(),
             start=raw["0_path"][live,1].copy(),measured=raw["1_path"][:,1].copy(),
             pred=raw["0_path"][live,2:6].copy(),normalized=raw["0_command"][live].copy(),
             previous=np.zeros((len(live),5,2),np.float32),
             first=raw["sent"][:25,live].transpose(1,0,2).copy(),queue=queue)
    check(all(len(q)==len(live) and np.isfinite(q).all() for q in x.values()),"Bad controller input")
    return live,x


def correction(x: dict, device: str) -> dict:
    """Use the full nominal impulse since LeWM resets its observer at replanning."""
    if not x:
        return dict(queues=np.empty((len(NAMES),0,25,2),np.float32))
    a = coast.estimate(x,("full","residual"),device)
    full = a["plans"][:,0].swapaxes(0,1)
    ring = coast.model.METHODS.index("ring")
    residual = a["plans"][:,1,ring]
    masked = np.where(a["valid"][:,None],a["full"][:,ring],0.)
    zero = cancel_impulse(x["queue"],np.zeros_like(masked))
    opposite = cancel_impulse(x["queue"],masked,gain=-1.)
    queues = np.stack([x["queue"],*full,residual,zero,opposite])
    return dict(queues=queues,**{k:v for k,v in a.items() if k!="plans"})


def execute(raw: dict, slots: np.ndarray, plans: np.ndarray, spec: dict) -> dict:
    """Use the public per-step wrapper. The evaluator sees private targets after commitment."""
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    env = ReacherDMControlWrapper(task="qpos_match",seed=0)
    n = len(spec["selection"])
    hit = np.zeros((len(NAMES),n),np.int64)
    poses = np.zeros((len(NAMES),n,50,2))
    try:
        with h5py.File(DATA,"r",swmr=True) as f:
            for i,(idx,_,_) in enumerate(spec["selection"]):
                state,velocity,goal = f["qpos"][idx],f["qvel"][idx],f["qpos"][idx+25]
                pos = np.flatnonzero(slots==i)
                seen = {}
                for k in range(len(NAMES)):
                    first = raw["sent"][:25,i]
                    u = np.vstack((first,plans[k,pos[0]])) if len(pos) else first
                    key = u.tobytes()
                    if key in seen:
                        j = seen[key]
                        hit[k,i],poses[k,i] = hit[j,i],poses[j,i]
                        continue
                    seen[key] = k
                    env.reset(seed=spec["config"]["seed"]+i)
                    env.set_state(state,velocity)
                    env.set_target_qpos(goal)
                    for t,request in enumerate(u):
                        _,_,done,truncated,info = env.step(request.copy())
                        check(not truncated,"Early timeout")
                        poses[k,i,t] = info["qpos"]
                        if done:
                            hit[k,i] = t+1
                            break
    finally:
        env.close()
    check(np.array_equal(hit[0],np.where(raw["success"],raw["hit"].argmax(0)+1,0)),
          "Wrapper and public scores disagree")
    return dict(hit=hit,poses=poses)


@torch.inference_mode()
def main() -> None:
    args = base.options()
    folder, cache = paths(args)
    upstream,cfg,dataset,scale,spec = inputs(args)
    seal(folder/"design.json",spec,False)
    net = upstream.swm.wm.utils.load_pretrained(cfg.policy).eval().requires_grad_(False).cuda()
    net.interpolate_pos_encoding = True
    model = base.Recorder(net,"original",torch.ones(25,dtype=torch.float64,device="cuda:0"))
    with native.renderer() as gl:
        raw = base.collect(upstream,cfg,dataset,scale,spec,model)
    raw_sig = archive.retain(cache/"world.npz",raw,args.verify)
    live,x = accessible(raw,scale)
    estimates = correction(x,"cuda:0")
    control = archive.retain(cache/"estimates.npz",dict(slots=live,**estimates),args.verify)
    seal(folder/"plans.json",dict(design=sha(folder/"design.json"),world=raw_sig,gl=gl,
         inputs={k:digest(v) for k,v in x.items()},control=control),args.verify)
    traces = execute(raw,live,estimates["queues"],spec)
    sig = archive.retain(cache/"execution.npz",traces,args.verify)
    seal(folder/"submitted.json",dict(design=sha(folder/"design.json"),plans=sha(folder/"plans.json"),
         traces=sig),args.verify)
    print("Submitted native Reacher",len(NAMES),len(spec["selection"]))


if __name__=="__main__":
    main()
