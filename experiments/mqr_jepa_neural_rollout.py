"""Physical P0 neural option rollouts. No geometric action generator.

The private simulation data are kept outside the neural actor. A deterministic
fixed batch avoids arithmetic differences between stopping times and permits
paired hidden-goal flip checks on every shared active step.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import mqr_jepa_neural_starts as starts
from analysis.mqr_jepa_intact_audit import check
from mqr.jepa import neural_push as policy

CACHE = starts.CACHE.parent/"neural_actions"
OUT = starts.tape.BASE.parent/"neural_push"
PROBE = "source_1write_latch"
BATCH = 64
STEPS = 75


def sources() -> dict:
    paths = [Path(__file__),Path(starts.__file__),Path(policy.__file__),
             ROOT/"analysis/mqr_jepa_neural_push_protocol.md"]
    return {str(f.relative_to(ROOT)):sha256(f.read_bytes()).hexdigest() for f in paths}


def write(path: Path, result: dict, verify: bool) -> None:
    text = json.dumps(result,allow_nan=False,sort_keys=True,indent=2)+"\n"
    if verify or path.exists():
        check(path.read_text()==text,"Changed result "+path.name)
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x") as stream:
            stream.write(text)


def source_data(arrays: dict) -> dict:
    return policy.demonstrations(arrays["source.obs"][:,:23],arrays["source.next"][:,:23],
                                 arrays["source.actions"],arrays["source.offsets"])


def seed_policy(arrays: dict, seed: int, typ: str, verify: bool, *, label: str = "source") -> tuple:
    check(typ in ("bc","jepa") and label in ("probe","source"), "Unregistered controller")
    model,info = policy.train(source_data(arrays),seed+3185,typ,device="cuda:0")
    path = CACHE/f"{label}-{seed}-{typ}.npz"
    if verify or path.exists():
        with np.load(path,allow_pickle=False) as fp:
            actual = {k:torch.as_tensor(fp[k]) for k in fp}
        check(actual.keys()==model.state_dict().keys() and
              all(torch.equal(v,actual[k]) for k,v in model.state_dict().items()),"Controller weights changed")
    else:
        CACHE.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            np.savez(f,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    return model,info


def restore(seed: int, typ: str, info: dict) -> policy.NeuralPush:
    check(seed in starts.p0.DEV_SEEDS and typ in ("jepa","bc"), "Unexpected controller")
    with np.load(CACHE/f"source-{seed}-{typ}.npz",allow_pickle=False) as fp:
        actual = {k:torch.as_tensor(fp[k]) for k in fp}
    model = policy.NeuralPush(actual["mean"],actual["scale"])
    model.load_state_dict(actual)
    model.requires_grad_(False).eval()
    check(model.fingerprint()==info["trained"], "Stale neural executor")
    return model


def init(env, block: dict, index: int, fields: list[str]) -> np.ndarray:
    neutral = block["obs_goal_xy"][index]
    truth = block["true_goal_xy"][index]
    check(neutral[0]==truth[0] and neutral[1]==0 and .24999<=abs(truth[1])<=.31001,
          "Unexpected hidden or visible target")
    body = env.reset(goal_xy=truth, obs_goal_xy=neutral, regime=0, query_target=0,
                     qpos=block["init_qpos"][index], qvel=block["init_qvel"][index],
                     env_params=dict(zip(fields,block["params"][index],strict=True)))
    check(np.array_equal(env.data.qpos,block["init_qpos"][index]) and
          np.array_equal(env.data.qvel,block["init_qvel"][index]),"Failed physics restoration")
    return body[:23]


def subset(arrays: dict, name: str) -> dict:
    return {k.split(".",1)[1]:v for k,v in arrays.items() if k.startswith(name+".")}


def paired_physics(b: dict) -> None:
    """Require identical start physics and public observations across an opposite pair."""
    for k,v in b.items():
        if k=="true_goal_xy":
            check(np.array_equal(v[::2]*np.array([1.,-1.]),v[1::2]),"Not opposite paired goals")
        else:
            check(np.array_equal(v[::2],v[1::2]),"Different paired "+k)


def check_common(trace: np.ndarray, duration: np.ndarray) -> int:
    check(trace.ndim==4 and trace.shape[1:3]==(2,STEPS) and duration.shape==trace.shape[:2],
          "Two signed options per trial required")
    common = np.minimum(duration[::2],duration[1::2])
    used = np.arange(STEPS)<common[...,None]
    check(trace[::2][used].tobytes()==trace[1::2][used].tobytes(),
          "Hidden direction affected common physical history")
    return int(common.sum())


@torch.inference_mode()
def rollout(envs: list, model: policy.NeuralPush, mode: str, block: dict,
            fields: list[str], *, paired: bool, oracle: bool = False, record: bool = False) -> dict:
    """Execute one option or both, retaining first-hit and censoring diagnostics."""
    n = len(block["pulse"])
    check(len(envs)==BATCH and not (paired and oracle), "Unexpected simulator grouping")
    if paired:
        paired_physics(block)
    # Correct-side execution is allowed for source-only reachability probes.
    rows = np.arange(n) if oracle else np.repeat(np.arange(n),2)
    signs = np.sign(block["true_goal_xy"][:,1]) if oracle else np.tile([-1.,1.],n)
    m = len(rows)
    actions = np.zeros((m,STEPS,2),dtype=np.float32)
    inputs = np.zeros((m,STEPS,23),dtype=np.float32) if (paired or record) else None
    completed = np.zeros(m,dtype=bool)
    collision = np.zeros(m,dtype=bool)
    delivered = np.zeros(m,dtype=bool)
    hit = np.zeros(m,dtype=bool)
    duration = np.zeros(m,dtype=np.int16)
    for base in range(0,m,BATCH):
        ix = rows[base:base+BATCH]
        length = len(ix)
        side = torch.ones(BATCH)
        side[:length] = torch.as_tensor(signs[base:base+length],dtype=torch.float32)
        body = np.zeros((BATCH,23),dtype=np.float32)
        for j,i in enumerate(ix):
            body[j] = init(envs[j],block,i,fields)
        alive = list(range(length))
        previous = None
        for t in range(STEPS):
            policy.assert_neutral(body[:length],block["obs_goal_xy"][ix])
            sent, previous = model.step(torch.from_numpy(body),side,previous,mode)
            cmd = sent.numpy()
            check(np.isfinite(cmd).all() and np.square(cmd).sum(1).max()<1.00001,"Unbounded neural command")
            next_alive = []
            for j in alive:
                k = base+j
                actions[k,t] = cmd[j]
                if inputs is not None:
                    inputs[k,t] = body[j]
                nxt, info = envs[j].step_physics(cmd[j])
                body[j] = nxt[:23]
                hit[k] |= info["pusher_cube_contact"]
                duration[k] = t+1
                collision[k] |= info["contact_violation"]
                if collision[k]:
                    continue
                visible_x = block["obs_goal_xy"][ix[j],0]
                # Feedback alone uses the task's known range. No coordinates go to the actor.
                delivered[k] |= (hit[k] and (nxt[4]-visible_x)**2+(nxt[5]-.28*signs[k])**2<=.089**2)
                if info["reached"]:
                    completed[k] = True
                else:
                    next_alive.append(j)
            alive = next_alive
            if not alive:
                break
        policy.assert_neutral(body[:length],block["obs_goal_xy"][ix])
    delivered &= ~collision
    correct = np.sign(block["true_goal_xy"][rows,1])==signs
    check(not np.any(delivered & correct & ~completed),"Wrong negative from delivery")
    shape = (n,1 if oracle else 2)
    result = {k:v.reshape(shape) for k,v in (("success",completed),("duration",duration),
            ("delivered",delivered),("wall",collision),("contact",hit))}
    result["actions"] = actions.reshape(*shape,STEPS,2)
    if inputs is not None:
        result["body"] = inputs.reshape(*shape,STEPS,23)
    if paired:
        check_common(result["actions"],result["duration"])
        check_common(result["body"],result["duration"])
    return result


def probe(seed: int, verify: bool) -> None:
    arrays,meta = starts.load(seed)
    before = sources()
    block = subset(arrays,PROBE)
    envs = [starts.environment() for _ in range(BATCH)]
    models,info = {},{}
    for typ in ("bc","jepa"):
        models[typ],info[typ] = seed_policy(arrays,seed,typ,verify,label="probe")
    check(info["bc"]["initial"]==info["jepa"]["initial"], "Different initial parameters")
    check(np.bincount((np.sign(arrays["source.next"][arrays["source.offsets"][1:]-1,5])>0).astype(int)).tolist()
          ==[16,16], "Source directions inconsistent")
    results = {}
    for mode in policy.MODES:
        typ = "bc" if mode=="bc" else "jepa"
        data = rollout(envs,models[typ],mode,block,meta["fields"],paired=False,oracle=True,record=True)
        check(models[typ].fingerprint()==info[typ]["trained"],"Changed controller")
        results[mode] = {"n":len(data["success"]), "successes":int(data["success"].sum()),
                         "contacts":int(data["contact"].sum()),"walls":int(data["wall"].sum()),
                         "steps":int(data["duration"].sum()),
                         "digests":{k:starts.tape.array_digest(v) for k,v in data.items()}}
        print(seed,mode,results[mode]["successes"],"of",results[mode]["n"],"walls",results[mode]["walls"],flush=True)
    check(before==sources(),"Code changed")
    write(OUT/f"probe-{seed}.json",{"scope":"source_oracle_option_only","gpu":os.environ["CUDA_VISIBLE_DEVICES"],
             "seed":seed,"model":info,"sources":before,"starts":meta["sha256"],"arms":results},verify)


def bind() -> None:
    torch.set_num_threads(1)
    check(os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-") and torch.cuda.device_count()==1,
          "Explicit physical training GPU required")
    import subprocess
    uuid = subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    check(uuid==os.environ["CUDA_VISIBLE_DEVICES"],"Only physical GPU 0 for training")
    torch.use_deterministic_algorithms(True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",required=True,choices=starts.p0.DEV_SEEDS)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    bind()
    for s in args.seeds:
        probe(s,args.verify)
