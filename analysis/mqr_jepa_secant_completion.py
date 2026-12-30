"""Verify actual live histories and all five release predictions for each continuation."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_secant_inputs as verify
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_secant_completion as run

sha, sim = run.sha, run.sim


def background(old: np.ndarray, now: np.ndarray) -> np.ndarray:
    frames = []
    for a,b in zip(old,now,strict=True):
        changes = np.max(np.abs(a.astype(float)-b),axis=2)
        low, high = np.percentile(changes,[25,75])
        result = a.copy()
        mask = changes>4*high-3*low
        result[mask] = b[mask]
        frames.append(result)
    return np.stack(frames)


def proposals(u: np.ndarray) -> np.ndarray:
    """Independent direct construction of the two physical-time components."""
    block = u.reshape(len(u),25,-1).astype(float)
    stationary = block.sum(1,keepdims=True)/25.
    candidates = [u]
    for direction in (np.repeat(stationary,25,1),block-stationary):
        delta = direction.copy()
        for row in delta:
            p = np.sqrt(np.square(row).sum(1)).max()
            row *= .12/p if p>.6 else .2
        candidates.extend([(block+delta).reshape(u.shape).astype("f"),(block-delta).reshape(u.shape).astype("f")])
    return np.stack(candidates,1)


def history_tail(previous: torch.Tensor, issued: list[torch.Tensor]) -> torch.Tensor:
    """The upstream actor reads the trailing copy at offset j*D, even for a single survivor."""
    if not issued:
        return previous
    return torch.stack([*issued, issued[-1]], dim=1)[:, -1:]


@torch.inference_mode()
def actor(net, info: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild five steps from the CLS tokens and explicitly aligned three-block contexts."""
    def cls(key):
        states = net.encoder(info[key][:,0], interpolate_pos_encoding=True)
        return net.projector(states.last_hidden_state[:,0])
    start, goal = cls("pixels"), cls("goal")
    states, commands = [start], []
    check(net.predictor.pos_embedding.size(1)==3 and info["action"].shape[1]==1,
          "Unexpected Direct history")
    for remaining in range(5,0,-1):
        past = net.action_encoder(history_tail(info["action"],commands))[:,0]
        z = states[-1]
        u = net.intent_actor.action_mean(z, net.goal_intent(z,goal,remaining), past)
        commands.append(u)
        encoded = net.action_encoder(torch.stack(commands[-3:],dim=1))
        states.append(net.predict(torch.stack(states[-3:],dim=1),encoded)[:,-1])
    return (torch.stack([start,goal,*states[1:]],1).numpy(), torch.stack(commands,1).numpy())


def verify_model(net, pre, start: np.ndarray, goal: np.ndarray, first: dict, scale: np.ndarray,
                 result: dict, logs: list) -> None:
    eligible = ~first["success"][:,[0,1,2,3,4,0,0,0,0,0]]
    check(np.array_equal(result["active"],eligible) and len(logs)==6 and
          all(not result[k][~eligible].any() for k in ("commands","requests","paths")) and
          all(not result[k][~eligible[:,:6]].any() for k in ("start","target")),"Ineligible solver call")
    for i,log in enumerate(logs):
        slots = np.flatnonzero(eligible[:,i])
        check(log["slots"]==slots.tolist(),"Ineligible sensor")
        if not len(slots):
            check(log==dict(slots=[]),"Unexpected call for a finished batch")
            continue
        j = 0 if i==5 else i
        actual = first["frames"][slots,j,3]
        if i==5:
            actual = background(start[slots],actual)
        past = first["sent"][slots,j,20:25]
        check(log["history"]==digest(past) and log["observed"]==digest(actual)
              and np.all(first["stop"][slots,j]==25)
              and [len(log["calls"][k]) for k in ("encoder","predictor","intent_actor","action_encoder")]
              == [2,5,5,11],"Sensor, previous actions or solver counts")
        info = verify.ref.reconstruct(pre,actual,goal[slots],past,scale,log["inputs"])
        seen, u = actor(net,info)
        check(np.array_equal(seen[:,0],result["start"][slots,i])
              and np.array_equal(seen[:,1],result["target"][slots,i])
              and np.array_equal(seen[:,2:],result["paths"][slots,i]),"Replan changed")
        candidates = proposals(u) if i==5 else u[:,None]
        for k,commands in enumerate(candidates.transpose(1,0,2,3),i):
            check(np.array_equal(verify.ref.inverse(commands,scale),result["commands"][slots,k])
                  and np.array_equal(commands,result["requests"][slots,k]),
                  "Unverified response direction or command sequence")
            # A [1,5,D] slice of a proposal tensor may be C-contiguous yet unaligned.
            # The released model copies actions into newly allocated context buffers.
            rebuilt = verify.recurrence(net,seen[:,0],commands.copy(order="C"))
            check(np.array_equal(rebuilt,result["paths"][slots,k]),"Changed conditional trajectory")


def worker(item: tuple) -> dict:
    args,_ = item
    root,cache = run.roots(args)
    book = read(root/"submitted.json")
    pre,_ = verify.ref.image.preprocess()

    def audit(key,net,processor,start,goal,first,scale):
        record = book["batches"][key]
        fields = record["arrays"]
        data = run.get(cache/(key+".npz"),fields,tuple(fields))
        verify_model(net,pre,start,goal,first,scale,data,record["logs"])
        print("Rebuilt replan",args.task,key,flush=True)
        return dict(checked=digest(data["commands"]),eligible=digest(data["active"]))

    return run.visit(item,audit)


def audit(args) -> None:
    root,_ = run.roots(args)
    cfg = run.design(args)
    book = root/"submitted.json"
    signature = sha(book)
    check(cfg==read(root/"design.json") and read(book)["design"]==sha(root/"design.json")
          and (args.pilot or read(root/"submitted.verified.json")==dict(record=signature)),
          "Unverified continuation")
    data = sim.parallel(args,worker)
    check(set(data)==set(cfg["keys"]) and cfg==run.design(args) and sha(book)==signature,
          "Different replan subjects")
    sim.write(root/"audit.json",dict(submitted=signature,batches=data),args.verify)
    print("Verified independent replans",args.task,len(data),flush=True)


if __name__=="__main__":
    audit(sim.options(__doc__))
