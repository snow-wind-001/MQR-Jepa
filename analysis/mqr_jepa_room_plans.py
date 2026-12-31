"""Rebuild every image, visual measurement, masked E1/E5 plan and native stop."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_e5_runtime as paper

if __name__ == "__main__" and any(t in ("e5","--version=e5") for t in sys.argv):
    gpu, rt = paper.device(),paper.start()

from analysis import mqr_jepa_coast_plans as reference
from analysis import mqr_jepa_secant_physics as physical
from analysis.mqr_jepa_intact_audit import check, digest
from analysis.mqr_jepa_marker_response import markers
from experiments import mqr_jepa_room_plans as run


def last_action(prior: torch.Tensor, plans: list[torch.Tensor]) -> torch.Tensor:
    """Keep the upstream trailing slot, including its storage offset for a single survivor."""
    if not plans:
        return prior
    return torch.stack([*plans, plans[-1]], dim=1)[:, -1:]


@torch.inference_mode()
def e1_actor(model, x: dict) -> tuple[np.ndarray, np.ndarray]:
    """Independently reconstruct five Direct blocks from an unrolled list of states."""
    device = next(model.parameters()).device
    history = x["action"].to(device)
    def image(key: str) -> torch.Tensor:
        encoded = model.encoder(x[key][:, 0].to(device), interpolate_pos_encoding=True)
        return model.projector(encoded.last_hidden_state[:, 0])

    states, target, plans = [image("pixels")], image("goal"), []
    window = model.predictor.pos_embedding.size(1)
    check(window == 3, "Unexpected context length")
    for k in range(5):
        intent = model.goal_intent(states[-1], target, 5-k)
        previous = model.action_encoder(last_action(history, plans))[:, -1]
        plans.append(model.intent_actor.action_mean(states[-1], intent, previous))
        code = model.action_encoder(torch.stack(plans[-window:], 1))
        states.append(model.predict(torch.stack(states[-window:], 1), code)[:, -1])
    return (torch.stack([states[0], target, *states[1:]], 1).cpu().numpy(),
            torch.stack(plans, 1).cpu().numpy())


def proposal(version, model, pre, rgb, goal, history, scale, log, seen, commands, physical) -> None:
    if version == "e5":
        return reference.proposal(version, model, pre, rgb, goal, history, scale, log, seen, commands, physical)
    n = len(rgb)
    if not n:
        check(not log and not len(seen) and not len(commands) and not len(physical), "Extra replan")
        return
    x = reference.replay.reconstruct(pre, rgb, goal, history, scale, log["inputs"])
    z, u = e1_actor(model, x)
    check(np.array_equal(z, seen) and np.array_equal(u, commands)
          and np.array_equal(reference.replay.inverse(u, scale), physical), "Different E1 plan")
    windows = (1, 2, 3, 3, 3)
    expected = dict(encoder=[[[n, 3, 224, 224]]]*2, intent_actor=[[[n, 192]]*3]*5,
                    predictor=[[[n, w, 192]]*2 for w in windows],
                    action_encoder=[[[n, t, 10]] for t in [1, *(v for w in windows for v in (1,w))]])
    check(log["calls"] == expected, "Unexpected E1 calls or support")


def visual(frames: np.ndarray, saved: np.ndarray) -> float:
    check(saved.shape==(len(frames),8), "Wrong camera measurement shape")
    if not len(saved):
        return 0.
    gap = float(abs(markers(frames)-saved).max())
    check(gap<1.e-10, "Different marker coordinates")
    return gap


def active_rows(hit: np.ndarray, stop: np.ndarray) -> np.ndarray:
    check(stop.ndim==1 and hit.shape==stop.shape and hit.dtype==bool
          and np.issubdtype(stop.dtype,np.integer) and ((1<=stop)&(stop<=50)&(hit|(stop==50))).all(),
          "Invalid native first-hit stop")
    return np.flatnonzero(stop>25)


def verify(version, model, pre, env, f, scale, origins, calls, obs, labels) -> dict:
    check(set(obs)=={"history","initial","nominal","first","slots","query","proposal","queue",
                     "start_rgb","goal_rgb","measured"} and
          set(labels)=={"positions","image","tracks","stop","hit"}, "Undeclared evidence")
    n = len(origins)
    rgb, goal = [reference.replay.images(f,origins,t) for t in (0,25)]
    history = reference.replay.history(f,origins,2)
    check(digest(history)==digest(obs["history"]) and labels["stop"].shape==(n,), "Changed earlier inputs")
    proposal(version,model,pre,rgb,goal,history,scale,calls["first"],
                       obs["initial"],obs["nominal"],obs["first"])
    slots = active_rows(labels["hit"],labels["stop"])
    check(digest(slots)==digest(obs["slots"]), "Incorrect replan mask")
    queue = np.zeros((n,50,2),np.float32)
    queue[:,:25] = obs["first"]
    queue[slots,25:] = obs["queue"]
    gap = max(visual(rgb,obs["start_rgb"]),visual(goal,obs["goal_rgb"]))
    actual = []
    for i,origin in enumerate(origins):
        target = physical.restore(env,f,run.TASK,i,origin)
        t = int(labels["stop"][i])
        for j,u in enumerate(queue[i,:t],1):
            hit, point = physical.step(env,run.TASK,target,u)
            check(np.array_equal(point["position"],labels["positions"][i,j-1])
                  and hit==(j==t and bool(labels["hit"][i])), "Position, first hit or commands changed")
            if j%5==0:
                frame = env.render()
                at = j//5-1
                check(labels["image"][i,at]==digest(frame), "Different measured image")
                gap = max(gap,visual(frame[None],labels["tracks"][i,at:at+1]))
                if j==25 and not hit:
                    actual.append(frame.copy())
        check(not labels["positions"][i,t:].any() and not labels["tracks"][i,t//5:].any()
              and (labels["image"][i,t//5:]=="").all(), "Continuation after first hit")
    frames = np.stack(actual) if actual else rgb[:0]
    check(calls["images"]==dict(first=digest(rgb),target=digest(goal),observed=digest(frames)),
          "Wrong camera inputs")
    gap = max(gap,visual(frames,obs["measured"]))
    proposal(version,model,pre,frames,goal[slots],queue[slots,20:25],
                       scale,calls["second"],obs["query"],obs["proposal"],obs["queue"])
    return dict(rows=n, starts=digest(np.array(origins)), slots=digest(slots), gap=gap,
                masks=digest(np.arange(50)<labels["stop"][:,None]))


if __name__=="__main__":
    args = run.options()
    if args.version=="e1":
        gpu,rt = run.direct.boot(args.version)
    run.execute(args,gpu,rt,verify)
