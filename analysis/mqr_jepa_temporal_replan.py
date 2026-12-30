"""Recompute the complete temporal branches using explicit actor recurrence and native steps."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_prefix as prefix
from analysis import mqr_jepa_temporal_reference as ref
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed, read
from experiments import mqr_jepa_predictor_tokens as image
from experiments import mqr_jepa_temporal_replan as run

sha, clips, kernel, ARMS = run.sha, run.clips, run.kernel, run.ARMS


def inverse(u: np.ndarray, stats: np.ndarray) -> np.ndarray:
    out = u.copy().reshape(len(u),25,stats.shape[1])
    out *= stats[1]
    out += stats[0]
    return out


def command_record(first: np.ndarray, live: list, second: np.ndarray, stops: np.ndarray,
                   stats: np.ndarray) -> np.ndarray:
    """Translate both plans separately to physical units, including float32 rounding."""
    before, after = inverse(first, stats), inverse(second, stats)
    check(stops.shape == (len(first),) and np.issubdtype(stops.dtype, np.integer)
          and np.all((stops > 0) & (stops <= 50)) and np.flatnonzero(stops>25).tolist() == live
          and len(after) == len(live), "Bad second solve")
    result = np.zeros((len(before), 50, before.shape[-1]), np.float32)
    for i,t in enumerate(stops):
        result[i,:min(t,25)] = before[i,:min(t,25)]
        if t > 25:
            result[i,25:t] = after[live.index(i), :t-25]
    return result


def history(archive, origins: list, width: int) -> np.ndarray:
    result = np.zeros((len(origins),5,width), dtype=np.float32)
    for j,(e,t) in enumerate(origins):
        if t:
            end = int(np.asarray(archive["ep_offset"][e]).item())+t
            count = min(t,5)
            result[j,-count:] = np.nan_to_num(archive["action"][end-count:end], nan=0.)
    return result


def images(archive, origins: list, offset: int) -> np.ndarray:
    index = [int(np.asarray(archive["ep_offset"][e]).item())+t+offset for e,t in origins]
    return np.asarray([archive["pixels"][i] for i in index])


def reconstruct(pre, rgb: np.ndarray, target: np.ndarray, previous: np.ndarray,
                stats: np.ndarray, saved: dict) -> dict:
    info = {}
    for k,data in (("pixels",rgb),("goal",target)):
        frames = torch.from_numpy(np.ascontiguousarray(data)).permute(0,3,1,2)
        # The evaluation policy stacks CHW tensors. A channels-last stride
        # can select a different convolution even at identical input bytes.
        info[k] = pre({"pixels":frames})["pixels"][:, None].contiguous()
    standard = previous.copy()
    standard -= stats[0]
    standard /= stats[1]
    info["action"] = torch.from_numpy(standard.reshape(len(rgb),1,-1))
    check({k:digest(v.numpy()) for k,v in info.items()} == saved, "History, input or transform drift")
    return info


@torch.inference_mode()
def actor(model, info: dict) -> tuple:
    """Recreate five intent actions directly from image CLS states and three-block windows."""
    device = next(model.parameters()).device
    prior = info["action"].to(device)
    def embed(key):
        x = info[key].to(device)[:,0]
        out = model.encoder(x, interpolate_pos_encoding=True)
        return model.projector(out.last_hidden_state[:,0])
    z, g = embed("pixels"), embed("goal")
    first = z
    predictions = []
    outputs = []
    window = model.predictor.pos_embedding.size(1)
    for j in range(5):
        last = outputs[-1][:, None] if j else prior
        action = model.intent_actor.action_mean(z, model.goal_intent(z, g, 5-j),
                                                model.action_encoder(last)[:, -1])
        outputs.append(action)
        context = torch.stack(([first]+predictions)[-window:], 1)
        code = model.action_encoder(torch.stack(outputs[-window:], 1))
        z = model.predict(context, code)[:, -1]
        predictions.append(z)
    return torch.stack([first,g,*predictions], 1).cpu().numpy(), torch.stack(outputs, 1).cpu().numpy()


def verify_input(model, processor, x: np.ndarray, goal: np.ndarray, prior: np.ndarray, stats: np.ndarray,
                 recorded: dict, seen: np.ndarray, actions: np.ndarray) -> None:
    info = reconstruct(processor, x, goal, prior, stats, recorded)
    forecast, u = actor(model, info)
    check(np.array_equal(forecast, seen) and np.array_equal(u, actions),
          "Actor or predicted latents not consistent with actual inputs")


def independent(env, task: str, archive, origin: list, slot: int, draw: int, actions: np.ndarray) -> tuple:
    e,t = origin
    i = int(np.asarray(archive["ep_offset"][e]).item())+t
    seed = (draw if task == "pusht" else 11)+slot
    if task == "cube":
        return prefix.cube_path(env, archive, i, actions, seed)
    return prefix.previous.independent_path(env, task, archive, i, actions, seed)


def physical(env, archive, base: dict, first: dict, log: dict, plans: dict, stats: np.ndarray) -> dict:
    """Verify the first arrived frame, slots, actual command history, and every complete outcome."""
    task, draw = base["task"], base["eval_seed"]
    starts = base["starts"]
    slots = log["slots"]
    before = inverse(first["actions"], stats)
    check(slots == np.where(~first["hits"])[0].tolist(), "A stopped slot reached replanning")
    images25 = []
    tolerance = 1.e-8 if task == "cube" else 0.
    gap = 0.
    for i in slots:
        success, path = independent(env, task, archive, starts[i], i, draw, before[i])
        check(not success and len(path)==25, "Wrong boundary")
        diff = np.abs(path-first["positions"][i])
        check(diff.max() <= tolerance, "Path changed before replanning")
        gap = max(gap, float(diff.max()))
        images25.append(env.render().copy())
    if slots:
        live = plans["live"]
        check(np.array_equal(images25, live["rgb"])
              and np.array_equal(images(archive, [starts[i] for i in slots], 25), live["target"])
              and np.array_equal(before[slots, 20:25], live["history"]), "Wrong goal, t25 RGB or prior")
    else:
        check(not plans["live"] and not log["calls"] and not log["inputs"], "Unrequested solve")
    for name,row in plans.items():
        if name == "live":
            continue
        command = command_record(first["actions"], slots, row["actions"], row["stops"], stats)
        check(command.shape == row["sent"].shape and digest(command) == digest(row["sent"])
              and row["hits"].dtype == np.bool_ and row["hits"].shape == (len(command),),
              "Unissued command in record")
        if slots:
            check(np.array_equal(row["sent"][slots, 20:25], plans["live"]["history"]), "Wrong history")
        for i,t in enumerate(row["stops"]):
            n = min(25,t)
            check(n == first["stops"][i] and (t==50 or row["hits"][i])
                  and (t>25 or (first["hits"][i] and row["hits"][i])), "Mismatched stopping")
            ok, x = independent(env, task, archive, starts[i], i, draw, command[i,:t])
            check(len(x)==t and ok==row["hits"][i], "Incorrect native success")
            measured = np.pad(x, ((0,50-t),(0,0)), mode="edge")
            diff = np.abs(measured-row["positions"][i])
            check(diff.max() <= tolerance and np.abs(x[:n]-first["positions"][i,:n]).max() <= tolerance,
                  "Wrong physical state")
            gap = max(gap, float(diff.max()))
    return dict(max_position_error=gap, live=len(slots))


def trajectory(seen: np.ndarray, nominal: np.ndarray) -> tuple:
    return seen[:,[0,2,3,4,5,6]], nominal


def coefficients(old: tuple, current: tuple, goal: np.ndarray, slots: list, first: str,
                 feedback: str, received: dict) -> np.ndarray:
    beta, ratio, correction = ref.readout(old, current, slots, goal, first, feedback)
    if first in ("full", "lag"):
        other = "full" if first == "lag" else "lag"
        equivalent = ref.readout(old, current, slots, goal, other, feedback)
        check(np.allclose(equivalent[0], beta, rtol=0., atol=1.e-13), "Mismatched lag permutation")
    check(np.allclose(beta, received["beta"], atol=1.e-11, rtol=0.)
          and np.allclose(ratio, received["factor"], atol=1.e-10, rtol=0.)
          and np.all(np.abs(beta) <= .5+1.e-12), "Wrong online readout")
    return correction


def common(x: dict, y: dict, task: str) -> dict:
    """Count only common live commands, with the known TwoRoom input clamp separated."""
    stop = np.minimum(x["stops"], y["stops"])
    a, b = x["sent"].astype(float), y["sent"].astype(float)
    check(a.shape == b.shape and a.shape[:2] == (len(stop), 50)
          and np.all((1 <= stop)&(stop <= 50)), "Unpaired command records")
    diff = np.linalg.norm(a-b, axis=2)
    if task == "tworoom":
        executed_diff = np.linalg.norm(np.clip(a,-1.,1.)-np.clip(b,-1.,1.), axis=2)
    else:
        executed_diff = diff.copy()
    for f in (diff,executed_diff):
        f[np.arange(50)[None] >= stop[:, None]] = 0.
    peak = executed_diff.max(1)
    first = np.where(peak > 0, np.argmax(executed_diff>0., axis=1)+1, 0)
    net = x["hits"].astype(int)-y["hits"].astype(int)
    check(np.all((peak>0) | ((net==0) & (x["stops"]==y["stops"]))), "Change without physical command")
    return dict(net=int(net.sum()), rescued=int((net>0).sum()), lost=int((net<0).sum()),
                issued=int((diff.max(1)>0).sum()), post_clamp=int((peak>0).sum()),
                above=int((peak>1.e-4).sum()), first=first.tolist(), peak=peak.tolist())


def summarize(task: str, rows: dict, arms: dict = ARMS) -> dict:
    check(set(rows) == set(arms), "Missing temporal intervention")
    report = {}
    for label,item in rows.items():
        own = common(item, rows["direct"], task)
        relative = common(rows[run.PRIMARY], item, task)
        if arms[label].first == arms[run.PRIMARY].first:
            check(all(i==0 or i>=26 for i in relative["first"]), "Early feedback")
        report[label] = dict(count=int(item["hits"].sum()), stops=item["stops"].tolist(),
                             hits=item["hits"].tolist(), delivered=digest(item["sent"]),
                             vs_direct=own, ring_minus=relative)
    return report

def check_repeat(task: str, archive, model, env, pre, base: dict, stats: np.ndarray, old: tuple,
                 first: str, initial: dict, log: dict, plans: dict, arms: dict = ARMS) -> dict:
    slots, data = log["slots"], plans["live"]
    expected = {name for name,v in arms.items() if v.first==first}
    check(expected and set(plans) == {"live", *expected}, "Incomplete second-solve interventions")
    report = physical(env, archive, base, initial, log, plans, stats)
    if not slots:
        return report
    seen, u = data["seen"], data["nominal"]
    verify_input(model, pre, data["rgb"], data["target"], data["history"], stats, log["inputs"], seen, u)
    calls = log["calls"]
    check([len(calls[k]) for k in ("encoder","predictor","intent_actor","action_encoder")] == [2,5,5,11]
          and [x[0][1] for x in calls["predictor"]] == [1,2,3,3,3]
          and all(x[0][0]==len(slots) for keys in calls.values() for x in keys), "Wrong branch cost")
    current, goal = trajectory(seen, u), seen[:,1]
    report["derivatives"] = {}
    for arm in sorted(expected):
        mode = arms[arm]
        result = plans[arm]
        if mode.second == "direct":
            check(np.array_equal(u, result["actions"]), "Direct suffix changed")
            continue
        delta = coefficients(old, current, goal, slots, first, mode.feedback, result)
        independent_vjp = ref.vjp(model, *current, goal, delta, "cuda")
        summary = ref.verify_step(result, *current, mode.second, independent_vjp)
        summary.update(beta=result["beta"].tolist(), ratio=result["factor"].tolist())
        report["derivatives"][arm] = summary
    return report


def read_case(cache: Path, stage: dict) -> dict:
    return {k:{a:clips.load(cache/k/(a+".npy"), sign) for a,sign in data.items()}
            for k,data in stage["arrays"].items()}


def verify_archive(pre, base: dict, archive, stats: np.ndarray, seen: np.ndarray, u: np.ndarray,
                   model) -> None:
    starts = base["starts"]
    x, goal = (images(archive,starts,j) for j in (0,25))
    previous = history(archive, starts, stats.shape[1])
    check(digest(previous)==base["trace"]["initial_history_sha256"], "Mismatched initial history")
    verify_input(model, pre, x, goal, previous, stats, base["trace"]["solver_calls"][0]["inputs"], seen, u)


def audit(args) -> None:
    gpu = run.e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    scope, pilot = args.scope, args.pilot
    folder, cache = run.root(scope, pilot)
    first_cache, ledger, _ = run.parent(scope, pilot)
    design = run.design(gpu, scope, pilot)
    source = folder/"submitted.json"
    book = read(source)
    check(read(folder/"design.json")==design and book["design"]==sha(folder/"design.json")
          and (pilot or read(folder/"submitted.verified.json")==dict(record=sha(source))),
          "Not a verified replan panel")
    report = dict(source=sha(source), batches={})
    if scope=="cube" and not pilot:
        repeated = read(folder/"cube_positions.json")
        report["cube_positions"] = sha(folder/"cube_positions.json")
    pre, _ = image.preprocess()
    with sdpa_kernel_context("math"):
        for task,w in run.grid(scope,pilot):
            key = kernel.name(task,w,run.prior.DATA[task][1])
            base, stats, seen, u = run.prior.starts(task, w, scope=="nvidia")
            old = trajectory(seen,u)
            checks, rows = {}, {}
            with kernel.load_model(evaluator, task, w) as model, run.prior.simulator(task) as env, \
                    h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as source_h5:
                archive = run.view(task,source_h5,base["starts"])
                verify_archive(pre,base,archive,stats,seen,u,model)
                check(set(book["batches"][key]) == set(run.prior.ARMS), "Unscheduled first metrics")
                for first, stage in book["batches"][key].items():
                    prior = run.parent_rows(first_cache,ledger,key,first)
                    dest = cache/key/first
                    data = read_case(dest,stage)
                    if task=="cube" and not pilot:
                        prefix.audit_cube(dest, {k:x for k,x in data.items() if k!="live"}, repeated[key][first])
                    checks[first] = check_repeat(task, archive, model, env, pre, base, stats, old, first,
                                                 prior, stage["log"], data)
                    if first == "direct":
                        original = executed(base)
                        direct = data["direct"]
                        check(direct["hits"].tolist()==base["episode_successes"] and
                              direct["stops"].tolist()==base["trace"]["live_steps"]
                              and all(np.array_equal(direct["sent"][i,:t],original[:t,i])
                                      for i,t in enumerate(direct["stops"])), "Not Direct")
                    rows.update({k:x for k,x in data.items() if k!="live"})
                    print("Rebuilt temporal replan", key, first, flush=True)
            report["batches"][key] = dict(checks=checks, summary=summarize(task,rows), starts=base["starts"])
            del model, rows, data
            torch.cuda.empty_cache()
    check(sha(source)==report["source"] and report["batches"].keys()==book["batches"].keys()
          and design==run.design(gpu,scope,pilot), "Incomplete temporal replay or changed code")
    if not pilot:
        path = folder/"outcomes.json"
        clips.save(path,report,args.verify)
        if args.verify:
            clips.save(folder/"outcomes.verified.json", dict(record=sha(path)), False)
    print("Verified independent temporal replan", scope, len(report["batches"]), len(ARMS), flush=True)


if __name__ == "__main__":
    audit(run.options(__doc__))
