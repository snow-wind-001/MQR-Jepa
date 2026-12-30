"""Independently audit first-plan temporal controls against the same native stopping rules."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_kernel_adjoint as previous
from analysis import mqr_jepa_temporal_reference as ref
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_temporal_prefix as run

sha, clips = run.sha, run.clips


def cube_path(env, archive, i: int, commands: np.ndarray, seed: int) -> tuple:
    env.reset(seed=seed)
    env.set_state(archive["qpos"][i], archive["qvel"][i])
    goal = archive["privileged_block_0_pos"][i+25]
    env.set_target_pos(0, goal, archive["privileged_block_0_quat"][i+25])
    points = []
    for u in commands:
        _, _, hit, truncated, _ = env.step(u.copy())
        point = env._data.joint("object_joint_0").qpos.copy()
        check(not truncated and bool(np.linalg.norm(point[:3]-goal) <= .04) == bool(hit),
              "Wrong Cube first hit")
        points.append(point)
        if hit:
            break
    return int(hit), np.asarray(points)


def change(current: dict, other: dict, clamp: bool) -> dict:
    """Compare only their common live prefix, reporting post-clamp action changes separately."""
    steps = current["stops"]
    t = np.minimum(steps, other["stops"])
    a, b = current["issued"], other["issued"]
    check(a.shape == b.shape and a.shape[:2] == (len(t), 25) and np.all((1 <= t) & (t <= 25)),
          "Misaligned comparison")
    raw = np.linalg.norm(a.astype(float)-b, axis=2)
    if clamp:
        delta = np.linalg.norm(np.clip(a.astype(float), -1., 1.)-np.clip(b, -1., 1.), axis=2)
    else:
        delta = raw.copy()
    for mask in (raw, delta):
        mask[np.arange(25)[None] >= t[:, None]] = 0.
    peak = np.max(delta, axis=1)
    first = np.where(peak > 0., np.argmax(delta > 0., axis=1)+1, 0)
    equal = (steps == other["stops"]) & (current["hits"] == other["hits"])
    check(np.all(equal | (peak > 0.)), "First hit changed without execution")
    score = current["hits"].astype(int)-other["hits"].astype(int)
    return dict(net=int(score.sum()), rescued=int((score>0).sum()), lost=int((score<0).sum()),
                issued=int((np.max(raw, axis=1)>0.).sum()), applied=int((peak>0.).sum()),
                above=int((peak>1.e-4).sum()), first=first.tolist(), peak=peak.tolist())


def geometry(z: np.ndarray, u: np.ndarray, batch: dict) -> dict:
    """Check which information reaches the metric, before and after the step bound."""
    features = {k:ref.prefix_features(z, u, k) for k in run.method.MODES}
    gram = {k:v@v.transpose(0, 2, 1) for k,v in features.items()}
    q = np.sum(np.square(np.diff(z.astype(float), axis=1)), axis=2)/(2*z.shape[-1])
    mean = u.astype(float).reshape(len(u), 5, 5, -1).mean(2)
    q += np.square(mean).mean(-1)/2.
    count = 1.+q.cumsum(1)
    r = count[:, :, None]/count[:, None, :]
    check(np.allclose(gram["full"], np.sqrt(np.minimum(r, 1./r)), rtol=1.e-12, atol=2.e-14),
          "The concatenated-prefix metric must depend only on the energy schedule")
    check(np.allclose(gram["lag"][:, -1, -1], 1., rtol=0., atol=2.e-14),
          "Non-unit lag history")
    result = {}
    for k,v in features.items():
        x,y = [batch[m]["step"].astype(float).reshape(len(u), -1) for m in ("ring", k)]
        denom = np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1)
        valid = denom > 0.
        cosine = np.sum(x*y, axis=1)[valid]/denom[valid]
        result[k] = dict(gram_difference=np.linalg.norm(gram["ring"]-gram[k], axis=(1, 2)).tolist(),
                         step_difference=np.linalg.norm(x-y, axis=1).tolist(),
                         length=np.linalg.norm(y, axis=1).tolist(), cosine=cosine.tolist())
    return result


def audit_cube(cache: Path, rows: dict, replay: dict) -> None:
    """Recompute the difference from the two signed arrays without updating either."""
    check(rows.keys() == replay.keys(), "Missing Cube repeat")
    for label, tensors in rows.items():
        rec = replay[label]
        before = tensors["positions"]
        after = clips.load(cache/label/"positions_repeat.npy", rec["second"])
        check(before.dtype == after.dtype and before.shape == after.shape
              and digest(before) == rec["first"]
              and float(np.max(np.abs(before-after))) == rec["maximum"] <= 1.e-8,
              "Cube repeat is inconsistent")


def verify(model, env, archive, task: str, w: int, data: dict) -> dict:
    base, stats, seen, command = run.starts(task, w)
    z, target = seen[:, [0, 2, 3, 4, 5, 6]], seen[:, 1]
    slope = ref.vjp(model, z, command, target, np.zeros_like(target), "cuda")
    check(set(data) == set(run.ARMS), "Missing temporal control")
    log = {}
    for label, item in data.items():
        if label == "direct":
            check(np.array_equal(item["actions"], command), "Wrong Direct")
        else:
            check(not item["beta"].any() and (item["factor"] == 1.).all(), "Early online update")
            log[label] = ref.verify_step(item, z, command, label, slope)
        sent = item["actions"].reshape(len(command),25,-1).copy()
        sent *= stats[1]
        sent += stats[0]
        item["issued"] = sent
        maximum = 0.
        for j, origin in enumerate(base["starts"]):
            e, t = origin
            index = int(np.asarray(archive["ep_offset"][e]).item())+t
            if task == "cube":
                hit, path = cube_path(env, archive, index, sent[j], 11+j)
            else:
                seed = base["eval_seed"]+j if task == "pusht" else 11+j
                hit, path = previous.independent_path(env, task, archive, index, sent[j], seed)
            diff = abs(item["positions"][j]-np.pad(path, ((0,25-len(path)),(0,0)), mode="edge"))
            maximum = max(maximum, float(diff.max()))
            check(hit == item["hits"][j] and len(path) == item["stops"][j]
                  and np.isfinite(diff).all() and diff.max() <= (1.e-8 if task == "cube" else 0.),
                  "Changed state or early stop")
            if label == "direct":
                stop = base["trace"]["live_steps"][j]
                check(len(path) == min(stop, 25) and bool(hit) == (stop <= 25),
                      "Not the original first 25 steps")
        log.setdefault(label, {})["physics"] = maximum
        print("Rebuilt temporal prefix", task, w, label, flush=True)
    summary = {}
    for k,item in data.items():
        summary[k] = dict(count=int(item["hits"].sum()), stops=item["stops"].tolist(),
                          hits=item["hits"].tolist(), issued=digest(item["issued"]),
                          vs_direct=change(item, data["direct"], task=="tworoom"),
                          ring_minus=change(data["ring"], item, task=="tworoom"))
    return dict(checks=log, summary=summary, starts=base["starts"], geometric=geometry(z, command, data))


def audit(args) -> None:
    gpu = run.e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    root, cache = run.root(args.scope, args.pilot)
    program = run.design(gpu, args.scope, args.pilot)
    file = root/"submitted.json"
    source = read(file)
    report = dict(source=sha(file), cells={})
    check(program == read(root/"design.json") and source["design"] == sha(root/"design.json")
          and (args.pilot or read(root/"submitted.verified.json") == dict(record=sha(file))),
          "Unverified or different temporal controls")
    with sdpa_kernel_context("math"):
        for task, w in run.cells(args.scope, args.pilot):
            key = run.kernel.name(task, w, run.DATA[task][1])
            values = {name:{a:clips.load(cache/key/name/(a+".npy"), s) for a,s in batch.items()}
                      for name,batch in source["batches"][key].items()}
            if task == "cube" and not args.pilot:
                repeat = root/"cube_positions.json"
                audit_cube(cache/key, values, read(repeat)[key])
                report["cube_positions"] = sha(repeat)
            with run.kernel.load_model(evaluator, task, w) as model, run.simulator(task) as env, \
                    h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as archive:
                report["cells"][key] = verify(model, env, archive, task, w, values)
            del model, values
            torch.cuda.empty_cache()
    check(set(report["cells"]) == set(source["batches"]) and sha(file) == report["source"]
          and program == run.design(gpu, args.scope, args.pilot), "Changed temporal test inputs")
    if not args.pilot:
        path = root/"outcomes.json"
        clips.save(path, report, args.verify)
        if args.verify:
            clips.save(root/"outcomes.verified.json", dict(record=sha(path)), False)
    print("Verified independent temporal prefix", len(report["cells"]), flush=True)


if __name__ == "__main__":
    audit(run.options(__doc__))
