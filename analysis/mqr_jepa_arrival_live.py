"""Re-encode each distinct Direct observation and independently replay visual controls."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import gc
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace
import zlib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_arrival_content as independent
from analysis.mqr_jepa_actor_control import compare
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_visual_failures import snapshot
from experiments import mqr_jepa_arrival_live as run
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc


def unpack_array(blob: dict) -> np.ndarray:
    check(blob["dtype"] == "<f4", "Non-float action information")
    raw = zlib.decompress(base64.b64decode(blob["zlib_base64"], validate=True))
    x = np.frombuffer(raw, np.float32).reshape(blob["shape"]).copy()
    check(digest(x) == blob["sha256"] and np.isfinite(x).all(), "Corrupted control trace")
    return x


def replay_env(payload: tuple) -> tuple[dict, int]:
    """Each method gets its own t=25 observation if its physical prefix changed."""
    from stable_worldmodel.envs.pusht.env import PushT

    initial, target, seed, trials = payload
    seen, images = {}, {}
    for arm, (stop, ok, cmds) in trials.items():
        check(len(cmds) == stop and np.isfinite(cmds).all(), "Invalid live commands")
        index = cmds.tobytes()
        if index not in seen:
            env = PushT()
            try:
                env.reset(seed=seed)
                states = [snapshot(env)]
                env._set_state(initial)
                env._set_goal_state(target)
                states.append(snapshot(env))
                rgb = None
                for t, cmd in enumerate(cmds, 1):
                    _, _, end, trunc, _ = env.step(cmd)
                    check(not trunc and bool(end) == bool(ok and t == stop), "Incorrect stop or success")
                    if t <= 25:
                        states.append(snapshot(env))
                    if t == 25 and not end:
                        rgb = env.render().copy()
                states.extend([states[-1]]*(27-len(states)))
                seen[index] = (bool(ok), np.asarray(states, dtype="<f8"), rgb)
            finally:
                env.close()
        success, states, rgb = seen[index]
        check(success == bool(ok) and (rgb is not None) == (stop > 25), "Ambiguous stopping record")
        images[arm] = (states, rgb)
    return images, len(seen)


def scaler_from_manifest(archive, sources: dict):
    from sklearn.preprocessing import StandardScaler

    pool = None
    for f in sources.values():
        split = read(f)["splits"]
        check(not set(split["test"]).intersection(split["train"]), "Test source in scaler")
        if pool is None:
            pool = split["train"]
        check(pool == split["train"], "Inconsistent training data")
    commands = archive["action"][:]
    mask = np.isin(archive["episode_idx"][:].ravel(), pool)
    return StandardScaler().fit(commands[mask & np.isfinite(commands).all(1)])


def reconstruct(rows: dict, archive, pool) -> tuple[dict, int, np.ndarray, np.ndarray]:
    """Recheck implicit reset state, command prefixes and t25 images even for first-plan methods."""
    from hashlib import sha256

    main = rows["direct"]
    offsets = archive["ep_offset"][:].ravel()
    raw = {m: executed(r) for m, r in rows.items()}
    tasks, starts, goals = [], [], []
    for i, (episode, step) in enumerate(main["starts"]):
        k = int(offsets[episode])+step
        starts.append(archive["pixels"][k])
        goals.append(archive["pixels"][k+25])
        trials = {}
        for arm, row in rows.items():
            stop = row["trace"]["live_steps"][i]
            trials[arm] = stop, row["episode_successes"][i], raw[arm][:stop, i]
        tasks.append((archive["state"][k], archive["state"][k+25], main["eval_seed"]+i, trials))
    records = list(pool.map(replay_env, tasks, chunksize=2))
    images = {}
    for m, row in rows.items():
        trace = row["trace"]
        history = row["paired_reset"]
        states = np.stack([v[0][m][0] for v in records], axis=1)
        hashes = [history["reset_sha256"], history["restored_sha256"], *history["physical_prefix"]]
        check([sha256(v.tobytes()).hexdigest() for v in states[:len(hashes)]] == hashes,
              "Physics matched stopping but differed in restored state or prefix")
        images[m] = [v[0][m][1] for v in records if v[0][m][1] is not None]
        check(len(images[m]) == sum(q > 25 for q in trace["live_steps"]), "Wrong number of new observations")
    return images, sum(n for _, n in records), np.stack(starts), np.stack(goals)


def probe(model, processor, frames_rgb: np.ndarray, goals: np.ndarray,
          previous: np.ndarray, call: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover the three arrays visible to the actor from the physical history."""
    device = next(model.parameters()).device
    x = {"pixels": processor._prepare_info({"pixels": frames_rgb[:, None]})["pixels"],
         "goal": processor._prepare_info({"pixels": goals[:, None]})["pixels"],
         "action": torch.as_tensor(previous[:, None])}
    check({k: e1.array_digest(a) for k, a in x.items()} == call["inputs"], "Different solve inputs")
    visible = {k: a.to(device) for k, a in x.items()}
    start = model.encode(dict(visible))["emb"][:, -1]
    target = model._encode_goal(visible)
    return start, target, visible["action"][:, 0]


def solve(model, inputs: tuple, trace: dict | None, previous: tuple | None, cfg, coeff: dict,
          j: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Rebuild actor decisions from the recorded readout and validate it with separate NumPy geometry."""
    start, goal, history = inputs
    raw_history, actions = start[:, None], history[:, None]
    blocks = []
    if trace is not None:
        for key, x in zip(("start", "goal", "last"), inputs, strict=True):
            check(np.array_equal(trace[key], x.cpu().numpy()), "Different live visual embedding or previous block")
    error = 0.
    for k in range(5):
        z = raw_history[:, -1]
        if trace is not None:
            if k and cfg.placement in ("both", ("first", "second")[j]):
                expected = independent.reference(cfg.mode, coeff, previous if j else None, start.cpu().numpy().astype(float),
                                                 trace["raw"][:, :k].astype(float), trace["commands"][:, :k].astype(float))
            else:
                expected = z.cpu().numpy()
            current = trace["inputs"][:, k]
            check(np.allclose(current, expected, atol=1.e-5, rtol=2.e-5), "Different corrected actor input")
            error = max(error, float(np.abs(current-expected).max()))
            z = torch.as_tensor(current, device=start.device)
        intent = model.goal_intent(z, goal, 5-k)
        prev = model.action_encoder(actions[:, -1:])[:, -1]
        u = model.intent_actor.action_mean(z, intent, prev)
        blocks.append(u)
        raw_history, actions = model.rollout_one_step(raw_history, u, actions, model.predictor.pos_embedding.size(1))
    command = torch.stack(blocks, 1).cpu().numpy()
    path = raw_history[:, 1:].cpu().numpy()
    if trace is not None:
        check(np.array_equal(command, trace["commands"]) and np.array_equal(path, trace["raw"]),
              "Actor or predictor did not reproduce the live trajectory")
    return command, path, error


@torch.inference_mode()
def cell(model, rows: dict, state: dict, archive, scaler, processor, pool) -> tuple[dict, list]:
    images, count, starts, goals = reconstruct(rows, archive, pool)
    old = rows["direct"]
    initial = enc.starting_actions(old, archive)
    stats = np.stack([scaler.mean_, scaler.scale_])
    check(digest(stats) == old["trace"]["action_statistics_sha256"], "Different action basis")
    detail = dict(n=old["n_eval"], unique_physical=count, methods={})
    visual, direct = {}, executed(old)
    trial = [dict(slot=i, source=e, start=s, weight=old["train_seed"], draw=old["eval_seed"],
                  steps=old["trace"]["live_steps"][i], direct=bool(old["episode_successes"][i]), results={})
             for i, (e, s) in enumerate(old["starts"])]
    for m, r in rows.items():
        actual = executed(r)
        t = r["trace"]
        common = m in run.COMMON
        cfg = run.configuration(m, r["adapter"]["readouts_sha256"]) if not common else None
        first = None
        max_error, largest = 0., 0.
        for j, call in enumerate(t["solver_calls"]):
            idx = call["slots"]
            previous = actual[20:25, idx].transpose(1, 0, 2).copy() if j else initial
            previous = scaler.transform(previous.reshape(-1, 2)).reshape(len(idx), 10)
            observed = np.stack(images[m]) if j else starts
            cache = digest(observed), digest(goals[idx]), digest(previous)
            if cache not in visual:
                measurement = probe(model, processor, observed, goals[idx], previous, call)
                visual[cache] = call["inputs"], measurement
            inputs, measurement = visual[cache]
            check(call["inputs"] == inputs, "Shared visual inputs do not match")
            trace = None
            if not common:
                trace = {k: unpack_array(v) for k, v in t["plans"][j]["evidence"].items()}
            saved = tuple(q[idx] for q in first) if j else None
            cmd, path, err = solve(model, measurement, trace, saved, cfg, state["frozen"]["fits"], j)
            if not j:
                first = (measurement[0].cpu().numpy().astype(float), path.astype(float), cmd.astype(float))
            if m == "identity":
                x = unpack(t["identity_latents"][j], len(idx))
                check(np.array_equal(x[:, 2:], path), "Changed original prediction")
            max_error = max(max_error, err)
            check(digest(cmd) == call["plan_sha256"] and [digest(q) for q in cmd] == call["per_slot_sha256"],
                  "Reconstructed plan does not match solver")
            motor = inverse_transform(cmd, stats)
            for pos, slot in enumerate(idx):
                n = min(25, t["live_steps"][slot]-j*25)
                check(np.array_equal(motor[pos, :n], actual[j*25:j*25+n, slot]), "Different physical command")
                largest = max(largest, float(np.abs(motor[pos, :n]).max()))
        detail["methods"][m] = dict(error=max_error, maximum_sent=largest,
                                    replans=len(images[m]), episode_solves=len(trial)+len(images[m]))
        for i, one in enumerate(trial):
            stop = t["live_steps"][i]
            length = min(stop, one["steps"])
            diff = np.flatnonzero((direct[:length, i] != actual[:length, i]).any(1))
            one["results"][m] = dict(success=bool(r["episode_successes"][i]), stop=stop,
                                     first_change=int(diff[0]+1) if len(diff) else None,
                                     execution=digest(actual[:stop, i]))
    return detail, trial


def aggregate(rows: list, arms: list, ref: str, early: bool) -> dict:
    # The original t31-only statistic carries direct outcomes forward for
    # early stops. For the earlier interventions all outcomes must be read.
    from itertools import product as cartesian
    weights = sorted({r["weight"] for r in rows})
    sources = sorted({r["source"] for r in rows})
    check(len({(r["weight"], r["source"]) for r in rows}) == len(rows) == len(weights)*len(sources)
          and len({(r["source"], r["start"]) for r in rows}) == len(sources), "Unbalanced paired sources")
    order = sorted(rows, key=lambda r: (r["weight"], r["source"]))
    y = np.array([[int(r["results"][m]["success"]) for m in arms] for r in order])
    t = np.array([[r["results"][m]["stop"] for m in arms] for r in order])
    delta = y-y[:, arms.index(ref):arms.index(ref)+1]
    matrix = delta.reshape(len(weights), len(sources), len(arms))
    net = matrix.sum(1)
    signs = np.array(list(cartesian((-1, 1), repeat=len(weights))))
    p = (np.abs(signs@net) >= np.abs(net.sum(0))).mean(0)
    rng = np.random.default_rng(54917)
    resample = []
    for _ in range(50):
        counts = rng.multinomial(len(sources), [1./len(sources)]*len(sources), size=200)
        resample.append(counts@matrix.sum(0)/len(rows))
    limits = np.quantile(np.vstack(resample), [.025, .975], axis=0)
    result = {}
    at_risk = t[:, arms.index("direct")] > (5 if early else 30)
    for j, arm in enumerate(arms):
        changes = sum(r["results"][arm]["execution"] != r["results"][ref]["execution"] for r in rows)
        result[arm] = dict(successes=int(y[:, j].sum()), weight_successes=y[:, j].reshape(len(weights), -1).sum(1).tolist(),
                           net=int(delta[:, j].sum()), delta=float(delta[:, j].mean()), p=float(p[j]),
                           rescued=int((delta[:, j] == 1).sum()), harmed=int((delta[:, j] == -1).sum()),
                           source_interval=limits[:, j].tolist(), changed_executions=changes,
                           weight_changes=net[:, j].tolist(), replanned=int((t[:, j] > 25).sum()),
                           success_at_risk=int(y[at_risk, j].sum()))
    if not early:
        # Cross-check against the development counting routine.
        reference = compare(rows, tuple(arms), ref)
        for name, row in result.items():
            check(all(row[k] == reference["methods"][name][k] for k in (
                "rescued", "harmed", "successes", "p", "weight_changes")), "Disagreement on control counts")
    return dict(n=len(rows), weights=weights, sources=len(sources), risk=int(at_risk.sum()),
                early=early, reference=ref, methods=result)


def audit(folder: Path, group: str, lock: str, workers: int) -> dict:
    gpu = e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    d, state, manifests, lengths = run.setup(group)
    spec = run.panel.selection(folder, lock)
    check(spec["design"] == d, "Design drift")
    expected = {run.filename(*x) for x in product(d["weights"], d["draws"], d["arms"])}
    check(expected == {p.name for p in folder.glob("dev-*.json")} ==
          {p.name for p in (folder/"requests").glob("dev-*.json")}, "Incomplete run")
    check(all(read(folder/"requests"/s)["requested_ns"] > spec["created_ns"] for s in expected),
          "Pre-registration drift")
    files = {s: e1.sha256_file(folder/s) for s in sorted(expected)}
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    processor = evaluator.swm.policy.BasePolicy(transform={"pixels": transform})
    calls, table = {}, []
    with h5py.File(run.HOME/"datasets/pusht_expert_train.h5", "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scaler = scaler_from_manifest(archive, manifests)
        for w in d["weights"]:
            weights = e1.checkpoint(run.HOME, "pusht", w)
            model = evaluator.swm.wm.utils.load_pretrained(weights).eval().requires_grad_(False).to("cuda:0")
            sha = e1.sha256_file(run.HOME/"checkpoints"/weights)
            for seed in d["draws"]:
                rows = {m: run.validate(folder, lock, d, manifests, lengths, w, seed, m) for m in d["arms"]}
                check(all(r["checkpoint"]["sha256"] == sha for r in rows.values()), "Different weights")
                detail, records = cell(model, rows, state[str(w)], archive, scaler, processor, pool)
                calls[run.clean.key(w, seed)] = detail
                table.extend(records)
                print("Verified", w, seed, len(records), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(files == {s: e1.sha256_file(folder/s) for s in sorted(expected)}, "Modified logs")
    summary = {ref: aggregate(table, d["arms"], ref, group != "validation") for ref in ("direct", d["primary"])}
    return dict(scope=group, selection=lock, gpu=gpu, records=table, summary=summary, cells=calls, inputs=files,
                script=e1.sha256_file(Path(__file__)), physical=e1.sha256_file(ROOT/"analysis/mqr_jepa_visual_failures.py"),
                comparisons=e1.sha256_file(ROOT/"analysis/mqr_jepa_actor_control.py"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=tuple(run.ARMS))
    parser.add_argument("--selection", required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check(1 <= args.workers <= 10, "Use 1 to 10 workers")
    target = run.directory(args.group, args.pilot)
    result = audit(target, args.group, args.selection, args.workers)
    frames.save(target/"summary.json", result, args.verify)
    print("Checked", args.group, len(result["records"]))
