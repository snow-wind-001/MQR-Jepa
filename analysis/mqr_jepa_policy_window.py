"""Recover original model decisions and independently replay every 20/5 policy cross."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_imagined_measure as measured
from analysis import mqr_jepa_predictor_control as physical
from analysis.mqr_jepa_predictor_content import contrast
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_policy_window as study
from mqr.jepa.imagined_policy import Trajectory

e1, fit, actor = study.e1, study.fit, study.actor
GATES = dict(DD=(), DR=(4,), RD=(0, 1, 2, 3), RR=tuple(range(5)))
EXTRA = [(prefix, prefix+"_"+op) for prefix in ("DR", "RR") for op in ("reset", "current", "swap")]
GATES.update({k:GATES[ref] for ref, k in EXTRA})
OUT = study.OUT/"outcomes.json"


def reconstruct(model, policy, x: torch.Tensor, g: torch.Tensor, previous: torch.Tensor,
                window: str) -> Trajectory:
    """Independently interleave native teacher-forced rollout calls and masked proposals."""
    path = x[:, None]
    actions, deltas = [], []
    prior = previous[:, None]
    memory = policy.start(len(x))
    history = []
    for j in range(5):
        now = path[:, -1]
        intent = model.goal_intent(now, g, 5-j)
        command = model.intent_actor.action_mean(now, intent, model.action_encoder(previous[:, None])[:, -1])
        if j == 4 and window.endswith("_reset"):
            memory = policy.start(len(x))
        if j == 4 and window.endswith("_swap"):
            memory = policy.start(len(x))
            for i in (0, 2, 1, 3):
                _, memory = policy.step(*history[i], memory)
        history.append((now, intent, command, previous))
        op = "current" if j == 4 and window.endswith("_current") else "keep"
        delta, memory = policy.step(now, intent, command, previous, memory, op)
        actual = command+delta if j in GATES[window] else command
        actions.append(actual)
        deltas.append(delta if j in GATES[window] else torch.zeros_like(delta))
        path, prior = model.rollout_one_step(path, actual, prior, model.predictor.pos_embedding.shape[1])
        previous = actual
    return Trajectory(path[:, 1:], torch.stack(actions, 1), torch.stack(deltas, 1))


class Replay:
    def __init__(self, policy, name: str, values: dict):
        self.policy, self.name, self.values = policy, name, values
        self.calls = 0

    def plan(self, model, start, goal, previous, *, method):
        check(method == self.name and self.calls in (0, 1), "Unexpected window or solver call")
        plan = reconstruct(model, self.policy, start, goal, previous, self.name if self.calls == 0 else "DD")
        key = ("first_delta", "second_delta")[self.calls]
        check(digest(plan.adjustment.cpu().numpy()) == digest(self.values[key]), "Different applied adjustment")
        self.calls += 1
        return plan


def compare(a: dict, b: dict) -> dict:
    first, peak, _ = physical.difference(a, b)
    check(np.all((first == 0) | (first > 20)), "Intervention changed first four blocks")
    live = a["stops"] > 20
    check(np.array_equal(live, b["stops"] > 20) and not first[~live].any(), "Earlier survival changed")
    return dict(live=int(live.sum()), changed=int((first > 0).sum()), large=int((peak > 1.e-4).sum()),
                fifth=int(((first > 20) & (first <= 25)).sum()), after=int((first > 25).sum()),
                matched=int((first == 0).sum()))


def verify_cell(archive, model, policy, processor, scaler, pool, key: str, meta: dict,
                case: dict) -> tuple[dict, list]:
    original = study.physical.baseline(key, meta)
    check(case["starts"] == original["starts"] and set(case["arms"]) == set(GATES)
          and np.array_equal(case["scale"], np.stack([scaler.mean_, scaler.scale_])), "Unpaired draws")
    source = physical.reconstruct(archive, case["starts"])
    values = {}
    report = {}
    for name in GATES:
        record = case["arms"][name]
        batch = fit.retrieve(study.CACHE/key/(name+".npz"), record["arrays"])
        adapter = Replay(policy, name, batch)
        spec = SimpleNamespace(projector=False, intervention=name)
        physical.replay(model, adapter, spec, source, record["receipt"], batch, processor, scaler,
                        meta["draw"], pool)
        check(adapter.calls == 1+bool(len(batch["slots"])), "Missed a planning call")
        if name == "DD":
            study.physical.check_baseline(original, record["receipt"], batch)
        if name[1] == "R":
            reference = values[name[0]+"D"]
            study.prefixes(batch, reference)
            report[name] = compare(batch, reference)
            if len(name) > 2:
                study.prefixes(batch, values[name[:2]])
                report[name+"_vs_original"] = compare(batch, values[name[:2]])
        values[name] = batch
    rows = []
    for j, (e, t) in enumerate(case["starts"]):
        methods = {label:dict(stop=int(x["stops"][j]), success=int(x["success"][j]))
                   for label, x in values.items()}
        rows.append(dict(source=e, start=t, slot=j, draw=meta["draw"], weight=meta["weight"], methods=methods))
    return report, rows


def summary(rows: list) -> dict:
    items = sorted(rows, key=lambda r:(r["weight"], r["draw"], r["slot"]))
    origins = [(v["source"], v["start"], v["draw"], v["slot"]) for v in items]
    check(len(items) == 1800 and origins == origins[:600]*3 and len(set(e[0] for e in origins)) == 600
          and [v["weight"] for v in items] == np.repeat(sorted(TRAIN), 600).tolist(), "Unbalanced main panel")
    arrays, report, pairs = {}, {}, {}
    for label in GATES:
        samples = [v["methods"][label] for v in items]
        t = np.array([y["stop"] for y in samples]).reshape(3, 600)
        won = np.array([y["success"] for y in samples]).reshape(3, 600)
        check(np.isin(won, (0, 1)).all() and np.all((t >= 1) & (t <= 50)) and np.all((won == 1) | (t == 50)),
              "Invalid censored outcome")
        arrays[label] = dict(hit20=won*(t <= 20), hit25=won*(t <= 25), complete=won, steps=t)
        report[label] = {k:int(a.sum()) for k, a in arrays[label].items()}
    for a, b in (("RR", "RD"), ("DR", "DD"), ("RD", "DD"), ("RR", "DR"), ("RR", "DD"), *EXTRA):
        pair = pairs[a+"_minus_"+b] = {}
        for key, x in arrays[a].items():
            delta = x-arrays[b][key]
            pair[key] = contrast(delta)
            if key != "steps":
                pair[key].update(net=int(delta.sum()), rescued=int((delta > 0).sum()), harmed=int((delta < 0).sum()))
        if a[0] == b[0]:
            check(not np.any(arrays[a]["hit20"]-arrays[b]["hit20"]), "Early hit change")
            live = arrays[a]["hit20"] == 0
            pair["live"] = dict(n=int(live.sum()), treatment=int(arrays[a]["complete"][live].sum()),
                                reference=int(arrays[b]["complete"][live].sum()))
    interaction = {k:contrast(arrays["RR"][k]-arrays["RD"][k]-arrays["DR"][k]+arrays["DD"][k]) for k in arrays["DD"]}
    return dict(counts=report, comparisons=pairs, interaction=interaction)


def play(item: tuple) -> tuple:
    """Record all 25 observations; independently decide success using position and yaw."""
    from stable_worldmodel.envs.pusht.env import PushT
    start, goal, i, sent = item
    env = PushT()
    try:
        env.reset(seed=96317+i)
        env._set_state(start)
        env._set_goal_state(goal)
        states = [env._get_obs().copy()]
        for action in sent:
            observation, _, _, _, _ = env.step(action)
            states.append(observation["state"].copy())
        hits = [physical.status(x, goal)[0] for x in states[1:]]
        return np.stack(states[::5]), np.array(hits)
    finally:
        env.close()


def diagnostic(model, net, panel: dict, w: int, raw: dict, source: dict, book: dict, pool) -> dict:
    inputs = fit.features(w, "evaluation", panel, raw)
    result = {}
    for key in GATES:
        values = fit.retrieve(study.CACHE/f"fixed-{w}-{key}.npz", book[key])
        proposals = []
        for s in range(0, 372, study.learned.MICRO):
            group = slice(s, s+study.learned.MICRO)
            clip = inputs["original"][group][:, [0, 5]].clone()
            layout = torch.zeros((len(clip), 8, 192), dtype=clip.dtype)
            layout[:, [0, 5]] = clip
            z = layout.to(fit.DEVICE)
            previous = inputs["previous"][group, 0].contiguous().to(fit.DEVICE)
            proposals.append(reconstruct(model, net, z[:, 0], z[:, 5], previous, key))
        for field in ("prediction", "actions", "adjustment"):
            submitted = torch.cat([getattr(q, field) for q in proposals]).cpu().numpy()
            check(np.array_equal(submitted, values[field]), "Changed continuous branch")
        sent = study.inverse_transform(values["actions"], source["scale"])
        check(np.array_equal(values["sent"], sent), "Different physical scale")
        tasks = [(x[0], x[-1], i, sent[i]) for i, x in enumerate(source["states"])]
        states, hits = [np.stack(group) for group in zip(*pool.map(play, tasks, chunksize=4), strict=True)]
        check(np.array_equal(states, values["state"]) and np.array_equal(hits, values["hits"]),
              "Continuous simulation mismatch")
        target = np.broadcast_to(source["states"][:, -1:], states.shape)
        motion = measured.distance(states, target)
        check(np.array_equal(motion["goal"][:, 1:], hits[:, 4::5]), "Inconsistent geometric scoring")
        location = np.square(motion["pusher"][:, -1])+np.square(motion["object"][:, -1])
        check(np.allclose(location, np.square(motion["location"][:, -1]), atol=1.e-9, rtol=1.e-12),
              "Inconsistent position budget")
        result[key] = dict(**{k:v[:, -1] for k,v in motion.items() if k != "goal"},
                           pusher_sq=np.square(motion["pusher"][:, -1]), position_sq=location,
                           object_sq=np.square(motion["object"][:, -1]), position_ok=location < 400.,
                           angle_ok=motion["yaw"][:, -1] < 20.,
                           early=hits[:, :20].any(1), hit=hits.any(1), end=hits[:, -1])
        print("Rebuilt diagnostic window", w, key, flush=True)
    return result


def continuous(data: list[dict]) -> dict:
    stacked = {m:{k:np.stack([v[m][k] for v in data]).astype(float) for k in data[0][m]} for m in GATES}
    means = {m:{k:float(x.mean()) for k, x in b.items()} for m, b in stacked.items()}
    report = {}
    for a, b in (("RR", "RD"), ("DR", "DD"), ("RD", "DD"), ("RR", "DD"), *EXTRA):
        pair = report[a+"_minus_"+b] = {}
        for key in stacked[a]:
            delta = stacked[a][key]-stacked[b][key]
            pair[key] = contrast(delta)
            if a[0] == b[0]:
                check(np.array_equal(stacked[a]["early"], stacked[b]["early"]), "Earlier events differ")
                alive = stacked[b]["early"] == 0.
                pair[key]["alive"] = dict(n=int(alive.sum()), mean=float(delta[alive].mean()))
    return dict(means=means, comparisons=report)


@torch.inference_mode()
def audit(verify: bool, workers: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    fingerprint = e1.sha256_file(study.OUT/"receipts.json")
    book = read(study.OUT/"receipts.json")
    panels, raw, manifest = study.learned.inventory(gpu)
    table = study.physical.frames.groups()
    expected = {k:m for k,m in table.items() if m["panel"] in actor.PANELS}
    check(book["design"] == study.design(gpu) and set(expected) == set(book["cells"])
          and len(expected) == 36 and 1 <= workers <= 10, "Missing controls")
    _, processor = study.learned.parent.tokens.preprocess()
    records, paired, fixed = {k:[] for k in actor.PANELS}, {}, []
    with h5py.File(actor.diag.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scales = study.cached.scaling(archive, table)
        source = study.diagnostic.data(archive, manifest, raw, False)
        for w in TRAIN:
            panel = panels["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            net = study.learned.restore(w, actor.PRIMARY)
            for key, meta in sorted(expected.items()):
                if meta["weight"] != w:
                    continue
                group = meta["panel"]
                paired[key], batch = verify_cell(archive, model, net, processor, scales[group], pool,
                                                  key, meta, book["cells"][key])
                records[group].extend(batch)
                print("Rebuilt policy window", key, flush=True)
            with study.diagnostic_precision():
                fixed.append(diagnostic(model, net, panel, w, raw, source, book["diagnostic"][str(w)], pool))
            del model, net
            gc.collect()
            torch.cuda.empty_cache()
    check(fingerprint == e1.sha256_file(study.OUT/"receipts.json"), "Changed receipts")
    entry = dict(receipts=fingerprint, records=records, pairs=paired, continuous=continuous(fixed),
                 summary={k:summary(r) for k,r in records.items()})
    actor.diag.clips.save(OUT, entry, verify)
    print("Verified cross and continuous diagnostics", len(paired), len(fixed), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    audit(args.verify, args.workers)
