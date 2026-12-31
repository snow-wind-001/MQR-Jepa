"""Independently check full-horizon lag branches, early stopping and class-blind scores."""
from __future__ import annotations

from collections import Counter
from itertools import permutations
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_erasure_effects import holm
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_reacher_lag as run


def weights(costs: np.ndarray) -> np.ndarray:
    """Return probability assigned to each minimizing class, equally splitting exact ties."""
    if (costs.ndim != 3 or not len(costs) or not np.isfinite(costs).all()
            or costs.shape[1] != costs.shape[2] or costs.shape[2] not in (2, 3)):
        raise ValueError("Expected [N,2,2] or [N,3,3] paired branch errors")
    low = costs == costs.min(-1, keepdims=True)
    return low/low.sum(-1, keepdims=True)


def chance_p(choice: np.ndarray) -> float:
    """Exact two-sided label permutation independently within each source, including ties."""
    n, m, k = choice.shape
    if (not n or m != k or k not in (2, 3) or not np.isin(choice, [0., 1./3., .5, 1.]).all()
            or not (choice.sum(-1) == 1.).all()):
        raise ValueError("Invalid tie assignment")
    # Multiplication by 6 makes every possible correct mass integer-valued.
    a = (choice*6).round().astype(int)
    bound = abs(int(a.trace(axis1=1, axis2=2).sum())-6*n)
    dist = [1]
    for row in a:
        counts = Counter(sum(row[i, j] for i, j in enumerate(seq)) for seq in permutations(range(k)))
        nxt = [0]*(len(dist)+int(max(counts)))
        for amount, count in counts.items():
            for j, v in enumerate(dist):
                nxt[amount+j] += v*count
        dist = nxt
    return sum(v for i, v in enumerate(dist) if abs(i-6*n) >= bound)/sum(dist)


def tests(values: np.ndarray, main: np.ndarray, tag: str, pilot: int) -> dict:
    """One score per source after averaging its paired branches."""
    n = len(main)
    m = main.shape[1]
    labels = ("chance", "endpoint", "integral", "swap", "recent")
    others = [np.full(n, 1./m), *(values[:, run.lag.METHODS.index(k)] for k in labels[1:])]
    delta = values[:, :1]-np.stack(others, axis=1)
    rng = np.random.default_rng(972343)
    samples = 100 if pilot else 10000
    boot = []
    for _ in range(samples//100):
        rows = rng.integers(n, size=(100, n))
        boot.append(delta[rows].mean(1))
    intervals = np.quantile(np.vstack(boot), [.025, .975], axis=0).T
    rng = np.random.default_rng(972377)
    iters = 1000 if pilot else 100000
    total = abs(delta.sum(0))
    hits = np.zeros(len(labels), dtype=np.int64)
    for _ in range(iters//1000):
        signs = 2*rng.integers(2, size=(1000, n), dtype=np.int8)-1
        hits += (abs(signs.astype(float)@delta) >= total-1.e-11).sum(0)
    probability = (hits+1)/(iters+1)
    p_label = chance_p(main)
    r = {}
    for i, name in enumerate(labels):
        p = float(probability[i])
        r[tag+"-"+name] = dict(delta=float(delta[:, i].mean()), ci=intervals[i].tolist(),
             p=max(p, p_label) if i == 0 else p, sign_p=p, permutation=p_label if not i else None,
             batches=delta[:, i].reshape(-1, 3 if pilot else 50).mean(1).tolist())
    return r


def report(scores: np.ndarray, ticks: np.ndarray, pilot: int) -> dict:
    n = 3 if pilot else 500
    if (ticks.shape != (n, 3) or scores.shape != (n, 3, len(run.lag.METHODS), 3)
            or not np.isfinite(scores).all() or not np.isin(ticks, np.arange(51)).all()):
        raise ValueError("Invalid response experiment")
    alive = ticks == 0
    basic = np.arange(3)
    methods, contrasts = {}, {}
    for name, ix in (("ABC", basic), ("AB", basic[:2]), ("AC", basic[::2]), ("BC", basic[1:])):
        population = alive[:, ix]
        paired = population.all(1)
        common = alive.all(1)
        summary, values = {}, []
        for j, arm in enumerate(run.lag.METHODS):
            q = weights(scores[:, ix, j][:, :, ix])
            correct = np.diagonal(q, axis1=1, axis2=2)
            values.append(correct.mean(1))
            summary[arm] = dict(mean=float(correct.mean()), classes=correct.mean(0).tolist(),
                all_survivors=float(correct[common].mean()) if common.any() else None,
                paired_survivors=float(correct[paired].mean()) if paired.any() else None,
                survivor_classes=[float(x[mask].mean()) if mask.any() else None for x, mask in
                                  zip(correct.T, population.T, strict=True)],
                ties=int(((q > 0).sum(2) > 1).sum()), confusion=q.sum(0).tolist(),
                survivor_confusion=(q*population[:, :, None]).sum(0).tolist())
        methods[name] = dict(paired=int(paired.sum()), methods=summary)
        if name in ("ABC", "BC"):
            contrasts.update(tests(np.stack(values, 1), weights(scores[:, ix, 0][:, :, ix]), name, pilot))
    for included in (True, False):
        p = {k: r["p"] for k, r in contrasts.items()
             if k.endswith(("-chance", "-endpoint", "-integral")) == included}
        check(len(p) == (6 if included else 4), "Misclassified test family")
        for k, adjusted in holm(p).items():
            contrasts[k]["holm"] = adjusted
    identified = all(contrasts[k+"-chance"]["ci"][0] > 0. and contrasts[k+"-chance"]["holm"] < .05
                     for k in ("ABC", "BC"))
    ordered = (identified and bool(alive.all(1).any())
               and all(v["holm"] < .05 and v["delta"] > 0. for k, v in contrasts.items()
                       if k.endswith(("-chance", "-endpoint", "-integral")))
               and all(methods[k]["methods"]["full"]["all_survivors"] > 1./len(k) for k in ("ABC", "BC")))
    population = Counter("".join("ABC"[i] for i, v in enumerate(row) if v) or "none" for row in alive)
    return dict(n=n, survived=alive.sum(0).tolist(), patterns=dict(population), endpoints=methods,
                tests=contrasts, identified=bool(identified), ordered=bool(ordered))


def reference(commands: np.ndarray, a: float) -> np.ndarray:
    """Finite convolution using raw physical commands, separately for each output axis."""
    def channel(v):
        return np.convolve(np.clip(v, -1., 1.), (1.-a)*a**np.arange(len(v)), "full")[:len(v)]
    return np.apply_along_axis(channel, 1, commands.astype(float))


def ref_images(net, x: np.ndarray) -> np.ndarray:
    from torchvision.transforms import v2
    import stable_pretraining as spt
    normalize = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(**spt.data.dataset_stats.ImageNet)])
    rgb = torch.from_numpy(x.reshape(-1, 224, 224, 3)).permute(0, 3, 1, 2)
    outputs = []
    for batch in rgb.split(128):
        t = torch.zeros((128, 3, 224, 224), dtype=torch.uint8)
        t[:len(batch)] = batch
        tokens = net.encoder(normalize(t).cuda(), interpolate_pos_encoding=True)
        outputs.append(net.projector(tokens.last_hidden_state[:, 0])[:len(batch)].cpu().numpy())
    return np.concatenate(outputs).reshape(*x.shape[:-3], 192)


def ref_forecast(net, images: np.ndarray, u: np.ndarray, scale: np.ndarray, only_full: bool) -> tuple:
    z = ref_images(net, images)
    kernels = (0., .5, .8)
    f = np.stack([reference(u, p) for p in kernels], 1)
    variants = [f]
    if not only_full:
        last = f.copy()
        last[:, :, :20] = f[:, :1, :20]
        last[:, :, 20:] = np.stack([reference(u[:, 20:], p) for p in kernels], 1)
        variants.extend([np.repeat(f.mean(2, keepdims=True), 25, axis=2),
                         f[:, :, np.r_[0:5, 10:15, 5:10, 15:25]], last])
    commands = (np.stack(variants, 1)-scale[0])/scale[1]
    origin = torch.from_numpy(np.repeat(z, len(variants)*3, axis=0)).cuda()
    q = torch.from_numpy(commands.astype("f").reshape(-1, 5, 10)).cuda()
    output = []
    for a, start in zip(q.split(128), origin.split(128), strict=True):
        history = [start]
        enc = net.action_encoder(a)
        for i in range(5):
            history.append(net.predict(torch.stack(history[-3:], 1), enc[:, max(0, i-2):i+1])[:, -1])
        output.append(history[-1].cpu().numpy())
    return z, np.concatenate(output).reshape(len(z), len(variants), 3, 192)


def replay(f, env, group: dict, u: np.ndarray, x: dict, substeps: bool) -> np.ndarray:
    """Cross-check all forced trajectories against native early stopping on the private target."""
    paths = np.empty((len(u), 3, 224, 224, 3), dtype=np.uint8)
    for j, (idx, e, t) in enumerate(group["selection"]):
        check(201*e+t == idx, "Wrong origin")
        goal = f["qpos"][idx+25]
        for k, a in enumerate((0., .55, .82)):
            guide = np.empty((26, 2))
            guide[0] = 0.
            for i in range(25):
                guide[i+1] = guide[i]*a + np.clip(u[j, i].astype(float), -1., 1.)*(1.-a)
            check(np.max(abs(reference(u[j:j+1], a)[0]-guide[1:])) < 1.e-12, "Lag transmission changed")
            expected, tick = x["positions"][j, k], int(x["ticks"][j, k])
            for forced in (True, False):
                env.reset(seed=group["seed"]+j)
                env.set_state(f["qpos"][idx], f["qvel"][idx])
                env.env.task.target_qpos = None
                if not forced:
                    env.set_target_qpos(goal)
                stop, h = 0, 0
                for v in guide[1:]:
                    if substeps:
                        for _ in range(2):
                            event = env.env.step(v.astype(env.action_spec_dtype))
                            pos = env.env.physics.data.qpos
                            h += 1
                            check(np.array_equal(pos, expected[h-1]), "Different physical path")
                            hit = bool(np.max(abs(pos-goal)) < .05)
                            check(event.last() == (hit and not forced), "Wrong internal stop")
                            if hit and not stop:
                                stop = h
                            if event.last():
                                break
                    else:
                        _, _, done, truncated, data = env.step(v)
                        h += 2
                        if done:
                            stop = h if tick % 2 == 0 else h-1
                        check(not truncated and not (forced and done) and
                              np.array_equal(data["qpos"], expected[(stop or h)-1]), "Different wrapper path")
                    if stop and not forced:
                        break
                if forced:
                    paths[j, k] = env.render()
                    if not substeps:
                        hits = np.flatnonzero((np.abs(expected-goal) < .05).all(1))
                        stop = int(hits[0])+1 if len(hits) else 0
                    check(h == 50, "Truncated diagnostic")
                elif not stop:
                    check(np.array_equal(paths[j, k], env.render()), "Changed endpoint")
                check(stop == tick, "Different native hit")
    return paths


def reference_scores(x: dict, means: np.ndarray) -> float:
    z, p, y = (x[k].astype(float) for k in ("start", "expected", "measured"))
    costs = ((p[:, None]-y[:, :, None, None])**2).mean(-1)
    last = ((means-y[:, :, None])**2).mean(-1)
    a, b = p[:, None, 0]-z[:, None, None], y[:, :, None]-z[:, None, None]
    dot = np.einsum("nikd,njld->njk", a, b)
    angle = 1.-dot/np.maximum(1.e-12, np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1))
    ref = np.concatenate([costs, last[:, :, None], angle[:, :, None]], 2)
    err = float(np.abs(ref-x["scores"]).max())
    check(err < 1.e-11 and np.array_equal(ref.argmin(-1), x["scores"].argmin(-1)), "Different scores")
    return err


def source(cfg: dict, k: str, scale: np.ndarray) -> tuple:
    from sklearn.preprocessing import StandardScaler
    raw, p = run.prior.source(k, cfg["groups"][k])
    check(p == cfg["refs"][k], "Plan mismatch")
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_ = scale
    scaler.n_features_in_ = 2
    u = scaler.inverse_transform(raw["0_command"].reshape(-1, 2)).reshape(-1, 25, 2)
    return raw, u


@torch.inference_mode()
def main() -> None:
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    from stable_worldmodel.wm.utils import load_pretrained
    args = run.prior.live.study.options()
    root, cache = run.paths(args.pilot)
    parent = signed(root/"submitted.json")
    cfg = run.design(args.pilot)
    check(read(root/"design.json") == cfg and parent["design"] == sha(root/"design.json")
          and set(parent["observations"]) == set(cfg["groups"])-{"dev"}, "Invalid lag submission")
    scale = np.asarray(cfg["scale"])
    net = load_pretrained(str(run.native.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
    check(run.archive.hashes(net) == parent["model"], "Changed world model")
    old, u = source(cfg, "dev", scale)
    _, pres = ref_forecast(net, old["pixels"], u, scale, True)
    reference_set = run.archive.retrieve(cache/"prototypes.npz", parent["prototypes"])
    means = pres[:, 0].astype(float).mean(0)
    check(np.array_equal(pres[:, 0], reference_set["predicted"])
          and np.max(abs(means-reference_set["means"])) < 1.e-12, "Different dev prototypes")
    errors, all_costs, all_ticks = {}, [], []
    with run.native.native.renderer() as gl, h5py.File(run.native.DATA, "r", swmr=True) as f:
        env = ReacherDMControlWrapper(task="qpos_match", seed=0)
        try:
            for name, signature in sorted(parent["observations"].items()):
                path = root/"requests"/(name+".json")
                r = signed(path)
                check(sha(path) == signature and r["design"] == parent["design"] and r["key"] == name
                      and r["renderer"] == gl["gl"], "Stale branch")
                x = run.archive.retrieve(cache/(name+".npz"), r["arrays"])
                raw, u = source(cfg, name, scale)
                check(np.array_equal(u, x["requests"]), "Changed request queue")
                z, preds = ref_forecast(net, raw["pixels"], u, scale, False)
                check(np.array_equal(z, x["start"]) and np.array_equal(preds, x["expected"]),
                      "Different endpoint forecasts")
                frames = replay(f, env, cfg["groups"][name], u, x, args.verify)
                check(digest(frames) == r["rgb"] and np.array_equal(ref_images(net, frames), x["measured"]),
                      "Different observations")
                errors[name] = reference_scores(x, means)
                all_costs.append(x["scores"])
                all_ticks.append(x["ticks"])
                print("Rechecked full and stopped lag branches", name, flush=True)
        finally:
            env.close()
    result = report(np.concatenate(all_costs), np.concatenate(all_ticks), args.pilot)
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), errors=errors, **result), args.verify)


if __name__ == "__main__":
    main()
