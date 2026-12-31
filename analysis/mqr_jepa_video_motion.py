"""Independent prefix, ring, occupancy, and prequential scoring on the fixed UR5 videos."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_video_content as earlier
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_video_motion as run

archive = run.archive
sm = run.sm


def prior(net, past: dict, control: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Check the one-observation transition and full rolling prefix with upstream rollout."""
    def roll(z, a):
        x, u = (torch.as_tensor(v, device=run.DEVICE) for v in (z, a))
        results = []
        for j in range(0, len(x), 128):
            p = x[j:j+128]
            info = dict(emb=p[:, None], pixels=p.new_zeros((len(p), 1, p.size(1), 1)))
            row = net.rollout(info, u[j:j+128, None])["predicted_emb"][:, 0, p.size(1):]
            results.append(row.cpu().numpy())
        return np.concatenate(results)
    long = roll(past["z"][:, 3:], control[:, 3:])
    check(np.array_equal(long, prediction), "Frozen rollout mismatch")
    return roll(past["z"][:, :-1].reshape(-1, 1, 192),
                control[:, :5].reshape(-1, 1, 10)).reshape(-1, 5, 192)


def prepare(past: dict, actions: np.ndarray, predictions: np.ndarray, cut: int,
            name: str, local: np.ndarray, base: dict) -> sm.Inputs:
    """Form support scales and triangular sequences independently in double precision."""
    z = past["z"].astype(float)
    cur, now = z[:, -1], np.clip(past[name].astype(float), 0., 1.)
    center = cur[:cut].mean(0)
    check(np.max(abs(center-base[name+"_center"])) < 1.e-4, "Different support population")
    cumulative = np.zeros((len(z), 5, 2))
    prefix = np.zeros((len(z), 5, 50))
    for k in range(5):
        a = actions[:, 5:6+k].astype(float).reshape(len(z), -1, 2)
        cumulative[:, k] = a.sum(1)
        prefix[:, k, :10*(k+1)] = a.reshape(len(z), -1)
    groups = [cur-center, now[:, -1], np.diff(z, axis=1), local-z[:, 1:], np.diff(now, axis=1),
              predictions-cur[:, None], cumulative, prefix]
    factors = np.array([max(1.e-6, np.sqrt((v[:cut]**2).mean())) for v in groups])
    check(np.allclose(factors, base[name+"_factors"], rtol=5.e-6, atol=1.e-7), "Horizon normalization")
    def norm(v, scale):
        q = v / scale
        return q / np.maximum(1., np.linalg.norm(q, axis=-1, keepdims=True)/(4.*np.sqrt(q.shape[-1])))
    data = [norm(a, b) for a, b in zip(groups, factors, strict=True)]
    parts = [np.concatenate(data[:2], -1), np.concatenate([actions[:, :5], *data[2:5]], -1),
             np.concatenate(data[:4:-1], -1), now[:, -1]]
    return sm.Inputs(*(torch.from_numpy(v) for v in parts))


def isolate(x: sm.Inputs, arm: str, name: str) -> tuple:
    z, e, q, grid = (v.clone() for v in x)
    if arm in ("current", "one", "total"):
        e.zero_()
        if arm == "one":
            e[:, -1, 8:10] = x.events[:, -1, 8:10]
        if arm == "total":
            q[..., :50] = 0.
    if arm in ("spatial", "random", "color"):
        z[:, :192] = 0.
        e[..., 10:202] = 0.
    if arm in ("current", "one", "total", "spatial", "random", "color", "no_world") or name == "mute_world":
        e[..., 202:394] = 0.
        q[..., -192:] = 0.
    if arm == "blind" or name == "mute_future":
        q.zero_()
    return z, e, q, grid


def rotate(net, a: torch.Tensor, name: str) -> torch.Tensor:
    """Evaluate the same recurrence via disjoint complex coordinates."""
    if net.arm == "gru":
        h = torch.zeros_like(a[:, 0])
        for t in a.unbind(1):
            r, z, n = (t @ net.write.weight_ih.T + net.write.bias_ih).chunk(3, 1)
            x, y, v = (h @ net.write.weight_hh.T + net.write.bias_hh).chunk(3, 1)
            h = torch.lerp((n + (r+x).sigmoid()*v).tanh(), h, (z+y).sigmoid())
        return h
    if name == "off":
        return torch.zeros_like(a[:, 0])
    angles = .5 * net.write(a).tanh()
    if net.arm == "sum":
        return angles.sum(1)
    ix = [0, 2, 1, 3, 4] if name == "swap" else list(range(5))
    if net.arm == "three":
        ix = [3, 4]
    if name == "reset" or net.arm == "last":
        ix = [4]
    init = torch.zeros_like(a[:, 0])
    init[:, ::2] = np.sqrt(2.)
    h = init.clone()
    for k in ix:
        for j, phi in enumerate(angles[:, k].chunk(2, 1)):
            left = torch.arange(24)*2 + int(j and net.arm != "parallel")
            right = (left+1) % 48
            c = torch.complex(h[:, left], h[:, right])*torch.exp(1j*phi)
            h[:, left], h[:, right] = c.real, c.imag
    check(float((h.square().sum(1)-48.).abs().max()) < 1.e-11, "Non-orthogonal replay")
    return h-init


def rebuild(net, x: sm.Inputs, name: str) -> np.ndarray:
    z, e, q, grid = isolate(x, net.arm, name)
    a = net.sensor(e)
    h = rotate(net, a, name)
    query = net.command(torch.cat((q, torch.eye(5, dtype=q.dtype).repeat(len(z), 1, 1)), -1))
    shared = torch.cat([net.image(z), a[:, -1], h], -1)
    logits = net.output(torch.cat((shared[:, None].repeat(1, 5, 1), query, query*h[:, None]), -1))
    weights = torch.softmax(logits, -1)
    padded = np.pad(grid.numpy().reshape(-1, 14, 14), ((0, 0), (3, 3), (3, 3)))
    shifted = np.stack([padded[:, i:i+14, j:j+14].reshape(len(grid), 196)
                        for i in range(7) for j in range(7)], axis=1)
    end = np.einsum("nij,njd->nid", weights[:, :, :49].numpy(), shifted)
    end += net.template.numpy() * weights[..., -1:].numpy()
    return end - grid[:, None].numpy()


def shortcuts(y: np.ndarray, actions: np.ndarray, current: np.ndarray, base: dict) -> float:
    cut = len(y)
    errors = []
    check(not np.any(base["hold"]), "Nonstationary baseline")
    for j in range(5):
        truth = y[:, j+1]-y[:, 0]
        m = y[:, j+1].mean(0)
        v = m - current[:cut]
        factor = np.linalg.lstsq(v.reshape(-1, 1), truth.ravel(), rcond=None)[0][0].clip(0., 1.)
        errors.append(abs(base["shrink"][:, j] - (m-current[cut:])*factor).max())
        q = actions[:, 5:6+j].astype(float).reshape(len(current), -1, 2).sum(1)
        w, b = earlier.svd(q[:cut], truth)
        errors.append(abs(base["commands"][:, j] - q[cut:]@w - b).max())
    check(max(errors) < 1.e-9, "Different shortcut")
    return float(max(errors))


def validate(key: str, row: dict, cfg: dict, cache: Path, x: sm.Inputs,
             ids: np.ndarray, template: np.ndarray) -> tuple:
    seed, arm = row["seed"], row["arm"]
    cut = cfg["cut"]
    check(key == f"{seed}-{arm}" and seed in cfg["seeds"] and arm in sm.ARMS, "Wrong fit")
    model = sm.Predictor(arm, torch.as_tensor(template).float()).double().eval()
    check(row["parameters"] == sum(t.numel() for t in model.parameters()), "Inconsistent capacity")
    training = archive.retrieve(cache / "training.npz", row["training"])
    schedule = run.video.schedule(ids, seed, cfg["pilot"])
    selected = [r[:cfg["steps"][int(i>0)]] for i, r in enumerate(schedule)]
    check(row["schedule"] == [digest(t) for t in selected] and selected[0].max() < cut
          and len(row["batches"]) == len(selected)-1
          and len(training) == len(selected), "Unmatched data")
    for k, indices in enumerate(selected):
        trace = training[str(k)]
        check(indices.min() >= 0 and trace.shape == (len(indices), 2) and np.isfinite(trace).all(),
              "Incomplete training")
    versions = ("ring", "fixed", *sm.INTERVENTIONS) if arm == "ring" else (arm,)
    rows = {k: [] for k in versions}
    peak = 0.
    prev = None
    for b, item in enumerate(row["batches"]):
        i, j = item["first"], item["stop"]
        index = selected[b+1]
        expected = np.flatnonzero(ids//4 == (1 if cfg["pilot"] else 20)+b)
        check(np.array_equal(expected, np.arange(i, j)) and np.all(index[:, 32:] < i)
              and index[:, :32].min() >= i and index[:, :32].max() < j, "Wrong chronology")
        folder = cache / str(b)
        state = archive.retrieve(folder / "before.npz", item["before"])
        check(prev != item["before"] and np.allclose(state["template"], template, rtol=0., atol=2.e-7)
              and np.array_equal(state["horizon"], np.eye(5)), "Bad snapshot")
        prev = item["before"]
        model.load_state_dict({k: torch.as_tensor(a) for k, a in state.items()})
        if b == 0:
            from copy import deepcopy
            fixed = deepcopy(model)
        outputs = archive.retrieve(folder / "predictions.npz", item["predictions"])
        check(set(outputs) == set(versions), "Missing intervention")
        if b == 0 and arm == "ring":
            check(np.array_equal(outputs["ring"], outputs["fixed"]), "Different starts")
        for name in versions:
            # Reverse the row order so another row cannot be the source of the motion.
            view = x.subset(torch.arange(j-1, i-1, -1))
            m = fixed if name == "fixed" else model
            forecast = rebuild(m, view, name)[::-1]
            result = outputs[name]
            diff = float(abs(forecast-result).max())
            check(diff < 5.e-5 and result.shape == (j-i, 5, 196), f"Different {name} forecast {diff}")
            end = result + x.current[i:j, None].numpy()
            check(end.min() >= -1.e-6 and end.max() <= 1.000001, "Out of bounds forecast")
            peak = max(peak, diff)
            rows[name].append(result)
    archive.retrieve(cache / "final.npz", row["final"])
    check(prev != row["final"], "Skipped final batch")
    return {k: np.concatenate(v) for k, v in rows.items()}, peak


def scores(outputs: dict, origins: dict, truth: np.ndarray, ids: np.ndarray) -> tuple:
    """First aggregate windows by episode, then resample the single 14-batch path."""
    check(set(outputs) == set(run.MODES + run.SIMPLE), "Incomplete prediction panel")
    n = len(np.unique(ids))
    check(n % 4 == 0, "Partial path")
    samples = np.random.default_rng(214089).integers(n//4, size=(10000, n//4))

    def draw(x):
        return x.reshape(-1, 4).mean(1)[samples].mean(1)

    def episode(x):
        return earlier.by_episode(x, ids)

    current = truth[:, 0, :196]
    values, report = {}, {}
    for ix in range(5):
        label = truth[:, ix+1, :196]
        delta = label - current
        motion = np.linalg.norm(truth[:, ix+1, 196:] - truth[:, 0, 196:], axis=1)
        area = (label.sum(1) > 0.) & (current.sum(1) > 0.)
        sets = dict(small=area & (motion <= 2.), medium=area & (motion > 2.) & (motion <= 8.),
                    large=area & (motion > 8.))
        ref = episode((delta**2).mean(-1)[None])
        name = str(5*(ix+1))
        ratio, metrics, rows = {}, {}, {}
        for k, data in outputs.items():
            p = data[:, :, ix].astype(float)
            start = origins[run.readout(k)]
            loss = np.square(p-delta).mean(-1)
            rows[k] = episode(loss)
            values[f"{name}-{k}"] = rows[k]
            error = episode(np.square(p+start-label).mean(-1))
            per_seed = [float(episode(v[None]).mean()/ref.mean()) for v in loss]
            ratio[k] = np.array(per_seed)
            strata = {}
            for g, mask in sets.items():
                denom = np.square(delta[mask]).sum() / 196.
                strata[g] = (float(loss[:, mask].mean(0).sum()/denom) if denom > 0. else None)
            metrics[k] = dict(ratio=float(rows[k].mean()/ref.mean()), absolute=float(error.mean()),
                              by_seed=per_seed, motion=strata,
                              energy=float(episode((p*p).mean(-1)).mean()/ref.mean()))
        den = draw(ref)
        check(den.min() > 0. and abs(metrics["hold"]["ratio"]-1.) < 1.e-8, "Bad denominator")
        for k, value in rows.items():
            diff = rows["ring"] - value
            ci = np.quantile(draw(diff)/den, [.025, .975])
            metrics[k].update(interval=np.quantile(draw(value)/den, [.025, .975]).tolist(),
                              ring_minus=ci.tolist(), better_batches=int((diff.reshape(-1, 4).mean(1)<0).sum()),
                              stable=bool(ci[1] < 0 and (ratio["ring"] < ratio[k]).all()))
        report[name] = dict(metrics=metrics, denominator=float(ref.mean()),
                            motion={k: int(v.sum()) for k, v in sets.items()})
    a, b = (report[k]["metrics"] for k in ("5", "25"))
    passed = a["ring"]["ratio"] < 1. and all(b["ring"]["ratio"] < b[k]["ratio"]
                                              for k in ("hold", "shrink", "current"))
    return dict(by_time=report, passed=passed), values


@torch.no_grad()
def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args, gpu = run.video.options(), run.source.visual.setup()
    cfg, table, past, rollout, inv, measured = run.inputs(args.pilot, gpu)
    root, cache = run.paths(args.pilot)
    book = signed(root / "submitted.json")
    check(read(root / "design.json") == cfg and book["design"] == sha(root / "design.json")
          and set(book["models"]) == {f"{s}-{k}" for s in cfg["seeds"] for k in sm.ARMS}, "Stale experiment")
    model = load_pretrained(str(run.source.WEIGHTS / "weights.pt")).eval().requires_grad_(False).cuda()
    action = table["actions"]
    base = archive.retrieve(cache / "inputs.npz", book["base"])
    local = prior(model, past, action, rollout)
    check(np.array_equal(past["actions"], action[:, :5]) and np.array_equal(local, base["prior"]),
          "Different local transitions")
    cut = cfg["cut"]
    ids = table["starts"][:, 0]
    support = measured["target"][inv[:cut, 5:], :196]
    check(not np.intersect1d(inv[:cut], inv[cut:]).size, "Query overlap")
    x = {k: prepare(past, action, rollout, cut, k, local, base) for k in run.READOUTS}
    origin = {k: v.current[cut:].numpy() for k, v in x.items()}
    gap = shortcuts(support, action, x["final"].current.numpy(), base)
    estimates = {k: [] for k in run.MODES}
    cases = {}
    for seed in cfg["seeds"]:
        for arm in sm.ARMS:
            key = f"{seed}-{arm}"
            file = root / "models" / (key + ".json")
            record = signed(file)
            check(book["models"][key] == sha(file) and record["design"] == book["design"], "Changed fit")
            predictions, peak = validate(key, record, cfg, cache / key, x[run.readout(arm)],
                                         ids, support[:, 1:].mean(0))
            for k, a in predictions.items():
                estimates[k].append(a)
            cases[key] = dict(peak=peak, parameters=record["parameters"])
            print("Rebuilt motion model", key, flush=True)
    outputs = {k: np.stack(v) for k, v in estimates.items()}
    outputs.update({k: base[k][None] for k in run.SIMPLE})
    summary, rows = scores(outputs, origin, measured["target"][inv[cut:, 5:]], ids[cut:])
    sig = archive.retain(cache / "episodes.npz", rows, args.verify)
    run.seal(root / "audit.json", dict(submitted=sha(root / "submitted.json"), episodes=sig, gap=gap,
                                        windows=len(ids)-cut, fits=cases, **summary), args.verify)


if __name__ == "__main__":
    main()
