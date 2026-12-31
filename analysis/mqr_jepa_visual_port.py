"""Independently rebuild Reacher memory estimates, short forecasts and frozen LeWM rollouts."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_erasure_effects import holm
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_scene_content import rank
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_port as run

vp = run.vp


def key(x: dict, mode: str) -> np.ndarray:
    """Reference key from successive Householder-plane rotations in double precision."""
    b = len(x["start"])
    t = np.arange(1, 5)/5.
    if mode in ("time", "offline"):
        return np.tile(t if mode == "time" else t*0., (b, 1))
    diff = np.diff(np.concatenate((x["start"][:, None], x["prediction"]), 1), axis=1)
    u = x["commands"].clip(-1., 1.).reshape(b, 5, 5, 2).mean(2)
    event = np.dstack((diff/np.sqrt(384.), u/2.))
    states = []
    pole = np.zeros((b, 195))
    pole[:, -1] = 1.
    for end in range(1, 6):
        if mode == "sum":
            v = np.column_stack((event[:, :end].sum(1), np.ones(b)))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
        else:
            v = pole.copy()
            order = list(range(end))
            if mode == "swap" and end >= 3:
                order[1:3] = [2, 1]
            for j in order:
                length = np.linalg.norm(event[:, j], axis=1, keepdims=True)
                axis = event[:, j]/np.maximum(length, 1.e-30)
                old = (v[:, :-1]*axis).sum(1, keepdims=True)
                angle = np.arctan(length)
                c, s = np.cos(angle), np.sin(angle)
                v[:, :-1] += ((c-1.)*old+s*v[:, -1:])*axis
                v[:, -1:] = c*v[:, -1:]-s*old
        states.append(v-pole)
    h = np.stack(states, 1)
    return np.clip((t+(h[:, :4]*h[:, 4:]).sum(-1))/(1.+np.square(h[:, 4:]).sum(-1)), -1., 1.)


def linear(x: np.ndarray, w: dict, name: str) -> np.ndarray:
    return x @ w[name+".weight"].T+w.get(name+".bias", 0.)


def gate(x: np.ndarray) -> np.ndarray:
    return x*expit(x)


def spectra(z: np.ndarray, w: dict, kind: str) -> np.ndarray:
    v = (z-w["center"])/w["rms"]
    v = np.zeros_like(v) if kind == "constant" else v
    return linear(gate(linear(v, w, "spectrum.0")), w, "spectrum.2")


def matrix(p: np.ndarray, kind: str) -> np.ndarray:
    """Directly form the symmetric contraction, without orthogonal port states."""
    l, r = np.moveaxis(.025+.95*expit(p[..., :2]), -1, 0)
    a = .5*np.pi*np.tanh(p[..., 2])
    if kind == "scalar":
        r = l
    if kind in ("axis", "scalar"):
        a = a*0.
    x, y = np.cos(a), np.sin(a)
    cross = (l-r)*x*y
    return np.stack((l*x*x+r*y*y, cross, cross, l*y*y+r*x*x), -1).reshape(*p.shape[:-1], 2, 2)


def step(d: np.ndarray, state: np.ndarray, action: np.ndarray) -> np.ndarray:
    for _ in range(2):
        state = np.einsum("bij,bj->bi", d, state+action*.5)
    return state


def prior(x: dict, raw: dict, kind: str, mode: str) -> dict:
    """Read only start, measured, prediction and earlier issued requests."""
    w = {k: v.astype(float) for k, v in raw.items() if k != "trace"}
    b = len(x["start"])
    beta = key(x, mode)
    knots = spectra(x["prediction"], w, kind)
    now = spectra(x["measured"], w, kind)
    if mode != "blind":
        knots[:, :-1] += beta[..., None]*(now-knots[:, -1])[:, None]
        knots[:, -1] = now
    if mode in ("last", "terminal") or kind in ("recent", "endpoint"):
        knots[:] = now[:, None]
    u = x["commands"].clip(-1., 1.)
    state = np.zeros((b, 2))
    if kind in ("gru", "add"):
        a = np.dstack((knots, u.reshape(b, 5, 10)))
        if kind == "add":
            state = linear(gate(linear(a, w, "add.0")), w, "add.2").sum(1)
        else:
            h = np.zeros((b, 16))
            for j in range(5):
                i = a[:, j] @ w["cell.weight_ih"].T+w["cell.bias_ih"]
                l = h @ w["cell.weight_hh"].T+w["cell.bias_hh"]
                r, z, _ = np.split(expit(i+l), 3, 1)
                v = np.tanh(i[:, 32:]+r*l[:, 32:])
                h = z*h+(1.-z)*v
            state = linear(h, w, "hidden_to_command")
    elif kind != "none" and mode != "clear":
        d = matrix(knots, kind)
        for j in range(20 if kind == "recent" or mode == "last" else 0, 25):
            state = step(d[:, j//5], state, u[:, j])
    return dict(beta=beta, current=now, path=knots, residual=state)


def local(z: np.ndarray, u: np.ndarray, params: dict, state: dict, kind: str) -> np.ndarray:
    w = {k: v.astype(float) for k, v in params.items() if k != "trace"}
    data = gate(linear((z-w["center"])/w["rms"], w, "local.0"))
    y = gate(linear(data, w, "local.2"))
    m = state["residual"]
    d = matrix(state["current"], kind)
    items = []
    for j in range(5):
        m = step(d, m, u[:, j])
        if j in (0, 2, 4):
            a, b = (u[:, :j+1].sum(1)+state["residual"]-m).T
            terms = np.stack((a, b, a*a, a*b, b*b), 1)
            movement = np.einsum("bi,bj,kij->bk", terms, y, w["read.weight"].reshape(192, 5, 96),
                                 optimize=True)
            items.append(z+movement*w["change_scale"][1])
    return np.stack(items, 1)


def history(x: dict) -> dict:
    return dict(start=x["codes"][:, 0].astype(float), measured=x["codes"][:, 25].astype(float),
                prediction=x["predictions"][:, 0].astype(float),
                commands=x["commands"][:, :25].astype("f").astype(float))


def reference(net, z: np.ndarray, u: np.ndarray, scale: np.ndarray,
              estimate: np.ndarray) -> np.ndarray:
    """Decompose native rollout into the action encoder and individual predictor calls."""
    adjusted = u.copy()
    shift = estimate.astype(float)/np.maximum(5., np.linalg.norm(estimate.astype(float), axis=1)[:, None]/.12)
    adjusted[:, :5] += shift[:, None]
    plan = ((adjusted-scale[0])/scale[1]).astype("f").reshape(-1, 5, 10)
    results = []
    for j in range(0, len(z), 128):
        actions = net.action_encoder(torch.tensor(plan[j:j+128], device="cuda:0"))
        codes = [torch.tensor(z[j:j+128], device="cuda:0")]
        for t in range(5):
            visible = torch.stack(codes[-3:], 1)
            codes.append(net.predict(visible, actions[:, max(0, t-2):t+1])[:, -1])
        results.append(torch.stack(codes[1:], 1).cpu().numpy())
    return np.concatenate(results)


def retrieval(prediction: np.ndarray, truth: np.ndarray) -> float:
    """Identification of the actual target among the images at the same horizon."""
    wins = 0
    for j in range(0, len(truth), 128):
        a = prediction[j:j+128].astype(float)
        b = truth[j:j+128].astype(float)
        score = 2.*a@b.T-np.square(b).sum(1)
        wins += int(np.sum(score.argmax(1) == np.arange(len(a))))
    return wins/len(truth)


def score(pred: dict, dev: dict, std: np.ndarray) -> tuple[dict, np.ndarray]:
    target = dev["codes"].astype(float)
    initial = target[:, 25]
    near = np.square(pred["near"]-target[:, [26, 28, 30]]).mean(-1)
    far = np.square(pred["far"]-target[:, 30::5]).mean(-1)
    src = np.column_stack(((near/np.square(std)).mean(1), far[:, -1]))
    stats = dict(near=near.mean(0).tolist(), far=far.mean(0).tolist(),
                 avg=src.mean(0).tolist(), magnitude=float(np.linalg.norm(pred["residual"], axis=1).mean()))
    extra = {}
    for t in (5, 15, 25):
        z = pred["far"][:, t//5-1]
        actual = target[:, 25+t]
        extra[str(t)] = dict(rank=rank(z-initial), energy=float(np.square(z-initial).mean()/
                              np.square(actual-initial).mean()), hit=retrieval(z, actual))
    stats["codes"] = extra
    return stats, src


def paired(d: np.ndarray, *, pilot: int) -> dict:
    if d.ndim != 2 or not np.isfinite(d).all() or not len(d):
        raise ValueError("Finite [sources,contrasts] required")
    n = len(d)
    rng = np.random.default_rng(601991)
    boot = []
    for _ in range(2 if pilot else 100):
        ix = rng.integers(0, n, size=(100, n))
        boot.append(d[ix].mean(1))
    ci = np.quantile(np.concatenate(boot), [.025, .975], axis=0)
    rng = np.random.default_rng(824909)
    hits, total = np.zeros(d.shape[1], int), (1000 if pilot else 100000)
    obs = np.abs(d.sum(0))
    for _ in range(total//1000):
        signs = rng.integers(2, size=(1000, n), dtype=np.int8)*2-1
        hits += (abs(signs.astype(float) @ d) >= obs-1.e-13).sum(0)
    return dict(mean=d.mean(0), ci=ci.T, p=(hits+1)/(total+1))


def summary(stats: dict, values: dict, dev: dict, pilot: int) -> dict:
    combined = {k: np.stack(v).mean(0) for k, v in values.items()}
    contrasts = {}
    for j, key in enumerate(("near", "far")):
        for name in ("none", "gru", "endpoint", "recent", "add", "offline", "swap"):
            contrasts[key+"-"+name] = combined["ring"][:, j]-combined[name][:, j]
    contrasts["far-frozen"] = combined["ring"][:, 1]-combined["frozen"][:, 1]
    tests = paired(np.stack(list(contrasts.values()), 1), pilot=pilot)
    adj = holm(dict(zip(contrasts, tests["p"].tolist(), strict=True)))
    pairs = {k: dict(delta=float(tests["mean"][i]), ci=tests["ci"][i].tolist(), p=float(tests["p"][i]),
                     holm=adj[k]) for i, k in enumerate(contrasts)}
    improved = pairs["near-none"]["delta"] < 0 or pairs["far-frozen"]["delta"] < 0
    z = dev["codes"].astype(float)
    ref = {str(t): rank(z[:, t+25]-z[:, 25]) for t in (5, 15, 25)}
    return dict(parts=stats, means={k: v.mean(0).tolist() for k, v in combined.items()}, truth_rank=ref,
                n=len(z), comparisons=pairs, advance=improved and not pilot)


def fit_stats(fit: dict) -> tuple:
    x = fit["codes"].astype(float)
    a = x[:, 25:46:5]
    targets = x[:, np.add.outer(np.arange(25, 46, 5), [1, 3, 5])]
    std = np.sqrt(np.square(targets-a[:, :, None]).mean(axis=(0, 1, 3)))
    center = a.mean((0, 1))
    return center, np.sqrt(np.square(a-center).mean()), std


@torch.no_grad()
def audit(file, cache, name, item, model, dev, scale, std, kind, parent, verify) -> None:
    w = run.archive.retrieve(cache/(name+".npz"), item["fit"])
    check(np.array_equal(w["change_scale"], std.astype("f")) and np.isfinite(w["trace"]).all(),
          "Incorrect fit scaling")
    x, results, peaks = history(dev), {}, {}
    baseline = None
    for mode, receipt in item["results"].items():
        prediction = run.archive.retrieve(cache/(name+"-"+mode+".npz"), receipt)
        matrix_values = prior(x, w, kind, mode)
        future = dev["commands"][:, 25:30].astype("f").astype(float)
        matrix_values["near"] = local(x["measured"], future, w, matrix_values, kind)
        diff = {k: float(abs(matrix_values[k]-prediction[k]).max()) for k in matrix_values}
        check(diff["beta"] < 1.e-6 and max(diff.values()) < .00015, "Independent prediction differs "+str(diff))
        # Resubmit the actual rounded impulse after checking it independently.
        measured, cmd = dev["codes"][:, 25], dev["commands"][:, 25:]
        future_code = reference(model, measured, cmd, scale, prediction["residual"])
        check(np.array_equal(prediction["far"], future_code), "Different frozen rollout")
        if kind == "none" or mode == "clear":
            check(not prediction["residual"].any(), "Unintended memory")
            baseline = digest(future_code)
            # The source used a different image/trajectory batch size.
            diff["batch"] = float(abs(dev["predictions"][:, 5]-future_code).max())
            check(diff["batch"] < .0003, "Unmodified LeWM path differs")
        key_name = kind if mode == "ring" else mode
        stats, values = score(prediction, dev, std)
        results[key_name] = dict(stats=stats, paired=digest(values))
        peaks[key_name] = diff
    run.seal(file, dict(parent=parent, results=results, max_error=peaks,
                         trace=w["trace"][[0, -1]].tolist(), baseline=baseline), verify)


def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args, gpu = run.data.previous.options(), run.data.visual.setup()
    root, cache = run.paths(args.pilot)
    dataset = run.Dataset(args.pilot, gpu)
    cfg, sub = read(root/"design.json"), signed(root/"submitted.json")
    check(cfg == run.design(args.pilot, gpu, dataset) and sub["design"] == sha(root/"design.json"),
          "Mismatched protocol")
    base = load_pretrained(str(run.data.native.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
    check(run.archive.hashes(base) == dataset.receipt["model"], "Different frozen model")
    fit, dev = dataset.load("fit"), dataset.load("dev")
    center, rms, std = fit_stats(fit)
    signatures, stats, values = {}, {}, {}
    baseline = set()
    for seed in cfg["seeds"]:
        order = np.random.default_rng(271791+seed).integers(0, 5*len(fit["codes"]), (cfg["steps"], 256))
        for kind in vp.VARIANTS:
            name = f"{seed}-{kind}"
            path = root/"fits"/(name+".json")
            item, stamp = signed(path), sha(path)
            check(sub["items"][name] == stamp and item["key"] == name and item["design"] == sub["design"]
                  and item["schedule"] == digest(order)
                  and set(item["results"]) == (set(run.PANEL) if kind == "ring" else {"ring"}),
                  "Incomplete control")
            torch.manual_seed(289013+seed)
            net = vp.Observer(kind)
            net.center.copy_(torch.as_tensor(center))
            net.rms.copy_(torch.as_tensor(rms))
            net.change_scale.copy_(torch.as_tensor(std))
            check(run.archive.hashes(net) == item["initial"]
                  and item["parameters"] == sum(p.numel() for p in net.parameters()), "Incorrect initialization")
            file = root/"checks"/(name+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            if not (args.resume and ready.exists()):
                audit(file, cache, name, item, base, dev, dataset.scale, std, kind, stamp, args.verify)
            record = signed(file) if args.verify else read(file)
            check(record["parent"] == stamp, "Different fit")
            signatures[name] = sha(file)
            if record["baseline"] is not None:
                baseline.add(record["baseline"])
            for mode, receipt in item["results"].items():
                key_name = kind if mode == "ring" else mode
                pred = run.archive.retrieve(cache/(name+"-"+mode+".npz"), receipt)
                s, d = score(pred, dev, std)
                check(record["results"][key_name] == dict(stats=s, paired=digest(d)), "Scores changed")
                values.setdefault(key_name, []).append(d)
                stats.setdefault(key_name, []).append(s)
            print("Verified independent visual memory", name, flush=True)
    check(len(baseline) == 1 and signatures.keys() == sub["items"].keys(), "Missing uncorrected control")
    # Frozen is the exact same, unconditioned future rollout as zero memory.
    values["frozen"] = values["none"]
    final = summary(stats, values, dev, args.pilot)
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), checks=signatures, **final),
             args.verify)


if __name__ == "__main__":
    main()
