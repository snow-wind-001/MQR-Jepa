"""Recompute prefix feedback, motor state and forecasts for all independent key refits."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_visual_port as ref
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_keys as run

NEW = ("instant", "full", "lag", "decay")


def beta(x: dict, key: str) -> np.ndarray:
    """NumPy reference for five successive histories, with no future action."""
    if key not in NEW:
        if key not in ("offline", "time", "sum", "swap", "ring"):
            raise ValueError("Unknown prefix encoding")
        return ref.key(x, key)
    n = len(x["start"])
    z = np.concatenate([x["start"][:, None], x["prediction"]], axis=1)
    u = x["commands"].clip(-1., 1.).reshape(n, 5, 5, 2).mean(2)
    event = np.concatenate([np.diff(z, axis=1)/np.sqrt(384.), u/2.], axis=2)
    prefixes = []
    for i in range(5):
        if key == "instant":
            v = event[:, i]
        elif key == "decay":
            weights = .5**np.arange(i, -1, -1)
            v = np.einsum("btd,t->bd", event[:, :i+1], weights)
        else:
            blocks = np.zeros_like(event)
            blocks[:, :i+1] = event[:, i::-1] if key == "lag" else event[:, :i+1]
            v = blocks.reshape(n, -1)
        h = np.column_stack((v, np.ones(n)))
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        h[:, -1] -= 1.
        prefixes.append(h)
    p = np.stack(prefixes, axis=1)
    dot = np.einsum("btk,bk->bt", p[:, :4], p[:, -1])
    denom = 1.+np.square(p[:, -1]).sum(1, keepdims=True)
    return np.clip((np.arange(1, 5)/5.+dot)/denom, -1., 1.)


def estimate(x: dict, params: dict, kind: str, key: str) -> dict:
    """Compute one spectrum at a time, then apply two ordinary linear steps per command."""
    if key not in NEW:
        return ref.prior(x, params, kind, key)
    if kind != "ring":
        raise ValueError("Unregistered joint alternative")
    w = {k: v.astype(float) for k, v in params.items() if k != "trace"}
    b = beta(x, key)
    predicted = ref.spectra(x["prediction"], w, kind)
    now = ref.spectra(x["measured"], w, kind)
    corrected = predicted.copy()
    corrected[:, :4] += (now-predicted[:, -1])[:, None]*b[:, :, None]
    corrected[:, 4] = now
    d = ref.matrix(corrected, kind)
    state = np.zeros((len(now), 2))
    for j, u in enumerate(x["commands"].clip(-1., 1.).transpose(1, 0, 2)):
        state = ref.step(d[:, j//5], state, u)
    return dict(beta=b, path=corrected, current=now, residual=state)


@torch.no_grad()
def training_signatures(fit: dict, device: str) -> dict:
    """Slice the five windows from raw observations without reusing the optimizer tensors."""
    history = []
    for j in range(0, 25, 5):
        history.append(dict(start=fit["codes"][:, j], measured=fit["codes"][:, j+25],
                            prediction=fit["predictions"][:, j//5], commands=fit["commands"][:, j:j+25]))
    tensors = run.vp.History(*(torch.tensor(np.concatenate([v[k] for v in history]), device=device,
                                              dtype=torch.float32) for k in history[0]))
    rows = [dict(zip(history[0], (a.cpu().double().numpy() for a in block), strict=True))
            for block in zip(*(v.split(len(fit["codes"])) for v in tensors), strict=True)]
    signatures = {}
    for k in run.keys.KEYS:
        expected = np.concatenate([beta(x, k) for x in rows])
        result = run.keys.features(tensors, k).beta.cpu().numpy()
        error = float(np.abs(expected-result).max())
        check(error < 1.e-6, "Inconsistent training histories")
        signatures[k] = dict(digest=digest(result), max_error=error)
    return signatures


@torch.no_grad()
def forecasts(model, dev: dict, scale: np.ndarray, params: dict, pred: dict,
              kind: str, key: str) -> dict:
    x = ref.history(dev)
    values = estimate(x, params, kind, key)
    future = dev["commands"][:, 25:30].astype("f").astype(float)
    values["near"] = ref.local(x["measured"], future.clip(-1., 1.), params, values, kind)
    check(set(pred) == set(values) | {"far"}, "Missing prediction arrays")
    diff = {k: float(np.abs(pred[k]-v).max()) for k, v in values.items()}
    check(diff["beta"] < 1.e-6 and max(diff.values()) < .00015, "Memory check failed "+str(diff))
    far = ref.reference(model, dev["codes"][:, 25], dev["commands"][:, 25:], scale, pred["residual"])
    check(np.array_equal(far, pred["far"]), "Frozen rollout mismatch")
    return diff


def contrasts(values: dict, pilot: int) -> dict:
    """Average fits within source before testing all 24 primary comparisons."""
    names = ("ring", *run.keys.VARIANTS)
    if set(values) != set(names) or len({len(v) for v in values.values()}) != 1:
        raise ValueError("Expected all key substitutions on the same fits")
    means = {k: np.stack(values[k]).mean(0) for k in names}
    diffs = {metric+"-"+k: means["ring"][:, j]-means[k][:, j] for j, metric in
             enumerate(("near", "far")) for k in run.keys.VARIANTS}
    t = ref.paired(np.stack(list(diffs.values()), 1), pilot=pilot)
    adj = ref.holm(dict(zip(diffs, t["p"].tolist(), strict=True)))
    comparisons = {k: dict(delta=float(t["mean"][i]), ci=t["ci"][i].tolist(),
                           p=float(t["p"][i]), holm=adj[k]) for i, k in enumerate(diffs)}
    return dict(means={k: v.mean(0).tolist() for k, v in means.items()}, comparisons=comparisons)


def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args, gpu = run.data.previous.options(), run.data.visual.setup()
    cfg, dataset = run.spec(args.pilot, gpu)
    root, cache = run.paths(args.pilot)
    sub = signed(root/"submitted.json")
    check(cfg == read(root/"design.json") and sub["design"] == sha(root/"design.json"), "Different training")
    model = load_pretrained(str(run.data.native.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
    check(run.archive.hashes(model) == dataset.receipt["model"], "Wrong predictor")
    fit, dev = dataset.load("fit"), dataset.load("dev")
    center, rms, std = ref.fit_stats(fit)
    stamps = training_signatures(fit, run.training.DEVICE)
    checks, values, parts = {}, {}, {}
    parent, _ = run.training.paths(int(bool(args.pilot)))
    for seed in cfg["seeds"]:
        base_cache, base = run.original(args.pilot, seed, "ring")
        first = f"{seed}-ring"
        original = run.archive.retrieve(base_cache/(first+"-ring.npz"), base["results"]["ring"])
        summary, d = ref.score(original, dev, std)
        review = signed(parent/"checks"/(first+".json"))["results"]["ring"]
        check(review == dict(stats=summary, paired=digest(d)), "Different reference scores")
        values.setdefault("ring", []).append(d)
        parts.setdefault("ring", []).append(summary)
        order = np.random.default_rng(271791+seed).integers(0, 5*len(fit["codes"]), (cfg["steps"], 256))
        for label, (kind, key) in run.keys.VARIANTS.items():
            name = f"{seed}-{label}"
            path = root/"fits"/(name+".json")
            row = signed(path)
            _, source = run.original(args.pilot, seed, kind)
            check(sub["fits"][name] == sha(path) and row["design"] == sub["design"] and row["name"] == name
                  and row["schedule"] == digest(order) == source["schedule"]
                  and row["train_key"] == stamps[key]["digest"] and row["parameters"] == source["parameters"],
                  "Mismatched initialization family, training key or sample order")
            params = run.archive.retrieve(cache/(name+".npz"), row["fit"])
            pred = run.archive.retrieve(cache/(name+"-out.npz"), row["result"])
            check(np.array_equal(params["change_scale"], std.astype("f"))
                  and np.array_equal(params["center"], center.astype("f"))
                  and np.array_equal(params["rms"], rms.astype("f"))
                  and params["trace"].shape == (cfg["steps"], 4) and np.isfinite(params["trace"]).all(),
                  "Wrong fit statistics or training trace")
            file = root/"checks"/(name+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            summary, d = ref.score(pred, dev, std)
            if not (args.resume and ready.exists()):
                error = forecasts(model, dev, dataset.scale, params, pred, kind, key)
                run.seal(file, dict(parent=sha(path), stats=summary, paired=digest(d), max_error=error,
                                    trace=params["trace"][[0, -1]].tolist()), args.verify)
            record = signed(file) if args.verify else read(file)
            check(record["parent"] == sha(path) and record["stats"] == summary and
                  record["paired"] == digest(d), "Prediction scores changed")
            values.setdefault(label, []).append(d)
            parts.setdefault(label, []).append(summary)
            checks[name] = sha(file)
            print("Verified temporal refit", name, flush=True)
    check(checks.keys() == sub["fits"].keys() and run.archive.hashes(model) == dataset.receipt["model"],
          "Missing refit or changed LeWM")
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), n=len(dev["codes"]), checks=checks,
                                      training=stamps, parts=parts, **contrasts(values, args.pilot)), args.verify)


if __name__ == "__main__":
    main()
