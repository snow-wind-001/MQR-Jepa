"""Independent moving-frame, one-sample update and grouped image-forecast verification."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_object_reference as ref
from analysis import mqr_jepa_state_reference as memory
from analysis.mqr_jepa_erasure_effects import holm
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_scene_content import rank
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_motion as run

sm = run.sm
LEVELS = ("calibration", "diagnostic")


def response(x: dict) -> np.ndarray:
    """Recompute a single image-plane motion model by direct least squares."""
    v = x["measured"][:, :, 0]
    u = x["physical"].astype(float)
    design, target = [], []
    for a in range(1, 5):
        for b in range(a+1, a+6):
            ok = (v[:, a, 7] == 1) & (v[:, b, 7] == 1)
            q = u[ok, 5*a:5*b].sum(1)
            r = u[ok, 5*a-1]-u[ok, 5*b-1]
            design.append(np.stack((q, r), -1).reshape(-1, 2))
            target.append((v[ok, b, :2]-v[ok, a, :2]).ravel())
    return np.linalg.lstsq(np.vstack(design), np.concatenate(target), rcond=None)[0]


def build(x: dict, scale: np.ndarray, deployed: dict | None = None) -> dict:
    """Use NumPy complex numbers. An optional reader supplies the initial frame only."""
    frames = x["measured"]
    n = len(frames)
    result = []
    for i in range(5 if deployed is None else 1):
        origin, u = frames[:, i], x["physical"][:, 5*i:5*i+25]
        initial = origin
        if deployed is not None:
            p = deployed["late_values"][::2]
            ok = deployed["late_valid"][::2]
            initial = np.zeros_like(origin)
            initial[:, :, :2] = p[:, :4].reshape(n, 2, 2)
            initial[:, 1, 4:6] = p[:, 4:]
            initial[:, :, 7:] = ok[:, None, None]
        prev = x["physical"][:, i*5-1] if i else np.zeros((n, 2))
        g = ref.inputs(initial, prev, u, *scale)
        valid = ref.valid(initial)
        pose, mask = ref.relative(origin, frames[:, i+1:i+6])
        path = x["prediction"][:, i]
        start = x["z"][:, i]
        dz = np.diff(np.concatenate((start[:, None], path), axis=1), axis=1)
        result.append(dict(geometry=np.where(valid[:, None, None], g, 0.).astype("f"), obs=valid,
                           y=pose, labels=mask, start=start, dz=dz, initial=initial, teacher=origin,
                           truth=x["z"][:, i+1:i+6], world=path))
    return {k: np.concatenate([item[k] for item in result]) for k in result[0]}


def forward(d: dict, params: dict, kind: str, method: str) -> tuple:
    core = {k[5:]: v.astype(float) for k, v in params.items() if k.startswith("core.")}
    variant = sm.VARIANTS[kind]
    predicted, state, code = memory.forward(core, variant, d["geometry"], d["dz"], method)
    if kind not in ("gru", "sum"):
        check(np.max(abs(np.linalg.norm(state, axis=2)-np.linalg.norm(core["initial"]))) < 1.e-10,
              "Non-orthogonal memory")
    h = state-core["initial"]
    if method == "current":
        h.fill(0.)
    dz = np.zeros_like(d["dz"]) if method == "no_dream" or kind == "path" else d["dz"]
    latent = np.tanh(ref.linear(dz.astype(float)/core["rms"], core, "image"))
    a = ref.linear(np.dstack((code, h, latent)), params, "repair.0")
    diff = ref.linear(a*expit(a), params, "repair.2")
    z = d["world"] + diff*params["scale"][:, None]
    return predicted, z, h


def normalized(x: np.ndarray) -> np.ndarray:
    return x/np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-8)


def adapt(d: dict, adjusted: np.ndarray, h: np.ndarray) -> dict:
    """Recover ridge coefficients with normalized paired keys and a scalar Gram inverse."""
    n = len(h)//5
    x = normalized(adjusted-d["start"][:, None])
    m = normalized(h)
    results = {key: [] for key in sm.ONLINE}
    for i in range(1, 5):
        rows = slice(i*n, (i+1)*n)
        a = np.einsum("ij,ij->i", x[:n, i-1], x[rows, -1])
        b = np.einsum("ij,ij->i", m[:n, i-1], m[rows, -1])
        residual = d["start"][rows]-adjusted[:n, i-1]
        for k, v in dict(none=a*0., joint=(a+b)/2., visual=a, memory=b, constant=np.ones_like(a)).items():
            results[k].append(adjusted[rows, -1]+np.clip(v[:, None]/2., -.5, .5)*residual)
    return {"online_"+k: np.stack(v) for k, v in results.items()}


def validate(params: dict, kind: str, raw: dict, deployed: dict, saved: dict) -> float:
    differences = {}
    for mode in ("keep", *sm.ABLATIONS) if kind == "ring" else ("keep",):
        key = kind if mode == "keep" else mode
        p, z, h = forward(raw, params, kind, mode)
        first, codes, _ = forward(deployed, params, kind, mode)
        shown = deployed["obs"][:, None, None]
        expected = {key+"_pose": p, key+"_codes": z, key+"_first_pose": np.where(shown, first, 0.),
                    key+"_first_codes": np.where(shown, codes, deployed["world"])}
        if key == "ring":
            expected.update(adapt(raw, z, h))
        for k, v in expected.items():
            check(v.shape == saved[k].shape and np.isfinite(saved[k]).all(), "Invalid submitted observations")
            differences[k] = float(np.max(abs(v-saved[k])/(1.+abs(v))))
    check(set(differences) == set(saved) and max(differences.values()) < .001,
          "Live and independent paths differ "+str(differences))
    return max(differences.values())


def paired(change: np.ndarray, draws: np.ndarray) -> dict:
    """Flip all observations of one scene together, including all initializations."""
    if change.ndim != 2 or not np.isfinite(change).all() or not 1 <= change.shape[1] <= 12:
        raise ValueError("Expected finite differences [seeds,families]")
    group = change.mean(0)
    signs = np.array(list(product([1., -1.], repeat=len(group))))
    total = abs(group.sum())
    p = float(np.mean(abs(signs @ group) >= total-1.e-12*max(1., total)))
    return dict(mean=float(group.mean()), seeds=change.mean(1).tolist(), families=group.tolist(),
                better=int((group < 0).sum()), p=p,
                interval=np.quantile(group[draws].mean(1), [.025, .975]).tolist())


def retrieval(guess: np.ndarray, truth: np.ndarray) -> float:
    """Restrict each retrieval pool to the same start and horizon, share ties equally."""
    a, b = guess.astype(float), truth.astype(float)
    error = np.square(b).sum(1)[None]-2.*(a@b.T)
    nearest = error == error.min(1, keepdims=True)
    return float(np.mean(nearest.diagonal()/nearest.sum(1)))


def summarize(d: dict, forecasts: dict, groups: np.ndarray, deployed: bool) -> tuple:
    """Within a clip average over windows, then over clips within a family."""
    n, count = len(groups), len(np.unique(groups))
    blocks = 1 if deployed else 5
    values, compact, raw = {}, {}, {}
    order = np.unique(groups)
    truth = d["truth"].astype(float)
    masks = d["labels"]
    weights = {k: groups == k for k in order}

    def reduce(error, mask=None):
        a = error.reshape(len(error), blocks, n, -1)
        if mask is not None:
            w = mask.reshape(1, blocks, n, -1)
            a = np.where(w, a, 0.).sum(1)/np.maximum(w.sum(1), 1)
            visible = w.any(1)[0]
        else:
            a = a.mean(1)
            visible = np.ones(a.shape[1:], bool)
        rows = []
        for key in order:
            valid = visible & weights[key][:, None]
            check(np.all(valid.any(0)), "Undefined group at a scored horizon")
            rows.append((a*valid[None]).sum(1)/valid.sum(0))
        return np.stack(rows, 1)

    for k, (p, z) in forecasts.items():
        pred, codes = p.astype(float), z.astype(float)
        if deployed and k != "frozen":
            pred = np.stack([ref.recenter(v, d["initial"], d["teacher"]) for v in pred])
            pred[:, ~d["obs"]] = 0.
        sq = (pred-d["y"])**2
        dist = (codes-truth)**2
        changes = codes-d["start"][None, :, None, :]
        label_delta = truth-d["start"][:, None, :]
        metrics = dict(code=reduce(dist.mean(-1)), pose=reduce(sq.mean(-1), masks),
                       translation=reduce(sq[..., :2].mean(-1), masks),
                       orientation=reduce(sq[..., 2:].mean(-1), masks))
        name = ("first_" if deployed else "all_")+k
        values[k] = metrics
        raw.update({name+"_"+j: v for j, v in metrics.items()})
        info = {j: a.mean((0, 1)).tolist() for j, a in metrics.items()}
        it = codes.reshape(len(codes), blocks, n, 5, 192)
        info.update(last_by_seed={j: v[..., -1].mean(1).tolist() for j, v in metrics.items()},
                    retrieval=float(np.mean([retrieval(v[:, -1], y[:, -1]) for s in it
                        for v, y in zip(s, truth.reshape(blocks, n, 5, 192), strict=True)])),
                    change_rank=float(np.mean([rank(v[:, -1]) for v in changes])),
                    change_energy=float(np.mean(changes[:, :, -1]**2)/np.mean(label_delta[:, -1]**2)))
        move = masks[:, -1] & (np.linalg.norm(d["y"][:, -1, :2], axis=1)*16. > 2.)
        for label, selection in (("motion", move), ("still", ~move & masks[:, -1])):
            info[label] = dict(n=int(selection.sum()), mse=float(sq[:, selection, -1].mean()) if selection.any() else None)
        compact[k] = info
    check(len(values["ring"]["code"][0]) == count, "Incomplete interpretation")
    return (dict(metrics=compact, real_rank=rank(truth[:, -1]-d["start"]),
                 initial_valid=int(d["obs"].sum()), rows=len(truth)), values, raw)


def scores(pair: tuple, outputs: list, groups: np.ndarray) -> tuple:
    result, values = {}, {}
    for first, d in enumerate(pair):
        part, suffix = ("first", "_first") if first else ("all", "")
        estimates = {"frozen": (np.zeros_like(d["y"])[None], d["world"][None])}
        for k in (*sm.VARIANTS, *sm.ABLATIONS):
            estimates[k] = tuple(np.stack([o[k+suffix+axis] for o in outputs]) for axis in ("_pose", "_codes"))
        summary, table, raw = summarize(d, estimates, groups, bool(first))
        result[part] = summary
        values.update(raw)
    n = len(groups)
    ids = np.unique(groups)
    draws = np.random.default_rng(492103).integers(len(ids), size=(10000, len(ids)))
    truth = pair[0]["truth"][n:, -1].reshape(4, n, 192).astype(float)
    result["online"] = {}
    for k in sm.ONLINE:
        pred = np.stack([x["online_"+k] for x in outputs]).astype(float)
        loss = np.square(pred-truth).mean(-1)
        b = np.stack([loss[:, :, groups == j].mean(2) for j in ids], axis=-1)
        values["online_"+k] = b
        result["online"][k] = dict(prefix=b.mean((0, 2)).tolist(), mean=float(b.mean()),
                                   seeds=b.mean((1, 2)).tolist())
    contrasts = {"code_frozen": ("code", "frozen"), "pose_static": ("pose", "frozen"),
                 "code_plain": ("code", "plain"), "pose_last": ("pose", "last"),
                 "pose_gru": ("pose", "gru"), "pose_plane": ("pose", "plane"),
                 "pose_sum": ("pose", "sum"), "pose_path": ("pose", "path")}
    tests = {}
    for name, (metric, k) in contrasts.items():
        a, b = (values["all_"+key+"_"+metric][..., -1] for key in ("ring", k))
        tests[name] = paired(a-b, draws)
    tests["online"] = paired((values["online_joint"]-values["online_none"]).mean(1), draws)
    for key, p in holm({k: v["p"] for k, v in tests.items()}).items():
        tests[key]["holm"] = p
    result.update(contrasts=tests, groups=ids.tolist())
    return result, values


def main() -> None:
    args, gpu = run.data.video.options(), run.data.lewm.visual.setup()
    cfg, book, source, receipt = run.source(args.pilot, gpu)
    root, cache = run.paths(args.pilot)
    record = signed(root/"submitted.json")
    check(cfg == read(root/"design.json") and record["design"] == sha(root/"design.json"),
          "Inconsistent version")
    x = book.clips("fit", run.FIELDS)
    scale = response(x)
    check(np.allclose(scale, record["response"], rtol=0., atol=1.e-9), "Wrong motion model")
    data = build(x, scale)
    ok = data["labels"].any(1)
    rms = np.sqrt(np.mean(data["dz"][ok].astype(float)**2))
    delta = data["truth"][ok].astype(float)-data["world"][ok]
    scales = np.sqrt(np.mean(delta**2, axis=(0, 2)))
    check(digest(ok) == record["valid"] and int(ok.sum()) == record["training"]
          and abs(rms-record["rms"]) < 1.e-9 and np.allclose(scales, record["scale"], atol=1.e-8, rtol=0.),
          "Changed training-only scales")
    del data, x
    tables, outputs = {}, {}
    for part in LEVELS:
        x = book.clips(part, run.FIELDS)
        labels = run.archive.retrieve(source/(part+".npz"), receipt["arrays"][part])
        tables[part] = (build(x, scale), build(x, scale, labels))
        outputs[part] = []
    gaps = {}
    for seed in cfg["seeds"]:
        order = run.schedule(book.families("fit"), ok, seed, cfg["steps"])
        rows = {p: {} for p in LEVELS}
        for variant in cfg["variants"]:
            key = f"{seed}-{variant}"
            folder = cache/key
            file = root/"models"/(key+".json")
            a = signed(file)
            check(sha(file) == record["models"][key] and a["seed"] == seed and a["arm"] == variant
                  and a["design"] == record["design"] and a["schedule"] == digest(order), "Invalid model fit")
            params = run.archive.retrieve(folder/"weights.npz", a["weights"])
            log = run.archive.retrieve(folder/"loss.npz", a["training"])["trace"]
            check(log.shape == (cfg["steps"], 5) and np.isfinite(log).all()
                  and np.allclose(params["scale"], scales, rtol=1.e-6, atol=0.)
                  and abs(params["core.rms"]-rms) < 1.e-6, "Unstable training")
            gaps[key] = {}
            for part in LEVELS:
                saved = run.archive.retrieve(folder/(part+".npz"), a["outputs"][part])
                gaps[key][part] = validate(params, variant, *tables[part], saved)
                check(not rows[part].keys() & saved.keys(), "Duplicate arm")
                rows[part].update(saved)
            print("Verified dual predictions", key, flush=True)
        for part in LEVELS:
            outputs[part].append(rows[part])
    reports, effects = {}, {}
    for part, pair in tables.items():
        result, details = scores(pair, outputs[part], book.families(part))
        reports[part] = result
        effects[part] = run.archive.retain(cache/(part+"_families.npz"), details, args.verify)
    full = reports["diagnostic"]["contrasts"]
    eligible = dict(reader=cfg["deployable"], pose=full["pose_static"]["mean"] < 0.,
                    code=full["code_frozen"]["mean"] < 0.,
                    online=all(x["contrasts"]["online"]["mean"] < 0. for x in reports.values()))
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), reports=reports, gaps=gaps,
                                     effects=effects, eligible=eligible), args.verify)


if __name__ == "__main__":
    main()
