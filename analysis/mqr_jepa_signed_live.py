"""Reconstruct all nominal solves and post-plan signed corrections before counting paired outcomes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_arrival_live as audit
from analysis import mqr_jepa_signed_control as signed
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from experiments import mqr_jepa_signed_live as run

REFERENCE = "direct"


def expected(mode, context, second, stats, state) -> tuple:
    """Rebuild adjusted commands using only solver-visible image encodings and original plans."""
    cfg = run.live.CONTROLS[mode]
    z0, _, p0, u0 = context
    z, goal, p, u = second
    w = np.asarray(state[cfg.mapping]["coefficients"])
    base = inverse_transform(u, stats)
    raw = base.astype(np.float64)
    norm = np.sqrt(np.square(stats[1]).mean())
    correction = (goal.astype(float)-z)@w-raw.sum(1)
    s, e = np.zeros(len(z)), np.zeros((len(z), 2))
    if cfg.mode == "predicted":
        correction = (goal.astype(float)-p[:, -1])@w
    elif cfg.mode != "fixed":
        first = signed.keys(z0, p0, -u0 if cfg.mode == "mirror" else u0)
        last = signed.keys(z, p, u)
        family = cfg.mode if cfg.mode not in ("mirror", "opposite") else "ring"
        x, y = first[family], last[family]
        s = 2*(x*y).sum(1)/np.maximum((x*x+y*y).sum(1), 1.e-24)
        e = inverse_transform(u0, stats).astype(float).sum(1)-(z.astype(float)-z0)@w
        correction += s[:, None]*e/2
        if cfg.mode == "opposite":
            correction *= -1.
    delta = correction/np.maximum(cfg.tail, np.linalg.norm(correction, axis=1, keepdims=True)/norm)
    raw[:, -cfg.tail:] += delta[:, None]
    return raw, correction, s, e


def check_revision(row, prior, current, state, stats) -> dict:
    mode, trace = row["mode"], row["trace"]
    log = trace["plans"][1]
    raw, d, s, e = expected(mode, prior, current, stats, state)
    original, altered = (audit.unpack_array(log[k]) for k in ("nominal", "adjusted"))
    call = trace["solver_calls"][1]
    check(np.array_equal(original, current[-1]) and digest(altered) == call["plan_sha256"]
          and [digest(a) for a in altered] == call["per_slot_sha256"], "Nonmatching operator output")
    correction_error = float(np.abs(np.asarray(log["requested"])-d).max())
    check(correction_error < 1.e-4 and np.abs(np.asarray(log["score"])-s).max() < 3.e-5 and
          np.abs(np.asarray(log["innovation"])-e).max() < 1.e-8, "Wrong history or correction")
    actual, baseline = (inverse_transform(x, stats) for x in (altered, original))
    diff = actual.astype(float)-baseline
    dev = float(np.abs(actual-raw).max())
    horizon = run.live.CONTROLS[mode].tail
    check(dev < 1.e-5 and np.all(diff[:, :-horizon] == 0.) and
          np.linalg.norm(diff, axis=2).max() < np.sqrt(np.mean(stats[1]**2))+1.e-6, "Wrong actuator command")
    sent = executed(row)
    used, clipped = 0., 0
    for i, slot in enumerate(call["slots"]):
        n = trace["live_steps"][slot]-25
        check(np.array_equal(sent[25:25+n, slot], actual[i, :n]), "Altered command not sent")
        used += float(np.square(diff[i, :n]).sum())
        clipped += int(np.linalg.norm(d[i]) > horizon*np.sqrt(np.square(stats[1]).mean()))
    return dict(correction_error=correction_error, command_error=dev, clipped=clipped, sent_energy=used,
                full_energy=float(np.square(diff).sum()), peak=float(np.abs(actual).max()))


def replay(model, rows, state, archive, scaler, processor, pool):
    images, paths, starts, goals = audit.reconstruct(rows, archive, pool)
    direct = rows[REFERENCE]
    trace = direct["trace"]
    stats = np.stack([scaler.mean_, scaler.scale_])
    check(digest(stats) == trace["action_statistics_sha256"], "Different normalization")
    initial = enc.starting_actions(direct, archive)
    reference = executed(direct)
    evidence, details = [], {}
    for j, call in enumerate(trace["solver_calls"]):
        idx = call["slots"]
        history = initial if not j else reference[20:25, idx].transpose(1, 0, 2).copy()
        previous = scaler.transform(history.reshape(-1, 2)).reshape(len(idx), 10)
        x = starts if not j else np.stack(images[REFERENCE])
        if j:
            check(all(np.array_equal(np.stack(v), x) for v in images.values()), "Different live sensors")
        inputs = audit.probe(model, processor, x, goals[idx], previous, call)
        cmd, path, _ = audit.solve(model, inputs, None, None, None, {}, j)
        z, g = [t.cpu().numpy() for t in inputs[:2]]
        full = np.concatenate((z[:, None], g[:, None], path), axis=1)
        stored = audit.unpack_array(rows["identity"]["trace"]["identity_latents"][j])
        check(np.array_equal(full, stored) and digest(cmd) == call["plan_sha256"]
              and [digest(v) for v in cmd] == call["per_slot_sha256"], "Different Direct forecasts")
        raw = inverse_transform(cmd, stats)
        for k, slot in enumerate(idx):
            end = min(25, trace["live_steps"][slot]-25*j)
            check(np.array_equal(raw[k, :end], reference[j*25:j*25+end, slot]), "Nominal command changed")
        evidence.append((z, g, path, cmd))
        for m, r in rows.items():
            if m in run.COMMON:
                continue
            log = r["trace"]["plans"][j]
            check(log["visual_sha256"] == digest(full), "Different visual input to memory")
            if not j:
                details[m] = dict(extra_bytes=log["extra_bytes"])
            else:
                details[m].update(check_revision(r, tuple(v[idx] for v in evidence[0]), evidence[1], state, stats))
    pairs = []
    for i, (source, t) in enumerate(direct["starts"]):
        item = dict(slot=i, source=source, start=t, draw=direct["eval_seed"], weight=direct["train_seed"], arms={})
        for name, row in rows.items():
            stop = row["trace"]["live_steps"][i]
            item["arms"][name] = dict(stop=stop, success=int(row["episode_successes"][i]))
        pairs.append(item)
    for name, row in rows.items():
        issued = executed(row)
        for i, item in enumerate(pairs):
            one = item["arms"][name]
            n = min(one["stop"], item["arms"][REFERENCE]["stop"])
            changed = np.flatnonzero((issued[:n, i] != reference[:n, i]).any(1))
            one.update(executed=digest(issued[:one["stop"], i]),
                       first_change=int(changed[0])+1 if len(changed) else None)
    return dict(unique_paths=paths, methods=details, solves=len(evidence)), pairs


def aggregate(records: list[dict], design: dict, ref: str) -> dict:
    """Use repeated source IDs as clusters, retaining the upstream trial-weighted denominator."""
    weights, draws, modes = design["weights"], design["draws"], design["arms"]
    data = sorted(records, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    size = len(draws)*design["n"]
    check(len(data) == len(weights)*size and
          len({(r["weight"], r["draw"], r["slot"]) for r in data}) == len(data), "Missing starts")
    first = [(r["draw"], r["slot"], r["source"], r["start"]) for r in data[:size]]
    check(all([(r["draw"], r["slot"], r["source"], r["start"]) for r in data if r["weight"] == w] == first
              for w in weights), "Different observations per training weight")
    sources, cluster = np.unique([r["source"] for r in data], return_inverse=True)
    check(len(sources) == design["origins"], "Incorrect number of source clusters")
    values = np.array([[r["arms"][m]["success"] for m in modes] for r in data])
    diff = values-values[:, [modes.index(ref)]]
    net = diff.reshape(len(weights), size, len(modes)).sum(1)
    signs = np.array(list(product((-1, 1), repeat=len(weights))))
    p = (np.abs(signs@net) >= np.abs(net.sum(0))).mean(0)
    mass = np.bincount(cluster)
    totals = np.zeros((len(mass), len(modes)), dtype=np.int64)
    np.add.at(totals, cluster, diff)
    rng = np.random.default_rng(57743)
    samples = []
    for _ in range(50):
        counts = rng.multinomial(len(mass), np.full(len(mass), 1./len(mass)), size=200)
        samples.append((counts@totals)/(counts@mass)[:, None])
    interval = np.quantile(np.vstack(samples), [.025, .975], axis=0)
    methods = {}
    stop = np.array([r["arms"][REFERENCE]["stop"] for r in data])
    for j, m in enumerate(modes):
        result = [r["arms"][m] for r in data]
        change = [r["arms"][ref]["executed"] != r["arms"][m]["executed"] for r in data]
        check(all(c or delta == 0 for c, delta in zip(change, diff[:, j])), "New score without new execution")
        exposed = stop > 50-run.live.CONTROLS[m].tail if m in run.live.CONTROLS else np.zeros_like(stop, bool)
        methods[m] = dict(successes=int(values[:, j].sum()), delta=float(diff[:, j].mean()),
                          rescued=int((diff[:, j] == 1).sum()), harmed=int((diff[:, j] == -1).sum()),
                          weight_net=net[:, j].tolist(), p=float(p[j]), source_interval=interval[:, j].tolist(),
                          source_delta=float((totals[:, j]/mass).mean()), changed_vs_reference=sum(change),
                          exposed_from_direct=int(exposed.sum()), success_exposed=int(values[exposed, j].sum()),
                          changed_vs_direct=sum(v["first_change"] is not None for v in result))
    return dict(n=len(data), sources=len(mass), reference=ref, methods=methods, replanned=int((stop > 25).sum()))


@torch.inference_mode()
def report(folder: Path, group: str, selection: str, workers: int) -> dict:
    gpu = e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context
    from sklearn.preprocessing import StandardScaler

    d, heads, manifests = run.setup(group)
    frozen = run.panel.selection(folder, selection)
    check(d == frozen["design"], "Changed design")
    files = {run.filename(d, *item) for item in product(d["weights"], d["draws"], d["arms"])}
    pattern = d["split"]+"-*.json"
    check(files == {p.name for p in folder.glob(pattern)} == {p.name for p in (folder/"requests").glob("*.json")}
          and all(read(folder/"requests"/s)["requested_ns"] > frozen["created_ns"] for s in files),
          "Missing files or retrospective lock")
    hashes = {s: e1.sha256_file(folder/s) for s in sorted(files)}
    processor = evaluator.swm.policy.BasePolicy(transform={
        "pixels": evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))})
    cells, records = {}, []
    with h5py.File(run.HOME/"datasets/pusht_expert_train.h5", "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        if group == "published":
            actions = archive["action"][:]
            scaler = StandardScaler().fit(actions[~np.isnan(actions).any(1)])
        else:
            scaler = audit.scaler_from_manifest(archive, manifests)
        for w in d["weights"]:
            name = e1.checkpoint(run.HOME, "pusht", w)
            sha = e1.sha256_file(run.HOME/"checkpoints"/name)
            model = evaluator.swm.wm.utils.load_pretrained(name).requires_grad_(False).eval().to("cuda:0")
            for draw in d["draws"]:
                rows = {m: run.validate(folder, selection, d, w, draw, m) for m in d["arms"]}
                check(all(r["checkpoint"]["sha256"] == sha for r in rows.values()), "Wrong released weights")
                details, batch = replay(model, rows, heads[str(w)], archive, scaler, processor, pool)
                cells[f"{w}_{draw}"] = details
                records.extend(batch)
                print("Verified signed", group, w, draw, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(hashes == {s: e1.sha256_file(folder/s) for s in sorted(files)}, "Changed cell evidence")
    summary = {k: aggregate(records, d, k) for k in (REFERENCE, d["primary"], d["mechanism"])}
    return dict(scope=group, records=records, cells=cells, summary=summary, inputs=hashes, selection=selection,
                gpu=gpu, code=e1.sha256_file(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=run.GROUPS)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--selection", required=True)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 11))
    args = p.parse_args()
    dest = run.directory(args.group, args.pilot)
    result = report(dest, args.group, args.selection, args.workers)
    frames.save(dest/"summary.json", result, args.verify)
    print("Checked signed", args.group, len(result["records"]))
