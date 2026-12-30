"""Causal replay of online PushT, including independent time projections and physical actions."""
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
from analysis import mqr_jepa_arrival_live as visual
from analysis import mqr_jepa_temporal_planes as geometry
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from experiments import mqr_jepa_stream_live as run

NAMES = tuple(run.VARIANTS.values())


def check_prior(available: dict, stats: dict) -> tuple[dict, float]:
    """Before opening any row of this batch, solve the independent previous equations."""
    worst, heads = 0., {}
    check(set(available) == set(NAMES), "Missing readout")
    for name in NAMES:
        entry = available[name]
        if name not in stats:
            check(entry == dict(rows=0, head=None, head_sha256=None, statistic_bytes=0, statistics=[]),
                  "Unexpected history at cold start")
            heads[name] = None
            continue
        gram, rhs, number = stats[name]
        active = gram.diagonal() > 0.
        penalized = gram+np.diag(.01*gram.diagonal())
        w = np.zeros_like(rhs)
        if active.any():
            w[active] = np.linalg.solve(penalized[np.ix_(active, active)], rhs[active])
        old = np.array(entry["head"])
        check(digest(old) == entry["head_sha256"] and entry["rows"] == number and
              entry["statistic_bytes"] == gram.nbytes+rhs.nbytes and len(entry["statistics"]) == 2,
              "Wrong chronological readout")
        worst = max(worst, float(np.abs(w-old).max()))
        heads[name] = w
    check(worst < 1.e-8, "Past-only head does not reproduce the active head")
    check(available["random_sign"]["statistics"][:1] == available["adaptive"]["statistics"][:1],
          "Unexpected signed Gram")
    return heads, worst


def subspace(x, a, scale):
    p = geometry.options(x, a, scale)
    ids = np.arange(len(x))
    ranks = np.rint(np.trace(p["adaptive"], axis1=1, axis2=2)).astype(int)
    joint = np.concatenate((x/np.sqrt(x.shape[2]), a/(5*np.sqrt(2.)*scale)), axis=2)
    for family in ("swap", "endpoint"):
        h = geometry.extend(np.zeros_like(p["full"]), geometry.first(joint, family))
        candidates = [h]
        for _ in range(2):
            rem = a-h@a
            pivot = (rem*rem).sum(1).argmax(1)
            v = rem[ids, :, pivot]/np.maximum(np.sqrt((a*a).sum((1, 2)))[:, None], 1.e-30)
            h = geometry.extend(h, v)
            candidates.append(h)
        p[family+"_matched"] = np.stack(candidates)[ranks-1, ids]
    return p


def update(evidence: list, stats: dict, scale: np.ndarray, heads: dict, number: int, logged: dict) -> dict:
    """P is an orthogonal time projector. X^T P X and X^T P A avoid basis/sign convention issues."""
    z, _, path, raw, _ = evidence[0]
    commands = inverse_transform(raw, scale).astype(float)
    x = np.diff(np.concatenate((z[:, None], path), 1).astype(float), axis=1)
    a = commands.reshape(len(x), 5, 5, 2).sum(2)
    if len(evidence) == 2:
        live = evidence[1][-1]
        observed = evidence[1][0].astype(float)-z[live]
        target = commands[live].sum(1)
    else:
        observed, target = np.empty((0, z.shape[1])), np.empty((0, 2))
    p = subspace(x, a, np.sqrt(np.square(scale[1]).mean()))
    generator = torch.Generator(device="cpu").manual_seed(71171+number)
    signs = 1-2*(torch.randperm(len(z), generator=generator).numpy() % 2)
    errors = {}
    check(set(logged["arms"]) == set(NAMES) and
          np.isclose(np.square(x).sum(), logged["visual_energy"], rtol=1.e-10) and
          np.isclose(np.square(a).sum(), logged["command_energy"], rtol=1.e-10), "Observation mismatch")
    for name in NAMES:
        predicted = np.zeros_like(target) if heads[name] is None else observed@heads[name]
        errors[name] = float(np.square(predicted-target).sum())
        state = logged["arms"][name]
        if name == "first" and number:
            check(state == dict(imagined=0, measured=0, count=stats[name][2]), "Unfrozen first head")
            continue
        g = np.zeros((x.shape[-1], x.shape[-1]))
        b = np.zeros((x.shape[-1], 2))
        rows = 0
        if name != "measured":
            q = p.get(name, p["adaptive"])
            rank = np.rint(np.trace(q, axis1=1, axis2=2)).astype(int)
            fx = (q@x).reshape(-1, x.shape[2])
            ta = ((q@a)*signs[:, None, None] if name == "random_sign" else q@a).reshape(-1, 2)
            g, b = fx.T@fx, fx.T@ta
            rows = int(rank.sum())
            check(rank.tolist() == state["rank"] and np.isclose(np.square(fx).sum(), state["visual_energy"],
                  rtol=1.e-9) and np.isclose(np.square(ta).sum(), state["command_energy"], rtol=1.e-9),
                  "Unmatched retained evidence")
        check(rows == state["imagined"] and state["measured"] == (0 if name == "imagined" else len(target)),
              "Incorrect sample counts")
        if name != "imagined":
            g += observed.T@observed
            b += observed.T@target
            rows += len(target)
        if name in stats and name != "recent":
            g0, b0, count = stats[name]
            g, b, rows = g+g0, b+b0, rows+count
        check(rows == state["count"], "Effective observation mismatch")
        if rows:
            stats[name] = (g, b, rows)
    return dict(live=len(target), energy=float(np.square(target).sum()), errors=errors)


def revision(row, current, stats, weight) -> dict:
    z, goal, _, cmd, idx = current
    log = row["trace"]["plans"][1]
    nominal = visual.unpack_array(log["nominal"])
    altered = visual.unpack_array(log["adjusted"])
    call = row["trace"]["solver_calls"][1]
    check(np.array_equal(nominal, cmd) and digest(altered) == call["plan_sha256"]
          and [digest(a) for a in altered] == call["per_slot_sha256"], "Executed action encoding changed")
    base, actual = (inverse_transform(x, stats) for x in (nominal, altered))
    expected = base.astype(float)
    sigma = np.sqrt(np.square(stats[1]).mean())
    if weight is not None:
        delta = (goal.astype(float)-z)@weight-expected.sum(1)
        expected[:, -15:] += (delta/np.maximum(15., np.linalg.norm(delta, axis=1, keepdims=True)/sigma))[:, None]
    else:
        check(np.array_equal(nominal, altered), "Changed cold commands")
    diff = float(np.abs(expected-actual).max())
    check(diff < 1.e-5 and np.array_equal(base[:, :10], actual[:, :10])
          and np.linalg.norm(actual.astype(float)-base, axis=2).max() < sigma+1.e-6, "Unexplained revision")
    sent = executed(row)
    for i, slot in enumerate(idx):
        stop = row["trace"]["live_steps"][slot]
        check(np.array_equal(sent[25:stop, slot], actual[i, :stop-25]), "Different applied action")
    return dict(command_error=diff, changed=(altered != nominal).any((1, 2)).sum().item())


def replay(model, rows: dict, heads: dict, archive, scaler, processor, pool) -> tuple:
    images, paths, starts, goals = visual.reconstruct(rows, archive, pool)
    base = rows["direct"]
    trace = base["trace"]
    scale = np.stack([scaler.mean_, scaler.scale_])
    initial = enc.starting_actions(base, archive)
    sent = executed(base)
    check(digest(scale) == trace["action_statistics_sha256"], "Wrong action statistics")
    evidence, detail = [], {}
    for j, call in enumerate(trace["solver_calls"]):
        idx = call["slots"]
        previous = initial if not j else sent[20:25, idx].transpose(1, 0, 2).copy()
        prior = scaler.transform(previous.reshape(-1, 2)).reshape(len(idx), 10)
        rgb = starts if not j else np.stack(images["direct"])
        if j:
            check(all(np.array_equal(np.stack(x), rgb) for x in images.values()), "Wrong t25 image")
        inputs = visual.probe(model, processor, rgb, goals[idx], prior, call)
        cmd, path, _ = visual.solve(model, inputs, None, None, None, {}, j)
        z, goal = [v.cpu().numpy() for v in inputs[:2]]
        full = np.concatenate((z[:, None], goal[:, None], path), axis=1)
        check(np.array_equal(full, visual.unpack_array(rows["identity"]["trace"]["identity_latents"][j]))
              and digest(cmd) == call["plan_sha256"] and [digest(v) for v in cmd] == call["per_slot_sha256"],
              "Original Direct path changed")
        raw = inverse_transform(cmd, scale)
        for i, slot in enumerate(idx):
            n = min(25, trace["live_steps"][slot]-25*j)
            check(np.array_equal(raw[i, :n], sent[25*j:25*j+n, slot]), "Original delivery mismatch")
        evidence.append((z, goal, path, cmd, idx))
        for m, name in run.VARIANTS.items():
            check(digest(full) == rows[m]["trace"]["plans"][j]["visual_sha256"], "Another imagined plan")
            if j:
                detail[m] = revision(rows[m], evidence[j], scale, heads[name])
    records = []
    for i, (source, start) in enumerate(base["starts"]):
        item = dict(slot=i, source=source, start=start, draw=base["eval_seed"], weight=base["train_seed"], arms={})
        for m, row in rows.items():
            item["arms"][m] = dict(stop=row["trace"]["live_steps"][i], success=int(row["episode_successes"][i]))
        records.append(item)
    for m, row in rows.items():
        actual = executed(row)
        for i, record in enumerate(records):
            a = record["arms"][m]
            last = min(a["stop"], trace["live_steps"][i])
            changed = np.flatnonzero((actual[:last, i] != sent[:last, i]).any(1))
            a.update(executed=digest(actual[:a["stop"], i]), first_change=int(changed[0])+1 if len(changed) else None)
            check(not len(changed) or changed[0] >= 35, "Premature action")
    return dict(paths=paths, revisions=detail), records, evidence, scale


def scores(records: list, design: dict, ref: str) -> dict:
    """Cluster by origin, conditional on the realized sequence of fitted controllers."""
    data = sorted(records, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    size = design["n"]*len(design["draws"])
    weights, modes = design["weights"], design["arms"]
    check(len(data) == len(weights)*size and
          len({(r["weight"], r["draw"], r["slot"]) for r in data}) == len(data), "Missing paired records")
    starts = [(r["source"], r["start"]) for r in data]
    check(starts == starts[:size]*len(weights), "Unpaired weight starts")
    idx, cluster = np.unique([r["source"] for r in data], return_inverse=True)
    check(len(idx) == design["origins"], "Different origin count")
    y = np.array([[r["arms"][k]["success"] for k in modes] for r in data])
    diff = y-y[:, [modes.index(ref)]]
    net = diff.reshape(len(weights), size, len(modes)).sum(1)
    values = np.zeros((len(idx), len(modes)), dtype=int)
    np.add.at(values, cluster, diff)
    mass = np.bincount(cluster)
    signs = np.array(list(product((-1, 1), repeat=len(weights))))
    p = (np.abs(signs@net) >= np.abs(net.sum(0))).mean(0)
    rng = np.random.default_rng(37717)
    samples = []
    for _ in range(50):
        count = rng.multinomial(len(mass), np.full(len(mass), 1./len(mass)), size=200)
        samples.append((count@values)/(count@mass)[:, None])
    ci = np.quantile(np.vstack(samples), [.025, .975], axis=0)
    summary = {}
    for j, m in enumerate(modes):
        different = np.array([r["arms"][m]["executed"] != r["arms"][ref]["executed"] for r in data])
        check(not ((diff[:, j] != 0) & ~different).any(), "New outcome with identical commands")
        summary[m] = dict(successes=int(y[:, j].sum()), delta=float(diff[:, j].mean()), p=float(p[j]),
                          rescued=int((diff[:, j] == 1).sum()), harmed=int((diff[:, j] == -1).sum()),
                          source_interval=ci[:, j].tolist(), weight_net=net[:, j].tolist(),
                          by_batch=diff[:, j].reshape(len(weights), -1, design["n"]).sum((0, 2)).tolist(),
                          changed_vs_reference=int(different.sum()),
                          changed_vs_direct=sum(r["arms"][m]["first_change"] is not None for r in data))
    return dict(n=len(data), origins=len(idx), reference=ref, methods=summary,
                replanned=sum(r["arms"]["direct"]["stop"] > 25 for r in data),
                exposed=sum(r["arms"]["direct"]["stop"] > 35 for r in data))


@torch.inference_mode()
def report(folder: Path, selection: str, pilot: bool, workers: int) -> dict:
    gpu = e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    d, manifests = run.setup(pilot)
    frozen = run.panel.selection(folder, selection)
    check(d == frozen["design"], "Changed comparison")
    files = {run.signed.filename(d, *item) for item in product(d["weights"], d["draws"], d["arms"])}
    check(files == {f.name for f in folder.glob("dev-*.json")} ==
          {f.name for f in (folder/"requests").glob("*.json")} and
          all(read(folder/"requests"/s)["requested_ns"] > frozen["created_ns"] for s in files),
          "Partial or late registration")
    hashes = {k: e1.sha256_file(folder/k) for k in sorted(files)}
    processor = evaluator.swm.policy.BasePolicy(transform={
        "pixels": evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))})
    cells, records = {}, []
    with h5py.File(run.HOME/"datasets/pusht_expert_train.h5", "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scaler = visual.scaler_from_manifest(archive, manifests)
        for w in d["weights"]:
            name = e1.checkpoint(run.HOME, "pusht", w)
            sha = e1.sha256_file(run.HOME/"checkpoints"/name)
            model = evaluator.swm.wm.utils.load_pretrained(name).requires_grad_(False).eval().to("cuda:0")
            statistics, previous, last = {}, None, frozen["created_ns"]
            byte_replay = run.live.OnlineReadouts()
            for number, draw in enumerate(d["draws"]):
                begin, end = [folder/"learning"/f"s{w}-e{draw}-{tag}.json" for tag in ("before", "after")]
                before = read(begin)
                content = before["content"]
                check(content["batch"] == number and content["selection"] == selection and
                      content["previous"] == previous and before["time_ns"] > last, "Disordered readout")
                heads, worst = check_prior(content["records"], statistics)
                _, exact = run.snapshot(byte_replay, number)
                check(content["records"] == exact, "Online statistics did not reproduce byte-for-byte")
                prior = e1.sha256_file(begin)
                rows = {m: run.validate(folder, selection, d, w, draw, m, prior) for m in d["arms"]}
                check(all(r["checkpoint"]["sha256"] == sha and r["rollout_started_ns"] > before["time_ns"]
                          for r in rows.values()), "Late head or different weights")
                detail, trials, evidence, scale = replay(model, rows, heads, archive, scaler, processor, pool)
                after = read(end)
                info = after["content"]
                check(info["before"] == prior and info["inputs"] == {
                    m: hashes[run.signed.filename(d, w, draw, m)] for m in rows} and
                    all(v["rollout_finished_ns"] < after["time_ns"] for v in rows.values()), "Early update")
                progress = update(evidence, statistics, scale, heads, number, info["rows"])
                verified = run.extract(rows["identity"], scale)
                check(byte_replay.complete(number, verified) == info["rows"], "Different learning rows")
                previous, last = e1.sha256_file(end), after["time_ns"]
                cells[f"{w}_{draw}"] = dict(before=prior, after=previous, max_head_error=worst,
                                             batch=number, **detail, **progress)
                records.extend(trials)
                print("Verified stream", w, number, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(hashes == {s: e1.sha256_file(folder/s) for s in sorted(files)}, "Changed live evidence")
    summary = {k: scores(records, d, k) for k in ("direct", d["primary"], d["mechanism"],
               "past_two", "past_full", "past_swap_matched", "past_first", "past_action_two")}
    metrics = {}
    for label, start in (("all", 0), ("warm", 1)):
        group = [c for c in cells.values() if c["batch"] >= start]
        energy = sum(c["energy"] for c in group)
        metrics[label] = {k: sum(c["errors"][k] for c in group)/energy if energy else None for k in NAMES}
    return dict(scope="pilot" if pilot else "new_sources_past_only", records=records, cells=cells,
                summary=summary, relative_error=metrics, inputs=hashes, selection=selection, gpu=gpu,
                code=e1.sha256_file(Path(__file__)))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--pilot", type=Path)
    arg.add_argument("--selection", required=True)
    arg.add_argument("--verify", action="store_true")
    arg.add_argument("--workers", type=int, default=4, choices=range(1, 11))
    args = arg.parse_args()
    dest = run.directory(args.pilot)
    result = report(dest, args.selection, args.pilot is not None, args.workers)
    frames.save(dest/"summary.json", result, args.verify)
    print("Checked stream live", len(result["records"]))
