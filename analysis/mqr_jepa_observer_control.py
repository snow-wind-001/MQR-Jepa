"""Reproduce the two Direct solves, the submitted memories and the physical suffixes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_observer_predictions as offline
from analysis import mqr_jepa_observer_reference as manual
from analysis import mqr_jepa_predictor_control as replay
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_predictor_content import contrast
from experiments import mqr_jepa_observer_control as run

fit, e1, obs, physical = run.fit, run.e1, run.obs, run.physical
OUT = run.OUT/"outcomes.json"


def verify_direct(model, processor, scale, x, goal, previous, call: dict, fields: dict) -> np.ndarray:
    """Use the independently unrolled frozen predictor and validate both projector inputs."""
    pieces = []
    trajectory = np.concatenate((fields["start"][:, None], fields["goal"][:, None], fields["path"]), 1)
    reference = dict(call, preceding=call["issued"], latent=digest(trajectory))
    frozen = fit.pf.PredictorFusion("frozen").eval().to(fit.DEVICE)
    hook = model.projector.register_forward_pre_hook(lambda _, args: pieces.append(args[0].detach().cpu().numpy()))
    try:
        issued = replay.verify_plan(model, frozen, physical.forecast.VARIANTS["frozen"],
                                    processor, scale, x, goal, previous, reference, fields["commands"])
    finally:
        hook.remove()
    check(len(pieces) == 2 and all(np.array_equal(a, fields[name])
                                  for a,name in zip(pieces, ("cls", "goal_cls"), strict=True)),
          "Wrong CLS for a measured image")
    return issued


def rederive(first: dict, second: dict, initial: np.ndarray, nominal: np.ndarray, limit: float,
             basis: dict, nets: dict, actions: dict) -> tuple[dict, dict]:
    """Use float64 algebra and two independent conversions back to physical units."""
    slots = second["slots"]
    z = manual.encode(first["first_start"], first["first_cls"], basis)
    x = manual.encode(second["start"], second["cls"], basis)
    goal = manual.encode(second["goal"], second["goal_cls"], basis)
    path = (first["first_path"].astype(float)-basis["center_z"])/basis["scale_z"]
    prefix = ((initial.astype(float)-basis["mean"])/basis["std"]).reshape(len(z), 5, 10)
    errors = dict(initial=manual.match(z, first["initial"]), known=manual.match(prefix, first["known"]))
    totals = manual.inverse(basis, x, goal, second["cls"], second["goal_cls"])
    measures = {}
    check(first["estimate"].shape == (len(z), len(obs.BRANCHES), z.shape[1])
          and first["code"].shape[:2] == (len(z), len(obs.BRANCHES)), "Missing pre-arrival estimates")
    for j, (name, branch) in enumerate(obs.BRANCHES.items()):
        mode, method = branch.mode, branch.method
        net = nets[mode]
        history = manual.roll(z, path, prefix, net, mode, method)
        raw, calibrated, memory = history
        estimated = (raw if mode == "raw_only" or method == "uncalibrated" else calibrated)[:, -1].copy()
        if method == "no_r_prediction":
            estimated[:, x.shape[1]//2:] = raw[:, -1, x.shape[1]//2:]
        errors["estimate_"+name] = manual.match(estimated, first["estimate"][:, j])
        errors["memory_"+name] = manual.match(memory[:, -1], first["code"][:, j])
        decision = manual.decide(x, goal, prefix[slots, -1], z[slots], initial[slots],
                                 net, basis, mode, method, tuple(value[slots] for value in history))
        totals[name] = decision["total"]
        a, b = np.split(np.square(first["estimate"][slots, j]-x), 2, axis=1)
        measures[name] = dict(z=a.mean(1))
        if mode != "z_only":
            measures[name]["r"] = b.mean(1)
    expected = np.stack([totals[k] for k in obs.ARMS], axis=1)
    errors["totals"] = manual.match(expected, second["totals"])
    for name in ("frozen", "bypass"):
        check(np.array_equal(actions[name]["plan"], nominal), "Direct was not restored")
    for j, name in enumerate(obs.ARMS):
        measured = actions[name]["plan"]
        checked = manual.physical(nominal, second["totals"][:, j].astype(float), basis, limit)
        check(np.array_equal(checked.astype(np.float32), measured), "Changed ramp, clip or actuator command")
        expected_plan = manual.physical(nominal, totals[name], basis, limit)
        errors["plan_"+name] = manual.match(expected_plan, measured, 2.e-4)
    return errors, measures


def actual(source: list, draw: int, pool, first: np.ndarray, second: dict, rollout: dict) -> tuple:
    """Verify all prefixes, all issued commands, terminal labels and the replan image."""
    slots = second["slots"]
    stops, won, sent = (rollout[k] for k in ("stops", "success", "sent"))
    n = len(source)
    check(stops.shape == won.shape == (n,) and won.dtype == np.bool_
          and np.issubdtype(stops.dtype, np.integer) and (stops >= 1).all() and (stops <= 50).all()
          and np.array_equal(slots, np.flatnonzero(stops > 25))
          and sent.shape == (n, 50, 2) and sent.dtype == np.float32 and np.isfinite(sent).all(),
          "Unnatural replan or termination")
    all_plans = np.zeros_like(sent)
    all_plans[:, :25] = first
    all_plans[slots, 25:] = rollout["plan"]
    all_plans[np.arange(50)[None, :] >= stops[:, None]] = 0.
    check(np.array_equal(sent, all_plans), "Issued command does not match the plan")
    work = [(a, b, draw+i, sent[i, :stops[i]], won[i]) for i,(a,b) in enumerate(source)]
    residuals, images = [], []
    for i, (hist, last, residual, image) in enumerate(pool.map(replay.play, work, chunksize=3)):
        check(np.array_equal(hist, second["prefix"][:, i]) and np.array_equal(last, rollout["final"][i])
              and (image is not None) == (stops[i] > 25), "Trajectory or termination mismatch")
        if image is not None:
            images.append(image)
        residuals.append(residual)
    return np.stack(images), np.stack(residuals)


def exposure(nominal: np.ndarray, revised: np.ndarray, desired: np.ndarray, scale: np.ndarray,
             limit: float, length: np.ndarray) -> dict:
    """Per survivor request vs. full-plan change vs. issued part under each arm's own stop."""
    check(nominal.shape == revised.shape == (len(length), 25, 2) and np.all((length >= 1) & (length <= 25))
          and desired.shape == (len(length), 2), "Invalid active trajectory")
    requested = desired.astype(float)*scale-nominal.astype(float).sum(1)
    changes = revised.astype(float)-nominal
    request = np.linalg.norm(requested, axis=1)
    applied = np.arange(25)[None, :] < length[:, None]
    clipped = np.arange(1, 26)[None, :]*request[:, None]/325. > limit
    return dict(request=request, clipped=clipped.sum(1), clipped_sent=(clipped & applied).sum(1),
                changed=np.linalg.norm(changes.sum(1), axis=1),
                sent_change=np.linalg.norm((changes*applied[..., None]).sum(1), axis=1),
                issued=length, unreached=np.linalg.norm(requested-changes.sum(1), axis=1))

def episode_rows(meta: dict, starts: list, data: dict, residuals: dict, measures: dict,
                 measured: dict, stats: dict) -> list:
    slots = measured["slots"]
    records = [dict(weight=meta["weight"], draw=meta["draw"], slot=i, source=e, start=t,
                    arms={}, prediction={}, exposure={}) for i,(e,t) in enumerate(starts)]
    for name, value in data.items():
        first, peak, rms = replay.difference(value, data["frozen"])
        ring, size, _ = replay.difference(value, data[run.PRIMARY])
        check(all(((f == 0) | ((f > 25) & (f <= 50))).all() for f in (first, ring)),
              "Action changed before the second solve")
        for i, row in enumerate(records):
            stop = int(value["stops"][i])
            row["arms"][name] = dict(success=int(value["success"][i]), stop=stop,
                issued=digest(value["sent"][i, :stop]), first=int(first[i]), peak=float(peak[i]),
                rms=float(rms[i]), first_to_primary=int(ring[i]), peak_to_primary=float(size[i]),
                final_error=residuals[name][i].tolist())
    for j, i in enumerate(slots):
        records[i]["prediction"] = {a:{k:float(v[j]) for k,v in r.items()} for a,r in measures.items()}
        records[i]["exposure"] = {a:{k:float(v[j]) for k,v in r.items()} for a,r in stats.items()}
    return records


def cell(model, processor, scale, archive, pool, key: str, meta: dict, signed: str,
         basis: dict, nets: dict) -> tuple[list, dict]:
    path = run.OUT/"cells"/(key+".json")
    check(e1.sha256_file(path) == signed, "Changed branch records")
    row, base = read(path), physical.baseline(key, meta)
    stats = np.stack([scale.mean_, scale.scale_])
    limit = float(np.sqrt((stats[1] @ stats[1])/2))
    check(row["origins"] == base["starts"] and len(row["calls"]) == 2
          and np.array_equal(row["scale"], stats) and abs(row["limit"]-limit) < 1.e-12
          and set(row["arms"]) == set(run.ARMS), "Wrong sources, limits or arms")
    limit = row["limit"]
    x, goal, private, previous = replay.reconstruct(archive, row["origins"])
    values = {k:fit.retrieve(run.CACHE/key/(k+".npz"), row["arms"][k]) for k in run.ARMS}
    prior = fit.retrieve(run.CACHE/key/"prior.npz", row["prior"])
    after = fit.retrieve(run.CACHE/key/"measurement.npz", row["second"])
    earlier = {k[6:]:v for k,v in prior.items() if k.startswith("first_")}
    first = verify_direct(model, processor, scale, x, goal, previous, row["calls"][0], earlier)
    residuals, nominal, images = {}, None, None
    slots = after["slots"]
    for name, branch in values.items():
        observed, residuals[name] = actual(private, meta["draw"], pool, first, after, branch)
        if name == "frozen":
            images = observed
            nominal = verify_direct(model, processor, scale, images, goal[slots], first[slots, -5:].copy(),
                                    row["calls"][1], after)
            physical.check_baseline(base, row, dict(**branch, slots=slots, prefix=after["prefix"]))
        else:
            check(np.array_equal(images, observed), "Different active RGB measurements")
    check(row["arms"]["frozen"] == row["arms"]["bypass"], "Unexpected disable effect")
    errors, prediction = rederive(prior, after, first, nominal, limit, basis, nets, values)
    amounts = {m:exposure(nominal, values[m]["plan"], after["totals"][:, j], basis["std"], limit,
                          values[m]["stops"][slots]-25) for j,m in enumerate(obs.ARMS)}
    return episode_rows(meta, row["origins"], values, residuals, prediction, after, amounts), errors


def summarize(rows: list) -> dict:
    """Keep early successes in all paired estimates and isolate mechanism diagnostics."""
    result = {ref:{m:replay.paired(rows, m, ref) for m in run.ARMS} for ref in ("frozen", run.PRIMARY)}
    alive = [r for r in rows if r["exposure"]]
    check(len(alive) == result["frozen"]["frozen"]["replan"] > 0, "Wrong conditional population")
    for kind in ("prediction", "exposure"):
        result[kind] = {m:{k:float(np.mean([r[kind][m][k] for r in alive]))
                           for k in values} for m, values in alive[0][kind].items()}
    order = sorted(rows, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    pairs = [(run.PRIMARY, m) for m in run.ARMS if m != run.PRIMARY]
    pairs.extend(("forecast_only", m) for m in ("raw_only", "neither", "forecast_only_uncalibrated",
                                                  "forecast_only_swap"))
    result["pairs"] = {}
    for a,b in pairs:
        d = np.array([r["arms"][a]["success"]-r["arms"][b]["success"] for r in order]).reshape(3,600)
        result["pairs"][a+"_minus_"+b] = dict(contrast=contrast(d), net=int(d.sum()),
            by_weight=d.sum(1).tolist(), rescued=int((d>0).sum()), harmed=int((d<0).sum()),
            issued_changes=sum(r["arms"][a]["issued"] != r["arms"][b]["issued"] for r in rows))
    return result


@torch.inference_mode()
def audit(verify: bool, workers: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    trained = run.study.records()
    _, _, panels = run.study.inputs()
    st = run.OUT/"receipts.json"
    digest_before, report = e1.sha256_file(st), read(st)
    table = run.frames.groups()
    expected = {k:t for k,t in table.items() if t["panel"] in physical.PANELS}
    spec = run.design(table, gpu)
    check(gpu == trained["gpu"] and set(report["cells"]) == set(expected) and len(expected) == 36
          and read(run.OUT/"design.json") == spec and 1 <= workers <= 10
          and report["design"] == e1.sha256_file(run.OUT/"design.json"), "Incomplete or changed study")
    probes = {}
    rows = {p:[] for p in physical.PANELS}
    scales = run.cached.scaling(None, table)
    _, processor = fit.tokens.preprocess()
    with h5py.File(run.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for w in TRAIN:
            basis, nets = offline.parameters(w, trained)
            model = fit.checkpoint(w, panels["weights"][str(w)])
            for key, meta in sorted(expected.items()):
                if meta["weight"] != w:
                    continue
                name = meta["panel"]
                batch, probes[key] = cell(model, processor, scales[name], archive, pool, key, meta,
                                          report["cells"][key], basis, nets)
                rows[name].extend(batch)
                print("Reconstructed observer controls", key, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    summary = {p:summarize(r) for p,r in rows.items()}
    eligible = all(panel["pairs"][run.PRIMARY+"_minus_"+ref]["net"] > 0
                   for panel in summary.values() for ref in spec["comparisons"])
    check(spec == run.design(run.frames.groups(), gpu) and e1.sha256_file(st) == digest_before, "Input drift")
    result = dict(design=report["design"], receipts=digest_before, errors=probes, summary=summary,
                  eligible=eligible, records=rows)
    run.clips.save(OUT, result, verify)
    print("Verified observer controls and active errors", len(probes), len(run.ARMS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    audit(args.verify, args.workers)
