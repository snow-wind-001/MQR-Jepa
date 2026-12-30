"""Independent forecast checks and clustered comparisons for paired physical intervention fits."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motion_twins as earlier
from analysis import mqr_jepa_twins_scores as score
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intervention_eval as run

training, OUT, CACHE, fit, sha = run.training, run.OUT, run.CACHE, run.fit, run.sha
MAIN = (*[name for name in run.METHODS if name != "ring"], "null")


def old_truth() -> tuple:
    """Require independent signed physical and visual scoring before consulting any label."""
    paths = [earlier.OUT/(k+".json") for k in ("forecasts", "scores")]
    a, b = [read(p) for p in paths]
    for path in paths:
        check(read(path.with_suffix(".verified.json")) == dict(record=sha(path)), "Incomplete visual replay")
    check(b["receipt"] == sha(paths[0]) and a["setup"] == run.paired.setup(False)
          and a["origins"] == run.paired.archive(False)[0], "Unmatched previous implementation")
    return a, b


def labels(w: int, raw: dict, panel: dict, predictions: dict, pilot: bool) -> tuple:
    """Bring in future frames and simulator states only after immutable model predictions."""
    base = training.run.checked
    if pilot:
        source = base.training(read(fit.tokens.OUT)["gpu"])
        paired = base.inputs(w, source)
        files = [base.CACHE/"physics"/str(i)/"state.npy" for i in range(0, 64, 16)]
        records = base.run.physical.training()["shards"]
        s = np.concatenate([run.clips.load(p, records[p.parent.name]["rows"]["state"])[:, :, 5::5]
                            for p in files])
        part = "fit-000"
        v = run.clips.load(run.clips.CACHE/str(w)/"original"/(part+".npy"), panel["samples"][part]["original"])
        y = score.state_axes(run.clips.load(run.clips.CACHE/"state"/(part+".npy"), raw["samples"][part]["state"]))
    else:
        prev, checks = old_truth()
        control = prev["weights"][str(w)]
        paired = fit.retrieve(earlier.CACHE/f"forecast-{w}.npz", control)
        archive = run.paired.archive(False)[2]
        s = np.concatenate([run.clips.load(earlier.CACHE/"physics"/i/"state.npy",
                            archive["shards"][i]["state"])[:, :, 5::5]
                            for i in sorted(archive["shards"], key=int)])
        v = fit.features(w, "probe", panel, raw)["original"].numpy()
        y = earlier.prior.target("probe", raw)
    check(len(s) == (64 if pilot else 372) and s.shape[1:] == (4, 5, 7),
          "Incomplete four-branch state labels")
    for k in ("start", "commands", "frozen"):
        check(np.array_equal(predictions[k], paired[k][:len(s)]), "Changed nominal trajectory: "+k)
    probe = score.StateProbe.fit(v, y)
    target = score.state_target(s, probe)
    if not pilot:
        check(digest(probe.coefficients) == checks["weights"][str(w)]["probe"]
              and digest(target) == checks["weights"][str(w)]["labels"], "Different state probe")
    truth = paired["truth"][:len(s), :, 1:]
    check(truth.shape == predictions["frozen"].shape and np.isfinite(truth).all(),
          "Invalid visual target")
    return truth, target, probe


@torch.no_grad()
def rebuild(w: int, model, submitted: dict, training_book: dict) -> dict:
    z, u, p = [submitted[k] for k in ("start", "commands", "frozen")]
    check(np.array_equal(training.run.checked.rebuild(model, z, u), p), "Different nominal predictor")
    run.validate({k: submitted[k] for k in run.METHODS})
    x, path, a = [torch.as_tensor(v).double().flatten(0, 1) for v in (z, p, u)]
    errors = {}
    for name in run.METHODS[1:]:
        if name == "scale":
            beta = path.new_tensor(training_book["weights"][str(w)]["beta"])
            expected = x[:, None] + beta[None, :, None] * (path - x[:, None])
        else:
            key, mode = run.variant(name)
            info = training_book["weights"][str(w)]["methods"][key]["weights"]["512"]
            data = fit.retrieve(training.run.folder(w, key)/"state-512.npz", info)
            parameters = {k: torch.as_tensor(v).double() for k, v in data.items()}
            kind = training.run.RECIPES[key][0]
            expected, _ = training.independent.predict(x, path, a, parameters, kind, mode)
        err = float(abs(expected.numpy().reshape(p.shape) - submitted[name]).max())
        check(err < 1.e-4, "Independent reconstruction failed for " + name)
        errors[name] = err
    return errors


def metrics(z: np.ndarray, y: np.ndarray, states: np.ndarray, probe) -> tuple:
    """Errors for unaltered own trajectories and the full balanced physical panel."""
    report, fields = score.panel(z, y, states, probe)
    d = np.square(y.astype(float)-z.astype(float)).mean(-1)
    for label, values in (("ordinary", d[:, 0]), ("all", d.mean(1))):
        fields[label] = dict(mse=values)
        report[label] = values.mean(0).tolist()
    return report, fields


def comparisons(rows: dict) -> dict:
    """Resample all commands in a pair jointly. Three training replicas remain three."""
    def last(method, field, metric="mse"):
        return np.stack([rows[str(w)][method][field][metric][:, -1] for w in TRAIN])

    n = last("ring", "latent").shape[1]
    selects = score.samples(n//2)
    small = 2*(last("ring", "object", "energy")+last("ring", "yaw", "energy")) <= 1.e-12
    check(np.all(small == small[0]), "Different physics masks")
    summary = dict(sources=n, pairs=n//2, near_zero_object=int(small[0].sum()), ring_minus={}, training={})
    for k in (*MAIN, "image"):
        report = summary["ring_minus"][k] = {}
        for field in ("latent", *score.GROUPS, "ordinary", "all"):
            d = last("ring", field) - last(k, field)
            if field in ("ordinary", "all"):
                report[field] = score.paired(d, np.zeros_like(d), selects)
            else:
                energy = last("ring", field, "energy")
                check(np.array_equal(energy, last(k, field, "energy")), "Changed truth")
                report[field] = score.paired(d, energy, selects)
                report[field]["contribution"] = [float((d*mask).mean()) for mask in (small, ~small)]
    for field in ("latent", "ordinary", "all"):
        base = last("ring", "latent", "energy") if field == "latent" else np.zeros_like(small, float)
        effects = summary["training"][field] = {}
        diff = []
        for k in ("ring", "gru"):
            weight = last(k, field)-last("uniform_"+k, field)
            extra = last("uniform_"+k, field)-last("own_"+k, field)
            effects[k] = dict(upweight=score.paired(weight, base, selects),
                              extra=score.paired(extra, base, selects))
            diff.append(weight)
        effects["interaction"] = score.paired(diff[0]-diff[1], base, selects)
    return summary


def audit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    config = run.design(gpu)
    inventory = read(fit.tokens.OUT)
    raw = run.paired.physics.run.manifests()[1]
    fitted = training.verified(gpu)
    output = dict(weights={})
    if not args.pilot:
        source = OUT/"forecasts.json"
        book = read(source)
        output["forecasts"] = sha(source)
        check(book["design"] == config == read(OUT/"design.json") and set(book["weights"]) == set(map(str, TRAIN))
              and read(OUT/"forecasts.verified.json") == dict(record=sha(source)), "Unconfirmed forecasts")
        output["labels"] = sha(earlier.OUT/"scores.json")
    all_rows = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if args.pilot else TRAIN:
            name = str(w)
            panel = inventory["weights"][name]
            model = fit.checkpoint(w, panel)
            before = fit.hashes(model)
            if args.pilot:
                z, u = run.predictors(w, panel, True)
                values = dict(start=z, commands=u, **run.forecasts(model, w, fitted, z, u))
            else:
                values = fit.retrieve(CACHE/f"output-{w}.npz", book["weights"][name])
            errors = rebuild(w, model, values, fitted)
            check(before == fit.hashes(model), "Changed encoder")
            del model
            torch.cuda.empty_cache()
            truth, states, probe = labels(w, raw, panel, values, args.pilot)
            items = {k: values[k] for k in run.METHODS}
            items.update(null=np.zeros_like(truth), image=truth)
            base = output["weights"][name] = dict(checks=errors, probe=digest(probe.coefficients),
                                                  summary={}, arrays={})
            results = all_rows[name] = {}
            for k, y in items.items():
                report, fields = metrics(truth, y, states, probe)
                base["summary"][k] = report
                results[k] = fields
                if not args.pilot:
                    rows = {f"{key}_{stat}": v for key, parts in fields.items() for stat, v in parts.items()}
                    base["arrays"][k] = fit.retain(CACHE/"rows"/f"{w}-{k}.npz", rows, args.verify)
            check(np.array_equal(results["null"]["latent"]["energy"], results["null"]["latent"]["mse"])
                  and not results["image"]["latent"]["mse"].any(), "Invalid calibration metrics")
            print("Rebuilt calibrated responses", w, len(items), flush=True)
    if not args.pilot:
        output["comparisons"] = comparisons(all_rows)
        check(config == run.design(gpu) and output["forecasts"] == sha(source)
              and output["labels"] == sha(earlier.OUT/"scores.json"), "Calibration sources changed")
        path = OUT/"scores.json"
        run.clips.save(path, output, args.verify)
        if args.verify:
            run.clips.save(OUT/"scores.verified.json", dict(record=sha(path)), False)
    print("Verified paired calibration scores", len(all_rows), flush=True)


if __name__ == "__main__":
    audit(run.run.options(__doc__))
