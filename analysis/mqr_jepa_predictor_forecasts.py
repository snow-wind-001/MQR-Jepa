"""Score committed PushT forecasts. Simulator targets first enter at this step."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_content as metric
from analysis.mqr_jepa_intact_audit import TRAIN, check, read, digest
from experiments import mqr_jepa_predictor_forecasts as run

clips, fit = run.clips, run.fit
OUTPUT = clips.OUT/"content.json"


def target(split: str, raw: dict) -> np.ndarray:
    check(split in ("probe", "evaluation"), "Never fit the model on state")
    parts = [clips.load(clips.CACHE/"state"/(key+".npy"), raw["samples"][key]["state"])
             for key, _ in clips.batches() if key.startswith(split+"-")]
    return metric.state_axes(np.concatenate(parts))


def features(weight: int, panel: dict, part: str) -> tuple[np.ndarray, np.ndarray]:
    def get(k):
        return np.concatenate([clips.load(clips.CACHE/str(weight)/k/(key+".npy"), panel["samples"][key][k])
                               for key, _ in clips.batches() if key.startswith(part+"-")]).astype(np.float64)
    return get("cls"), get("original")


def adapted(weight: int, name: str, x: np.ndarray, old: np.ndarray) -> np.ndarray:
    spec = run.VARIANTS[name]
    if not spec.projector or spec.trained not in fit.RECIPES or not fit.RECIPES[spec.trained].projector:
        return old
    info = read(clips.OUT/"fit"/f"{weight}-{spec.trained}.json")
    state = fit.retrieve(fit.CACHE/f"{weight}-{spec.trained}.npz", info["final"])
    return old+(x@state["projection.down.weight"].T)@state["projection.up.weight"].T


def readback(weight: int, name: str, records: dict) -> dict:
    arrays = fit.retrieve(run.CACHE/f"{weight}-{name}.npz", records[name])
    check(all(np.isfinite(v).all() for v in arrays.values()), "Non-finite forecast")
    return {k: x.astype(np.float64) for k, x in arrays.items()}


def content(estimate: np.ndarray, probe, y: np.ndarray) -> dict:
    return {k: np.asarray(v) for k, v in probe.error(estimate, y).items()}


def compact(per_time: dict) -> dict:
    return {k: dict(mean=float(x.mean()), times=x.mean(0).tolist(), early=float(x[:, :4].mean()))
            for k, x in per_time.items()}


def evaluate(weight: int, records: dict, panel: dict, calib: np.ndarray,
             test: np.ndarray, verify: bool) -> tuple[dict, dict]:
    x0, z0 = features(weight, panel, "probe")
    x, z = features(weight, panel, "evaluation")
    fixed = metric.StateProbe.fit(z0, calib)
    teacher = readback(weight, "frozen", records)
    check(np.array_equal(teacher["projected"], z), "Original coordinates changed")
    table, spectra, raw = {}, {}, {}
    old = z[:, 1:]
    scores = test[:, 1:]
    truth = content(old, fixed, scores)
    self_retrieval = metric.retrieval(old, old)
    diagnostics = dict(content=compact(truth), actual=metric.spectrum(z),
                       true_motion=metric.spectrum(np.diff(z, axis=1)), cls=metric.spectrum(x),
                       time_ceiling=float(self_retrieval[0].mean()), source_ceiling=float(self_retrieval[1].mean()),
                       fixed_probe=digest(fixed.coefficients))
    for name in run.VARIANTS:
        stored = readback(weight, name, records)
        forecast = stored["roll"]
        data = metric.row_metrics(z[:, 0], forecast, old)
        for k, losses in content(forecast, fixed, scores).items():
            data["fixed_"+k] = losses
        spectra[name] = dict(predicted=metric.spectrum(forecast),
                             predicted_motion=metric.spectrum(np.diff(np.concatenate((z[:, :1], forecast), 1), axis=1)))
        meta = {}
        if "projected" in stored:
            active = stored["projected"]
            reference = adapted(weight, name, x, z)
            error = float(np.abs(active-reference).max())
            check(error < 1.e-5, "Incorrect projection implementation")
            moving_probe = metric.StateProbe.fit(adapted(weight, name, x0, z0), calib)
            for k, loss in content(forecast, moving_probe, scores).items():
                data["own_"+k] = loss
            for k, loss in content(active[:, 1:], moving_probe, scores).items():
                data["image_"+k] = loss
            spectra[name]["projected"] = metric.spectrum(active)
            changed = np.abs(teacher["issued"]-stored["issued"])
            data.update(moving_mse=np.square(forecast-active[:, 1:]).mean(2),
                        actor=np.square(stored["actor"]-teacher["response"]).mean(2),
                        local_actor=np.square(stored["actor"]-stored["response"]).mean(2),
                        changed_action=np.square(changed).mean(2),
                        changed_prediction=np.square(stored["plan"]-teacher["plan"]).mean(2))
            meta = dict(first_command_changes=int(np.any(changed[:, 0] > 0., axis=1).sum()),
                        any_command_changes=int(np.any(changed > 0., axis=(1, 2)).sum()),
                        projection_error=error, probe=digest(moving_probe.coefficients))
        for key, values in data.items():
            check(values.ndim == 2 and values.shape[0] == len(z) and np.isfinite(values).all(),
                  "Wrong sample denominator")
            raw[name+"__"+key] = values
        table[name] = dict(metadata=meta, metrics=compact(data))
    filename = run.CACHE/f"{weight}-scores.npz"
    record = fit.retain(filename, raw, verify)
    return dict(arms=table, rows=record, reference=diagnostics, spectra=spectra), raw


def compare(samples: dict, name: str, control: str) -> dict:
    """Model minus comparator, matched over each source and all training weights."""
    result = {}
    for field in ("mse", "temporal", "across", "actor", "cosine", "fixed_object", "fixed_yaw"):
        key, base = name+"__"+field, control+"__"+field
        if not all(base in group and key in group for group in samples.values()):
            continue
        delta = np.stack([samples[w][key].astype(float)-samples[w][base] for w in TRAIN])
        result[field] = metric.contrast(delta.mean(2))
        if field == "mse":
            for k in (1, 3, 5, 7):
                result["mse"+str(k)] = metric.contrast(delta[:, :, k-1])
            result["control_prefix"] = metric.contrast(delta[:, :, :4].mean(2))
    return result


def audit(verify: bool) -> None:
    receipts, raw, design = run.training()
    predictions = read(run.OUT)
    check(predictions["code"] == run.versions()
          and predictions["settings"] == {k: asdict(v) for k, v in run.VARIANTS.items()}
          and predictions["sources"] == design["windows"][4480:]
          and set(predictions["panels"]) == set(map(str, TRAIN))
          and all(set(m) == set(run.VARIANTS) for m in predictions["panels"].values()),
          "Complete and seal forecasts before state-based scoring")
    calib, test = target("probe", raw), target("evaluation", raw)
    weights, arrays = {}, {}
    for weight in TRAIN:
        group = str(weight)
        weights[group], arrays[weight] = evaluate(weight, predictions["panels"][group],
                                                 receipts["weights"][group], calib, test, verify)
        print("Checked predictor content", weight, flush=True)
    primary = "multi_ring"
    pairs = [(primary, name) for name in run.VARIANTS if name != primary and
             (name.startswith("multi_") or name in ("frozen", "single_ring", "shrink"))]
    pairs.extend((k, "frozen") for k in fit.RECIPES if k != primary)
    pairs.extend((k, k.removesuffix("_reg")+"_plain") for k in fit.RECIPES if k.endswith("_reg"))
    contrasts = {f"{a}_minus_{b}": compare(arrays, a, b) for a, b in pairs}
    files = (Path(__file__), Path(metric.__file__), run.OUT)
    result = dict(weights=weights, contrasts=contrasts, labels=[digest(calib), digest(test)],
                  inputs={str(p.relative_to(ROOT)): run.e1.sha256_file(p) for p in files})
    clips.save(OUTPUT, result, verify)
    print("Verified predictor content", len(contrasts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
