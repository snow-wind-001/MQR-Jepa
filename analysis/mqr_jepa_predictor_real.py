"""Check the simulated predictor's transfer to UR5 videos at the episode level."""
from __future__ import annotations

import argparse
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_predictor_content import spectrum
from experiments import mqr_jepa_predictor_real as run
from mqr.jepa import conditional_readout as ridge

e1, fit, prior = run.e1, run.fit, run.prior
OUT = run.BASE/"scores.json"
IDX = [0, 2, 4]
FITS = ("image_command", *run.ARMS)
PREVIOUS = {"test.json": "97f95f357745e0ab5813a1722de16b4c6cf0ae16a0a1dc75f02c39a743604f27",
            "signed_results.json": "98f5e1b078774640caf4a85e02eaeaadb0c358fb2dfd3959228390566b1be705"}


def inventory() -> tuple[dict, dict]:
    """Require fixed model identities and the complete submissions before using held labels."""
    run.simulated.training()
    submitted = read(run.OUT)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    check(read(run.BASE/"design.json") == run.design(gpu)
          and submitted["design"] == e1.sha256_file(run.BASE/"design.json")
          and set(submitted["panels"]) == {f"{v}-s{w}" for v in run.VIEWS for w in TRAIN}
          and all(e1.sha256_file(run.signed.BASE/k) == sig for k, sig in PREVIOUS.items()),
          "Changed source or incomplete submissions")
    sources = run.signed.reference_data()
    for label, rows in submitted["panels"].items():
        check(set(rows) == set(run.SPLITS), "Partial domain panel")
        for split, row in rows.items():
            path = run.real.DEFAULT_DIR/f"{split}-{label}.json"
            names = {f"{k}__{m}" for k in run.regimes(sources[split]) for m in run.PLANS}
            check(e1.sha256_file(path) == row["source"]
                  and set(row["arrays"]) == names.union(run.FORECASTS), "Incomplete UR5 submission")
    return sources, submitted["panels"]


def inputs(name: str, d: dict, predictions: dict) -> np.ndarray:
    """No target or post-command state. Cumulative controls are cut at each horizon."""
    p = None if name == "image_command" else predictions[name][:, IDX]
    return ridge.design(d["z"][:, 5], d["raw"][:, 25:50], p)


def refit(x: np.ndarray, y: np.ndarray, test: np.ndarray) -> np.ndarray:
    """A separate whole-prefix fit, using the prior study's solver."""
    return np.stack([prior.adapters.paired_regression(x[:, k], y[:, k], test[:, k])
                     for k in range(3)], 1)


def learn(name: str, d: dict, predictions: dict) -> tuple[ridge.SequentialRidge, dict]:
    head = ridge.SequentialRidge()
    x = inputs(name, d, predictions)
    y = d["z"][:, prior.TARGET].astype(float)
    errors, maximum = [], 0.
    for j, indices in enumerate(prior.adapters.groups(d["starts"][:, 0])):
        lo = indices[0]
        check(head.count == lo and np.array_equal(indices, np.arange(lo, lo+len(indices))),
              "Support group is not chronological")
        estimated = head.submit(j, x[indices], d["z"][indices, 5])
        if j:
            also = refit(x[:lo], y[:lo], x[indices])
            maximum = max(maximum, float(np.abs(also-estimated).max()))
        errors.append(dict(batch=j, old=head.count, rows=len(indices), prediction=digest(estimated),
                           mse=np.square(estimated-y[indices]).mean((0, 2)).tolist()))
        head.learn(j, y[indices])
    nbytes = head.nbytes()
    head.freeze()
    check(head.count == 558 and head.batches == 20 and maximum < 1.e-7,
          "Different or mistimed calibration")
    return head, dict(online=nbytes, frozen=head.nbytes(), updates=errors, maximum=maximum,
                      arrays=[digest(a) for a in (head.center, head.mean, head.weight)])


def forecasts(d: dict, submitted: dict, support: dict, train: dict, models: dict) -> tuple[dict, float]:
    out = {k: submitted[k][:, IDX].astype(float) for k in run.FORECASTS}
    out["hold"] = np.broadcast_to(d["z"][:, 5:6].astype(float), out["frozen"].shape)
    out["mean"] = np.broadcast_to(support["z"][:, 5].astype(float).mean(0), out["frozen"].shape)
    maximum = 0.
    for name, model in models.items():
        x = inputs(name, d, submitted)
        q = out["fit_"+name] = model.predict(x)
        also = refit(inputs(name, support, train), support["z"][:, prior.TARGET].astype(float), x)
        maximum = max(maximum, float(np.abs(also-q).max()))
    # Reuse the fitted positive model, but make the command regressor see the
    # very same intervention as the neural model (including the original split).
    shuffled = run.negative_indices(d["starts"])
    for k in ("frozen", run.PRIMARY):
        for intervention in run.NEGATIVES:
            altered = k+"_"+intervention
            u = d["raw"][shuffled, 25:50] if intervention == "wrong" else np.zeros_like(d["raw"][:, 25:50])
            features = ridge.design(d["z"][:, 5], u, out[altered])
            out["fit_"+altered] = models[k].predict(features)
    check(maximum < 1.e-7 and np.array_equal(out["off"], out["frozen"])
          and np.array_equal(out["fit_off"], out["fit_frozen"]), "Changed calibrated output")
    return out, maximum


def visual(d: dict, predictions: dict, mask: np.ndarray) -> dict:
    ids = d["starts"][mask, 0]
    z = d["z"][mask].astype(float)
    target = z[:, prior.TARGET]
    results = {}
    for k, v in predictions.items():
        x = v[mask]
        delta = x-z[:, 5:6]
        values = dict(mse=np.square(x-target).mean(-1), retrieval=prior.retrieve(x, z),
                      energy=np.square(delta).mean(-1))
        results[k] = {key: prior.by_episode(a, ids).tolist() for key, a in values.items()}
        results[k]["rank"] = [spectrum(x[:, j])["rank"] for j in range(3)]
    return results


def imitation(d: dict, predictions: dict, group: str, mask: np.ndarray) -> dict:
    ids = d["starts"][mask, 0]
    target = d["raw"][mask, 25:50]
    commands = {"zero": np.zeros_like(target)}
    commands.update({m: inverse_transform(predictions[group+"__"+m], d["statistics"]).astype(float)
                     for m in run.PLANS})
    check(np.array_equal(commands["off"], commands["frozen"]), "Altered null intervention")
    rows = {}
    for key, proposed in commands.items():
        a, b = proposed.sum(1), target.sum(1)
        diff = np.square(proposed-target)
        changed = np.any(proposed != commands["frozen"], axis=(1, 2)).astype(float)
        fields = dict(step_mse=diff.mean((1, 2)), tail_mse=diff[:, 5:].mean((1, 2)),
                      command_mse=np.square(a-b).mean(1), changed=changed,
                      cosine=(a*b).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)).clip(1.e-18))
        rows[key] = {k: prior.by_episode(x, ids).tolist() for k, x in fields.items()}
    return rows


def cell(label: str, data: dict, records: dict) -> dict:
    preds = {group: fit.retrieve(run.CACHE/f"{group}-{label}.npz", meta["arrays"])
             for group, meta in records.items()}
    support, train = data["support"], preds["support"]
    models, logs = {}, {}
    for name in FITS:
        models[name], logs[name] = learn(name, support, train)
    reports = {}
    for split in ("validation", "test"):
        d, proposals = data[split], preds[split]
        estimates, error = forecasts(d, proposals, support, train, models)
        masks = run.regimes(d)
        if split == "test":
            masks["combined"] = np.ones(len(d["z"]), dtype=bool)
        for key, selected in masks.items():
            reports[key] = dict(episodes=np.unique(d["starts"][selected, 0]).tolist(),
                                windows=int(selected.sum()), error=error, visual=visual(d, estimates, selected),
                                action=imitation(d, proposals, key, selected) if key != "combined" else {})
    return dict(groups=reports, calibration=logs)


def paired(diff: np.ndarray) -> dict:
    """Positive = lower primary error. Exact two-sided sign-flip for the original 14 episodes."""
    x = np.asarray(diff, dtype=float)
    check(x.ndim == 1 and len(x) in (14, 18, 24, 32), "Score by episode")
    rng = np.random.default_rng(88571)
    idx = rng.integers(len(x), size=(10000, len(x)))
    report = dict(mean=float(x.mean()), wins=int((x > 0).sum()), losses=int((x < 0).sum()),
                  interval=np.quantile(x[idx].mean(1), [.025, .975]).tolist())
    if len(x) == 14:
        bits = np.arange(1 << 14)[:, None] >> np.arange(14)[None]
        signs = 2*(bits & 1)-1
        report["p"] = float((np.abs(signs@x) >= abs(x.sum())-1.e-12).mean())
    return report


def aggregate(data: list, split: str) -> dict:
    """Pool views, then compute uncertainty on whole episodes only."""
    items = [c["groups"][split] for c in data]
    ids = items[0]["episodes"]
    check(all(d["episodes"] == ids and d["windows"] == items[0]["windows"] for d in items)
          and len(data) in (3, 6), "Unpaired real recordings")
    visual_scores = {}
    action_scores = {}
    errors = {}
    for k, metrics in items[0]["visual"].items():
        row = {m: np.mean([i["visual"][k][m] for i in items], 0) for m in metrics}
        visual_scores[k] = {m: (a if m == "rank" else a.mean(0)).tolist() for m, a in row.items()}
        errors[k] = row["mse"][:, -1]
    for values in visual_scores.values():
        values["relative_energy"] = (np.asarray(values["energy"])/visual_scores["hold"]["mse"]).tolist()
    if split != "combined":
        for k, metrics in items[0]["action"].items():
            row = {m: np.mean([i["action"][k][m] for i in items], 0) for m in metrics}
            action_scores[k] = {m: float(a.mean()) for m, a in row.items()}
        for values in action_scores.values():
            values["relative"] = {m: values[m]/action_scores["zero"][m] for m in ("step_mse", "tail_mse",
                                                                                  "command_mse")}
    comparisons = {p+k: paired(errors[p+k]-errors[p+run.PRIMARY]) for p in ("", "fit_")
                   for k in run.ARMS if k != run.PRIMARY}
    comparisons["fit_image_command"] = paired(errors["fit_image_command"]-errors["fit_"+run.PRIMARY])
    return dict(episodes=ids, windows=items[0]["windows"], visual=visual_scores, action=action_scores,
                relative_to_ring=comparisons)


def references(both: dict) -> None:
    old = read(run.signed.BASE/"test.json")["macro"]
    scores = both["combined"]["visual"]
    for k, v in (("hold", "hold"), ("mean", "mean"), ("frozen", "context"), ("cold", "cold"),
                 ("fit_frozen", "image_jepa_command"), ("fit_image_command", "image_command")):
        for metric in ("mse", "retrieval"):
            check(np.allclose(scores[k][metric], old[v][metric], rtol=1.e-10, atol=1.e-10),
                  "Different archived visual score "+k+" "+metric)
    actions = read(run.signed.BASE/"signed_results.json")["summary"]["both"]
    for key in run.signed.REGIMES:
        command = both[key]["action"]["frozen"]["relative"]
        archived = actions[key]["methods"]["direct"]["relative"]
        check(all(np.isclose(command[k], archived[k], atol=1.e-12, rtol=1.e-12)
                  for k in ("step_mse", "command_mse")), "Different archived action score")


def audit(verify: bool) -> None:
    inputs0, submitted = inventory()
    source = e1.sha256_file(run.OUT)
    records = {}
    for view, weight in product(run.VIEWS, TRAIN):
        label = f"{view}-s{weight}"
        parts = run.load(os.environ["CUDA_VISIBLE_DEVICES"], view, weight, inputs0)
        records[label] = cell(label, parts, submitted[label])
        print("Checked UR5 calibration", label, flush=True)
    summary = {}
    for scope in ("both", *run.VIEWS):
        chosen = [v for k, v in records.items() if scope == "both" or k.startswith(scope+"-")]
        summary[scope] = {k: aggregate(chosen, k) for k in (*run.signed.REGIMES, "combined")}
    references(summary["both"])
    check(source == e1.sha256_file(run.OUT), "Changed proposals during scoring")
    files = [Path(__file__), Path(ridge.__file__), ROOT/"analysis/mqr_jepa_predictor_content.py",
             ROOT/"analysis/mqr_jepa_intact_guarded.py", ROOT/"test_mqr_jepa_predictor_real_audit.py"]
    output = dict(scope="retrospective, no real execution", submitted=source, previous=PREVIOUS,
                  programs={str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files},
                  panels=records, summary=summary)
    run.signed.frames.save(OUT, output, verify)
    print("Verified UR5 calibration", len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
