"""Recover pre-update selectors independently and score only their precommitted interventions."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from analysis import mqr_jepa_actor_control as physical
from experiments import mqr_jepa_rescue_selector as runner
from experiments.mqr_jepa_rescue_selector import menu, enc, frames, e1, replay, model, options

CHECKED = menu.OUT/"choice_check.json"
OUTPUT = menu.OUT/"scores.json"


def trig(events: np.ndarray, mode: str) -> np.ndarray:
    """Separate complex-coordinate reconstruction of ordered rotation states."""
    h = np.zeros_like(events[:, 0])
    h[:, ::2] = .5
    writes = events
    if mode == "second":
        writes = events[:, 6:]
    if mode == "swap":
        writes = events[:, [0, 2, 1, 3, 4, 5, 6, 8, 7, 9, 10]]
    for x in writes.transpose(1, 0, 2):
        for j in (0, 1):
            i = (np.arange(0, 8, 2)+(0 if mode == "commuting" else j))
            k = (i+1) % 8
            angle = .5*x[:, 4*j:4*j+4]
            v = (h[:, i]+1j*h[:, k])*np.exp(1j*angle)
            h[:, i], h[:, k] = v.real, v.imag
    check(np.allclose(np.linalg.norm(h, axis=1), 1., atol=1.e-13, rtol=0.), "Non-unit memory")
    return h


def descriptors(a: np.ndarray, b: np.ndarray, u: np.ndarray, target: np.ndarray, w: np.ndarray,
                limit: float) -> np.ndarray:
    def norm(v):
        return np.sqrt(np.sum(v*v, axis=-1))

    def cosine(v):
        return 2*np.sum(v*u, axis=-1)/np.maximum(1.e-24, np.sum(v*v+u*u, axis=-1))

    q, d = target-b, b-a
    return np.tanh(np.stack((norm(q)/np.sqrt(w.shape[0]), norm(d)/np.sqrt(w.shape[0]),
                             norm(q@w)/limit, norm(d@w)/limit, norm(u)/limit,
                             norm(d@w-u)/limit, cosine(d@w), cosine(q@w)), -1))


def design(key: str, fit: str, m: dict, receipt: dict) -> tuple[dict, np.ndarray]:
    data = enc.load(key, m)
    i = data["slots"][100:]
    weight = np.asarray(receipt["heads"][str(m["weight"])][fit]["coefficients"])
    s = np.asarray(m["scaler"])
    limit = np.linalg.norm(s[1])/np.sqrt(2.)
    u = replay.inverse_transform(data["commands"], s).reshape(-1, 5, 5, 2).sum(2, dtype=float)
    g = data["goal"][100:].astype(float)
    path = np.concatenate((data["start"][i, None], data["path"][i], data["start"][100:, None],
                           data["path"][100:]), 1).astype(float)
    actions = np.concatenate((u[i], np.zeros_like(u[i, :1]), u[100:]), 1)
    x = descriptors(path[:, :-1], path[:, 1:], actions, g[:, None], weight, 5*limit)
    end = descriptors(path[:, 6], path[:, -1], u[100:].sum(1), g, weight, 25*limit)
    z = {"endpoint": end, "commands": np.tanh(np.hstack((u[i], u[100:])).reshape(len(i), 20)/(5*limit)),
         "constant": np.empty((len(i), 0))}
    for mode in ("ring", "swap", "second", "commuting"):
        z[mode] = np.column_stack((end, trig(x, mode)))
    z["fifo"] = np.column_stack((end, x.reshape(len(i), -1)))
    z["sum"] = np.column_stack((end, x.sum(1)))
    return z, i


def coefficients(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unpenalized intercept and lambda n, directly from the entire available prefix."""
    if not len(x):
        return np.zeros((x.shape[1]+1, len(options.OPTIONS)-1))
    avg = x.mean(0)
    sd = x.std(0)
    keep = sd > 1.e-7
    z = (x[:, keep]-avg[keep])/sd[keep]
    # Identical outcome columns define the same normal equation. A multi-RHS
    # LAPACK call can round those columns differently. Solve each distinct
    # equation once to recover the specified first-option tie rule.
    responses, index = np.unique(y, axis=1, return_inverse=True)
    weights = np.zeros((x.shape[1], responses.shape[1]))
    if keep.any():
        rhs = z.T@(responses-responses.mean(0))
        weights[keep] = np.linalg.solve(z.T@z+np.eye(z.shape[1])*len(z), rhs)/sd[keep, None]
    return np.vstack((responses.mean(0)-avg@weights, weights))[:, index.reshape(-1)]


def check_submission() -> dict:
    code = {p.name: e1.sha256_file(p) for p in (Path(__file__), runner.OUTPUT, replay.SUPPORT, menu.OUTPUT)}
    submitted, prior = read(runner.OUTPUT), read(replay.SUPPORT)
    receipt = read(menu.OUTPUT)
    check(submitted["code"] == runner.versions() and submitted["frozen"]
          and submitted["methods"] == list(runner.NAMES) and receipt["code"] == menu.versions(),
          "Unqualified submission")
    meta, _ = menu.inputs()
    worst, rows, reviewed = 0., 0, 0
    for fit, reports in submitted["results"].items():
        support = prior["fits"][fit]["records"]
        for w in TRAIN:
            history, outcome = {}, []
            keys = [k for k in menu.source_keys(meta, w) if k in support]
            keys += sorted(k for k in meta if meta[k]["weight"] == w and meta[k]["panel"] != "source")
            for key in keys:
                old = key in support
                group = "support" if old else "evaluation"
                pred = reports[group][key]
                features, slots = design(key, fit, meta[key], receipt)
                check(pred["slots"] == slots.tolist() and set(pred["predictions"]) == set(runner.NAMES),
                      "Dropped slots or methods")
                if not history:
                    history = {m: np.empty((0, v.shape[1])) for m, v in features.items()}
                heads = {m: coefficients(z, np.asarray(outcome)) for m, z in history.items()}
                for name in runner.NAMES:
                    x = features[model.ABLATIONS.get(name, name)]
                    weights = heads["ring" if name in model.ABLATIONS else name]
                    # Equal columns must also use the same reduction order.
                    gains = weights[0]+np.sum(x[:, :, None]*weights[None, 1:, :], axis=1)
                    claimed = pred["predictions"][name]
                    choices = np.column_stack((np.zeros(len(slots)), gains)).argmax(1)
                    worst = max(worst, float(np.max(np.abs(gains-claimed["net"]))))
                    check(worst < 1.e-9 and choices.tolist() == claimed["index"], "Changed paired choices")
                    reviewed += len(choices)
                if old:
                    for m, x in features.items():
                        history[m] = np.concatenate((history[m], x))
                    for i in slots:
                        r = support[key][i]
                        outcome.append([int(r["results"][a]["success"])-int(r["direct"])
                                        for a in options.OPTIONS[1:]])
                rows += len(slots)
            for m, h in heads.items():
                report = reports["fitted"][str(w)][m]
                check(report["n"] == len(outcome) and np.allclose(h, report["head"], atol=1.e-8, rtol=1.e-8),
                      "Different training prefix")
    return dict(code=code, reviewed=reviewed, rows=rows, maximum_error=worst)


def compare(rows: list[dict], names: tuple[str, ...], ref: str) -> dict:
    """Compare executed trajectories to the specified reference, with no common onset assumed."""
    counts = physical.compare(rows, names, ref)
    counts.pop("direct_live_t30")
    live = [r["results"] for r in rows if r["steps"] > 25]
    for name, details in counts["methods"].items():
        details.pop("success_after_t30")
        details.pop("changed_vs_direct")
        details["changed_vs_reference"] = sum(r[name]["executed"] != r[ref]["executed"] for r in live)
        details["changed_plan"] = sum(r[name]["plan"] != r[ref]["plan"] for r in live)
        onsets = [v[name]["first_change"] for v in live if v[name]["first_change"] is not None]
        details["first_actual_vs_direct"] = {str(t): onsets.count(t) for t in sorted(set(onsets))}
        check(details["changed_plan"] >= details["changed_vs_reference"]
              >= details["rescued"]+details["harmed"], "Outcome changed without execution")
        if ref == "frozen":
            check(details["changed_vs_reference"] == len(onsets), "Inconsistent first alteration")
    return counts


def score_panel(records: dict, choices: dict, panel: str) -> dict:
    """Compute matched control and equal-frequency reassignment baselines per draw and weight."""
    names = (*options.ARMS, *runner.NAMES)
    result = []
    details = {}
    random_net = {m: 0. for m in runner.NAMES}
    selected = {m: np.zeros(len(options.OPTIONS), dtype=int) for m in runner.NAMES}
    predictions, observed = {m: [] for m in runner.NAMES}, []
    for key, batch in records.items():
        if batch[0]["panel"] != panel:
            continue
        pred = choices[key]
        live = [r for r in batch if r["steps"] > 25]
        check(pred["slots"] == [r["slot"] for r in live] and len(batch) == 100, "Different active set")
        y = np.array([[int(r["results"][m]["success"])-int(r["direct"]) for m in options.OPTIONS]
                      for r in live])
        observed.extend(y[:, 1:].tolist())
        for name in runner.NAMES:
            indices = pred["predictions"][name]["index"]
            predictions[name].extend(pred["predictions"][name]["net"])
            count = np.bincount(indices, minlength=len(options.OPTIONS))
            selected[name] += count
            random_net[name] += float(count@y.mean(0))
            for r, j in zip(live, indices, strict=True):
                r["results"][name] = r["results"][options.OPTIONS[j]]
        result.extend(batch)
    for m in runner.NAMES:
        gains = np.asarray(predictions[m])
        details[m] = dict(choices=selected[m].tolist(), random_expected=random_net[m],
                          net_mse=float(np.square(gains-observed).mean()))
    Y = np.asarray(observed)
    treatment = {m: compare(result, names, m) for m in ("frozen", "predict15", "ring")}
    return dict(details=details, paired=treatment, zero_mse=float(np.square(Y).mean()),
                opportunity=replay.opportunity(result))


def score() -> dict:
    checked = check_submission()
    check(read(CHECKED) == checked, "Choices not independently verified")
    paths = [replay.OUTCOMES, replay.SUPPORT, runner.OUTPUT]
    hashes = [e1.sha256_file(p) for p in paths]
    scored, support, choices = (read(p) for p in paths)
    check(scored["code"] == dict(support["code"], selection=hashes[-1]), "Different committed branches")
    results = {}
    for fit in menu.FITS:
        results[fit] = {}
        for name in ("source", "validation", "replication"):
            training = name == "source"
            records = (support if training else scored)["fits"][fit]["records"]
            pred = choices["results"][fit]["support" if training else "evaluation"]
            results[fit][name] = score_panel(records, pred, name)
    check(hashes == [e1.sha256_file(p) for p in paths], "Changed scores during audit")
    return dict(provenance=hashes, audit=checked, summary=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-choices", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = check_submission() if args.check_choices else score()
    frames.save(CHECKED if args.check_choices else OUTPUT, result, args.verify)
    print("Checked decisions" if args.check_choices else "Verified rescue outcomes")
