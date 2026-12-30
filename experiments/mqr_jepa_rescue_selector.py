"""Fit paired improvement on prior PushT branches. Submit both evaluation panels together."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_rescue_options as replay
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_rescue_options as menu
from experiments.mqr_jepa_rescue_options import enc, frames, options
from mqr.jepa import rescue_selector as model

OUTPUT = replay.SUBMITTED
NAMES = (*model.MODES, *model.ABLATIONS)


def versions() -> dict:
    files = (Path(__file__), Path(model.__file__), Path(replay.__file__), replay.SUPPORT,
             Path(menu.__file__), menu.OUTPUT, menu.PROTOCOL, Path(options.__file__))
    return {str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files}


def features(key: str, m: dict, fit: str, receipt: dict) -> tuple[dict, np.ndarray]:
    plans = menu.load(fit, key, receipt["panels"][fit][key]["arrays"])
    index = plans["slots"]
    w = receipt["heads"][str(m["weight"])][fit]["coefficients"]
    data = enc.load(key, m)
    path = np.concatenate((data["start"][:, None], data["path"]), 1)
    c1 = plans["prefix"].reshape(-1, 5, 5, 2).sum(2, dtype=float)
    c2 = plans["physical"][0].reshape(-1, 5, 5, 2).sum(2, dtype=float)
    limit = np.sqrt(np.mean(np.square(m["scaler"][1])))
    args = (path[index], path[100:], c1, c2, data["goal"][100:], w)
    record = model.Replan(*(torch.tensor(x, device="cuda:0", dtype=torch.float64) for x in args), float(limit))
    return model.features(record), index


def submit(x: dict, heads: dict, slots: np.ndarray) -> dict:
    pred, hashes = {}, {}
    for name in NAMES:
        source = model.ABLATIONS.get(name, name)
        head = heads["ring"] if name in model.ABLATIONS else heads[name]
        value = head.predict(x[source])
        choice = model.choose(value)
        pred[name] = dict(net=value.tolist(), index=choice.tolist())
        hashes[name] = digest(x[source].cpu().numpy())
    return dict(slots=slots.tolist(), predictions=pred, features=hashes)


def reveal(support: dict, key: str, slots: np.ndarray) -> torch.Tensor:
    """Read only complete prior support branches after issuing choices."""
    rows = support[key]
    check(len(rows) == 100 and all(r["panel"] == "source" for r in rows)
          and [i for i, r in enumerate(rows) if r["steps"] > 25] == slots.tolist(), "Wrong training labels")
    y = [[rows[i]["results"][a]["success"] for a in options.OPTIONS] for i in slots]
    return model.labels(torch.tensor(y, device="cuda:0", dtype=torch.bool))


@torch.no_grad()
def run(verify: bool) -> None:
    gpu, code = e1.bind_gpu(), versions()
    physical = read(replay.SUPPORT)
    check(physical["stage"] == "support" and physical["code"][menu.OUTPUT.name] == e1.sha256_file(menu.OUTPUT)
          and physical["code"][Path(replay.__file__).name] == e1.sha256_file(Path(replay.__file__)),
          "Unverified support branches")
    receipt = read(menu.OUTPUT)
    check(receipt["code"] == menu.versions(), "Changed nominal plans")
    meta, _ = menu.inputs()
    output = {}
    for fit in menu.FITS:
        reports, training, test = {}, {}, {}
        support = physical["fits"][fit]["records"]
        for w in TRAIN:
            keys = [k for k in menu.source_keys(meta, w) if k in support]
            check(len(keys) == (6 if fit == "full" else 3), "Different support size")
            learners = {}
            for key in keys:
                x, slots = features(key, meta[key], fit, receipt)
                if not learners:
                    learners = {m: model.PairedRidge(x[m]) for m in model.MODES}
                training[key] = submit(x, {m: f.head() for m, f in learners.items()}, slots)
                diff = reveal(support, key, slots)
                for m, learner in learners.items():
                    learner.observe(x[m], diff)
            heads = {m: f.head() for m, f in learners.items()}
            reports[str(w)] = {m: dict(n=int(f.gram[0, 0]), gram=digest(f.gram.cpu().numpy()),
                                        rhs=digest(f.rhs.cpu().numpy()), head=heads[m].weights.tolist())
                               for m, f in learners.items()}
            for key, m in sorted(meta.items()):
                if m["weight"] == w and m["panel"] != "source":
                    x, slots = features(key, m, fit, receipt)
                    test[key] = submit(x, heads, slots)
        check(len(test) == 36 and set(training) == set(support) and set(test).isdisjoint(support),
              "Lost support or evaluation batch")
        output[fit] = dict(fitted=reports, support=training, evaluation=test)
    check(versions() == code, "Changed selector or parent")
    frames.save(OUTPUT, dict(code=code, frozen=True, methods=list(NAMES), results=output, gpu=gpu), verify)
    print("Checked rescue choices", sum(len(r["evaluation"]) for r in output.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
