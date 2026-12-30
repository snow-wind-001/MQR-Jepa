"""Independently re-solve prequential growth, then replay the actual PushT commands."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_late_control as late
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_growth_stream as run

OUTPUT = run.frames.OUT/"growth_stream.json"
ARMS = ("frozen", "dynamic", "masked", "basic", "two", "three", "swap", "sum", "fifo",
        "signed", "predicted", "first", "complete")
GROUND = ("ring", "swap", "sum", "fifo")


def decode(pairs: list) -> np.ndarray:
    """Solve on prior rows only, without calling the online least-squares class."""
    x, y = (np.concatenate([row[i] for row in pairs]) for i in (0, 1))
    gram = x.T@x
    return np.linalg.solve(gram+.01*np.diag(gram.diagonal()), x.T@y)


def augmented(x: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    return np.concatenate((x/np.sqrt(x.shape[-1]), (x@w)/(5.*sigma*np.sqrt(2.))), axis=-1)


def directions(x: np.ndarray, u: np.ndarray, mode: str, scale: float) -> list:
    """Independent trigonometric reference, with FIFO and unordered controls."""
    if mode in ("fifo", "complete"):
        return list(x[:, :4].transpose(1, 0, 2))
    a = np.concatenate((x/np.sqrt(x.shape[2]), u/(5.*scale*np.sqrt(2.))), 2)
    n = np.linalg.norm(a, axis=2, keepdims=True)
    direction = a/np.maximum(n, 1.e-30)
    features = []
    for gain in (1., .25, 2.):
        h = np.zeros_like(direction[:, 0])
        s = np.ones_like(h[:, :1])
        for j in ((0, 2, 1, 3, 4) if mode == "swap" else range(5)):
            q = direction[:, j]
            angle = np.arctan(n[:, j]*gain)
            sn, cs = np.sin(angle), np.cos(angle)
            if mode == "sum":
                h += sn*q
                continue
            along = (q*h).sum(1, keepdims=True)
            h, s = h+q*((cs-1.)*along+sn*s), cs*s-sn*along
        features.append(h[:, :x.shape[-1]])
    return features


def frame(start: np.ndarray, path: np.ndarray, commands: np.ndarray, w: np.ndarray,
          scale: float, mode: str) -> tuple[np.ndarray, np.ndarray]:
    x = np.diff(np.concatenate((start[:, None], path), 1), axis=1)
    u = commands.reshape(len(start), 5, 5, 2).sum(2)
    gap = commands.sum(1)-(path[:, -1]-start)@w
    anchor = path[:, -1]+np.linalg.lstsq(w.T, gap.T, rcond=None)[0].T
    raw = [anchor-start, x[:, -1], *directions(x, u, mode, scale)]
    features = []
    for vec in raw:
        h = augmented(vec, w, scale)
        energy = np.maximum(1., np.linalg.norm(h, axis=1))
        for _ in range(2):
            for column in features:
                h = h-column*np.einsum("nd,nd->n", h, column)[:, None]
        norm = np.linalg.norm(h, axis=1)
        active = norm > energy*1.e-9
        features.append(np.where(active[:, None], h/np.maximum(norm[:, None], 1.e-24), 0.))
    return anchor, np.stack(features, 1)[:, :, :x.shape[-1]]*np.sqrt(x.shape[-1])


class Reference:
    """Separate numeric state. Store independent rows to re-solve the history directly."""

    def __init__(self):
        self.depth = 3
        self.pairs = []
        self.first = None
        self.trial = np.zeros(5)
        self.stats = {k: np.zeros((4, 2)) for k in GROUND}
        self.stats.update(fixed=np.zeros((5, 2)), complete=np.zeros((6, 2)))

    def verify(self, state: dict) -> None:
        check(state["active"] == self.depth and state["rows"] == sum(len(x) for x, _ in self.pairs),
              "Unmatched active depth or inverse sample count")
        for name, matrix in self.stats.items():
            stored = np.array([[t["count"], t["total"]] for t in state["terms"][name]])
            check(np.allclose(stored, matrix, rtol=1.e-9, atol=1.e-9), "Different fitted statistics "+name)

    def predictions(self, inputs: tuple, weights: np.ndarray, sigma: float) -> dict:
        values = {name: row[:, 1]/(1.05*np.maximum(row[:, 0], 1.)) for name, row in self.stats.items()}
        anchor, q = frame(*inputs, weights, sigma, "ring")

        def readout(key, n):
            return anchor + q[:, :n].transpose(0, 2, 1)@values[key][:n]
        result = dict(frozen=inputs[1][:, -1], predicted=inputs[1][:, -1], signed=anchor,
                      dynamic=readout("ring", self.depth), masked=readout("ring", 3), basic=readout("ring", 2),
                      trial=readout("ring", len(values["ring"])), two=readout("fixed", 4), three=readout("fixed", 5))
        for name in ("swap", "sum", "fifo", "complete"):
            z, basis = frame(*inputs, weights, sigma, name)
            n = 6 if name == "complete" else self.depth
            result[name] = z+basis[:, :n].transpose(0, 2, 1)@values[name][:n]
        old_w, old_c = self.first
        z, basis = frame(*inputs, old_w, sigma, "ring")
        result["first"] = z+basis[:, :3].transpose(0, 2, 1)@old_c
        return result

    def batch(self, key: str, meta: dict, row: dict) -> dict:
        self.verify(row["before"])
        data = run.history.source(key, meta)
        ids, commands = run.history.old.before(key, data, meta)
        stored = run.load(key, row["arrays"])
        check(np.array_equal(ids, stored["slots"]), "Wrong replan slots")
        sigma = float(np.sqrt(np.mean(np.square(meta["scaler"][1]))))
        a = commands.astype(float)
        z, path, target = (data[f].astype(float) for f in ("start", "path", "goal"))
        initial = z[:100], path[:100], a[:100]
        second = z[100:], path[100:], a[100:]
        x = np.diff(np.concatenate((z[:100, None], path[:100]), 1), axis=1)
        imag = x.reshape(-1, x.shape[-1]), a[:100].reshape(-1, 5, 2).sum(1)
        cold = not self.pairs
        w = decode([imag] if cold else self.pairs)
        stale = self.first[0] if self.first is not None else None
        max_error = dict(inverse=float(np.max(np.abs(stored["w"]-(0. if cold else w)))),
                         first_inverse=float(np.max(np.abs(stored["first_w"]-(0. if cold else stale)))))
        check(max(max_error.values()) < 1.e-9, "Different prior inverse")
        expected = {}
        for part, batch in (("first", initial), ("second", second)):
            pred = ({k: batch[1][:, -1] for k in run.FORECASTS} if cold else self.predictions(batch, w, sigma))
            expected[part] = pred
            table = np.stack([pred[k] for k in run.FORECASTS])
            max_error[part] = float(np.abs(stored[part]-table).max())
            check(max_error[part] < 1.e-8, "Nonreproducible "+part+" forecasts")
            a1, b1 = (("trial", "two") if self.depth == 3 else
                      ("dynamic", "two") if self.depth == 4 else ("dynamic", "trial"))
            check(np.array_equal(*(stored[part][run.FORECASTS.index(m)] for m in (a1, b1))),
                  "Unexpected noncausal prefix difference")
        errors, requests = [], []
        for i, name in enumerate(ARMS):
            proposal = second[2].copy()
            request = np.zeros((len(proposal), 2))
            if not cold and name != "frozen":
                request = (target[100:]-expected["second"][name])@(stale if name == "first" else w)
                change = request/np.maximum(15., np.linalg.norm(request, axis=1, keepdims=True)/sigma)
                proposal[:, 10:] += change[:, None]
            errors.append(np.max(np.abs(stored["physical"][i]-proposal)))
            requests.append(np.max(np.abs(stored["request"][i]-request)))
        max_error.update(physical=float(max(errors)), request=float(max(requests)))
        check(max(errors) < 1.e-5 and max(requests) < 1.e-8, "Unreproduced commanded actions")
        prior = {}
        for name, v in expected["first"].items():
            err = z[100:]-v[ids]
            if not cold:
                prior[name] = [float((err**2).sum()/err.shape[1]), float(((err@w)**2).sum()/(2*(5.*sigma)**2))]
        active = self.depth
        if self.depth < 5 and self.stats["ring"][-1, 0] > 0 and len(ids):
            self.trial += [len(ids), *prior["dynamic"], *prior["trial"]]
        status = row["gate"]
        gate = status["gate"]
        gate_fields = ("rows", "before_visual", "before_motor", "after_visual", "after_motor")
        check(np.allclose([gate[k] for k in gate_fields], self.trial, rtol=1.e-9, atol=1.e-10),
              "Prior-only admission metrics differ")
        n, f0, f1, g0, g1 = self.trial
        if n and f0 > g0 and f1 > g1 and g0+g1 <= .995*(f0+f1):
            self.depth += 1
            if self.depth < 5:
                for k in GROUND:
                    self.stats[k] = np.vstack((self.stats[k], np.zeros(2)))
            self.trial = np.zeros(5)
        check((status["before"], status["after"], status["measured"]) == (active, self.depth, len(ids)),
              "Wrong admission sequence")
        for name, fitted in self.stats.items():
            anchor, basis = frame(*initial, w, sigma, name)
            design = augmented(basis[ids, :len(fitted)], w, sigma)
            observed = augmented(z[100:]-anchor[ids], w, sigma)
            fitted[:, 0] += (np.linalg.norm(design, axis=2) > .5).sum(0)
            fitted[:, 1] += np.einsum("nkd,nd->k", design, observed)
        self.pairs.extend([imag, (z[100:]-z[ids], a[ids].sum(1))])
        if cold:
            v = self.stats["ring"][:3]
            self.first = decode(self.pairs), v[:, 1]/(1.05*np.maximum(v[:, 0], 1.))
        self.verify(row["after"])
        return dict(panel=row["panel"], draw=row["draw"], weight=row["weight"], live=len(ids),
                    active=active-2, after=self.depth-2, prior=prior, errors=max_error)


def check_all() -> dict:
    study = read(run.OUTPUT)
    inputs, _ = run.history.old.regression.prior.inputs()
    check(run.versions() == study["code"] and list(ARMS) == study["arms"] and
          study["forecasts"] == [*ARMS, "trial"], "Changed conditions")
    checked = {}
    for label, weight, keys in run.history.batches(inputs):
        history = Reference()
        for number, key in enumerate(keys):
            entry = study["panels"][key]
            check((entry["weight"], entry["batch"], entry["panel"], entry["draw"]) ==
                  (weight, number, label, inputs[key]["draw"]), "Inconsistent order")
            checked[key] = history.batch(key, inputs[key], entry)
    check(len(checked) == len(study["panels"]) == 36, "Missing developmental records")
    return checked


def effects(data: dict, checked: dict) -> dict:
    """Count only actual differences on a common live prefix, retaining the full denominator."""
    output = {}
    for label in ("validation", "replication"):
        cases = [r for r in data["rows"] if r["panel"] == label]
        lookup = {(r["draw"], r["weight"]): k for k, r in checked.items() if r["panel"] == label}
        groups = {}
        for mode, name in ((None, "all"), (1, "one"), (2, "two"), (3, "three")):
            selected = {k for k in lookup.values() if mode is None or checked[k]["active"] == mode}
            confirmed = [k for k in selected if checked[k]["prior"]]
            forecasts = {}
            if confirmed:
                forecasts = {m: np.sum([checked[k]["prior"][m] for k in sorted(confirmed)], axis=0).tolist()
                             for m in (*ARMS, "trial")}
            rows = [r for r in cases if lookup[r["draw"], r["weight"]] in selected]
            counts = {}
            for base in ("masked", "two", "three", "signed", "basic", "swap", "sum", "fifo", "complete"):
                changed, rescued, harmed = 0, 0, 0
                for r in rows:
                    if r["steps"] <= 25:
                        continue
                    a, b = (r["results"][arm] for arm in ("dynamic", base))
                    # Same deterministic physical reset. Different stop times require an earlier command change.
                    changed += int(a["executed"] != b["executed"])
                    rescued += int(a["success"] and not b["success"])
                    harmed += int(b["success"] and not a["success"])
                    check(a["executed"] != b["executed"] or a["success"] == b["success"], "Uncaused difference")
                counts[base] = dict(changed=changed, rescued=rescued, harmed=harmed)
            groups[name] = dict(n=len(rows), batches=len(selected), warm_live=sum(checked[k]["live"] for k in confirmed),
                                errors=forecasts, vs=counts)
        output[label] = groups
    return output


def evaluate(workers: int, verify: bool) -> None:
    checked = check_all()
    print("Checked all growth decisions", len(checked), flush=True)
    earliest = {m: 51 if m == "frozen" else 36 for m in ARMS}
    results = late.replay(run, earliest, ("frozen", "masked", "basic", "signed", "two", "three", "complete"), workers)
    results.update(checks=checked, effects=effects(results, checked), code=run.e1.sha256_file(Path(__file__)),
                   parent=run.e1.sha256_file(run.OUTPUT))
    run.frames.save(OUTPUT, results, verify)
    print("Verified prequential growth", len(results["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    evaluate(args.workers, args.verify)
