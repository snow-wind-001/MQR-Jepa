"""Check temporal readouts, prior-only camera routing and issued plans with NumPy."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_planes as geometry
from analysis.mqr_jepa_intact_audit import check
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_camera_memory as run


def readout(table: dict, scale: np.ndarray, recorded: dict, stream: str) -> tuple[dict, float]:
    """Independently compute the first-batch time projections and penalized normal equations."""
    saved = run.load(stream+"-heads", recorded["heads"])
    x = np.diff(np.concatenate((table["start"][:100, None], table["path"][:100]), 1).astype(float), axis=1)
    raw = inverse_transform(table["commands"][:100], scale)
    a = raw.astype(float).reshape(len(x), 5, 5, 2).sum(2)
    sigma = np.sqrt(np.square(scale[1]).mean())
    p = geometry.options(x, a, sigma)
    ids = np.arange(len(x))
    ranks = np.rint(np.trace(p["adaptive"], axis1=1, axis2=2)).astype(int)
    joint = np.concatenate((x/np.sqrt(x.shape[2]), a/(5.*np.sqrt(2.)*sigma)), 2)
    for mode in ("sum", "endpoint", "swap"):
        h = geometry.extend(np.zeros_like(p["full"]), geometry.first(joint, mode))
        parts = [h]
        for _ in range(2):
            rem = a-h@a
            pivot = np.square(rem).sum(1).argmax(1)
            v = rem[ids, :, pivot]/np.maximum(np.linalg.norm(a, axis=(1, 2))[:, None], 1.e-30)
            h = geometry.extend(h, v)
            parts.append(h)
        p[mode] = np.stack(parts)[ranks-1, ids]
    check(set(saved) == set(run.cm.FAMILIES) == set(recorded["diagnostics"]), "Missing fitted controls")
    weights = {}
    for name, info in recorded["diagnostics"].items():
        q = p[name]
        rank = np.rint(np.trace(q, axis1=1, axis2=2)).astype(int)
        fx = (q@x).reshape(-1, x.shape[2])
        fa = (q@a).reshape(-1, 2)
        retained = np.square(q@a).sum((1, 2))
        below = retained < .95*(1.-1.e-12)*np.square(a).sum((1, 2))
        check(np.max(abs(q@q-q)) < 1.e-9 and rank.tolist() == info["ranks"] and
              info["rows"] == int(rank.sum()) and info["below"] == int(below.sum()) and
              np.isclose(info["visual"], np.square(fx).sum(), rtol=1.e-9) and
              np.isclose(info["action"], np.square(fa).sum(), rtol=1.e-9), "Projection energy/rank drift")
        g = fx.T@fx
        nonempty = g.diagonal() > 0
        w = np.zeros_like(saved[name])
        w[nonempty] = np.linalg.solve((g+.01*np.diag(g.diagonal()))[np.ix_(nonempty, nonempty)],
                                      (fx.T@fa)[nonempty])
        weights[name] = w
    error = max(float(abs(saved[k]-weights[k]).max()) for k in weights)
    check(error < 1.e-8, "Noncausal or incorrect initial readout")
    return weights, error


def complex_xy(x: np.ndarray) -> np.ndarray:
    return x[..., 0].astype(float)+1.j*x[..., 1].astype(float)


def signal(q: np.ndarray, a: np.ndarray, sigma: float) -> np.ndarray:
    x, y = complex_xy(q), complex_xy(a)
    return 2.*x.conj()*y/(np.abs(x)**2+np.abs(y)**2+25.*sigma**2)


def accepted(v: np.ndarray) -> np.ndarray:
    return (np.abs(v) >= .3) & (abs(np.angle(v, deg=True)) <= 50.)


class Reconstruct:
    """Reference state uses complex scalars, full batch history and independent phase sums."""

    def __init__(self, appearance: np.ndarray):
        self.angles = [0.]
        self.images = [appearance.mean(0)]
        self.active = 0
        self.history = []
        self.last = 0.
        self.proposal = None
        self.created = [0]

    def verify(self, snapshot: dict) -> float:
        check(self.active == snapshot["active"] and len(self.angles) == len(snapshot["slots"])
              and (self.proposal is None) == (snapshot["pending"] is None), "Wrong camera version")
        angles = [s["angle"] for s in snapshot["slots"]]
        images = [s["appearance"] for s in snapshot["slots"]]
        mag = [abs(np.angle(r)) for r in self.history if abs(np.angle(r, deg=True)) > 10.]
        check(snapshot["magnitude"][1] == len(mag), "Wrong number of unsigned angles")
        errors = [np.max(abs(np.asarray(self.angles)-angles)), np.max(abs(np.asarray(self.images)-images)),
                  abs(self.last-snapshot["recent"]), abs(sum(self.history)-complex(*snapshot["pooled"])),
                  abs(snapshot["magnitude"][0]-sum(mag))]
        if self.proposal is not None:
            old, mean = self.proposal
            logged = snapshot["pending"]
            check(len(old) == logged["n"], "Confirmation count drift")
            errors.extend([abs(old.sum()-complex(logged["cosine"], logged["sine"])),
                           abs(abs(old).sum()-logged["weight"]), np.max(abs(mean-logged["appearance"]))])
        check(max(errors) < 1.e-7, "Numerical version mismatch")
        return float(max(errors))

    def commit(self, raw: np.ndarray, appearance: np.ndarray, index: int) -> None:
        v = raw[accepted(raw)]
        mass = abs(v).sum()
        prior = self.proposal
        self.proposal, self.last = None, 0.
        if len(v) < 5 or abs(v.sum()) < .80*mass:
            return
        self.history.append(v.sum())
        self.last = float(np.angle(v.sum()))
        errors = np.abs(self.last-np.asarray(self.angles))
        if np.degrees(errors.min()) <= 10.:
            self.active = int(errors.argmin())
            return
        if len(self.angles) == 4:
            return
        if prior is not None:
            last, mean = prior
            theta = np.angle(last.sum())
            candidate = np.angle(last.sum()+v.sum())

            def loss(turn):
                return float((abs(v)*(1.-np.cos(np.angle(v)-turn))).sum()/mass)

            gain = min(loss(turn) for turn in self.angles)-loss(theta)
            if (np.degrees(abs(theta-self.last)) <= 10 and gain >= .01 and
                    min(np.degrees(abs(candidate-np.asarray(self.angles)))) > 10):
                self.created.append(index)
                self.angles.append(float(candidate))
                self.active = len(self.angles)-1
                self.images.append((mean+appearance.mean(0))/2.)
                return
        self.proposal = (v, appearance.mean(0))

    def choose(self, raw: np.ndarray, images: np.ndarray) -> tuple[dict, np.ndarray]:
        keys = np.asarray(self.images)
        mag = [abs(np.angle(r)) for r in self.history if abs(np.angle(r, deg=True)) > 10.]
        shared = np.mean(mag) if mag else 0.
        rows, record = [], []
        for value, keep, image in zip(raw, accepted(raw), images, strict=True):
            phi = np.angle(value) if keep else 0.

            def best(choices):
                idx = int(np.argmin(abs(np.asarray(choices)-phi)))
                return idx if keep and np.degrees(abs(choices[idx]-phi)) <= 15. else 0

            selected = best(self.angles)
            sleeping = bool(selected and selected != self.active)
            chosen = self.angles[selected]
            active = self.angles[self.active]
            rgb = int(np.linalg.norm(keys[:, :3]-image[:3], axis=1).argmin())
            border = int(np.linalg.norm(keys[:, 3:]-image[3:], axis=1).argmin())
            pool = [0., active]
            symmetric = [0., np.sign(phi)*shared]
            record.append([selected, keep, sleeping, rgb, border])
            rows.append(dict(bank=chosen, neutral=0., instant=phi, active=active, recent=self.last,
                             pooled=np.angle(sum(self.history)), rgb=self.angles[rgb], border=self.angles[border],
                             clear=0. if sleeping else chosen, replace=phi if sleeping else chosen,
                             active_query=pool[best(pool)], symmetric=symmetric[best(symmetric)]))
        return {k: np.asarray([r[k] for r in rows]) for k in rows[0]}, np.asarray(record, dtype=int)


def audit_step(table: dict, meta: dict, log: dict, plans: dict, weights: dict,
               states: dict, index: int) -> dict:
    """Reconstruct decision traces before updating any reference state."""
    ids = table["slots"]
    scale = np.asarray(meta["scale"])
    sigma = np.sqrt((scale[1]**2).mean())
    controls = inverse_transform(table["commands"], scale)
    init = np.column_stack((table["rgb_mean"][:100], table["borders"][:100]))
    actual = table["start"][100:].astype(float)
    goal = table["goal"][100:].astype(float)
    a = controls[ids].astype(float).sum(1)
    nominal = controls[100:]
    check(np.array_equal(controls[100:], plans["physical"][0]) and
          np.array_equal(ids, np.flatnonzero(np.asarray(meta["stops"]) == 0)), "Changed Direct or live subset")
    if not index:
        check(not log["before"] and not states and set(plans) == {"physical"} and
              (plans["physical"] == nominal).all(), "Cold start affected")
        states.update({k: Reconstruct(init) for k in run.cm.BANKS})
        return dict(command=0., version=max(s.verify(log["after"][k]) for k, s in states.items()), phase=0.)
    prior = max(s.verify(log["before"][k]) for k, s in states.items())
    signals, angles = {}, {}
    for j, name in enumerate(run.cm.BANKS):
        w = weights["adaptive" if name == "measured" else name]
        if name == "measured":
            q = (actual-table["start"][ids])@w
        else:
            q = a+(actual-table["path"][ids, -1])@w
        raw = signal(q, a, sigma)
        signals[name] = raw
        turns, audit = states[name].choose(raw, init[ids])
        check(np.array_equal(audit, plans["routes"][j]), "Unexplained routing")
        if not j:
            angles.update(turns)
        else:
            angles[name if name == "measured" else "independent_"+name] = turns["bank"]
    phase_error = max(np.max(abs(complex_xy(plans["evidence"])-np.stack(list(signals.values())))),
                      np.max(abs(plans["radians"]-np.stack(list(angles.values())))))
    check(phase_error < 1.e-7, "Unverified feedback")
    worst = 0.
    for h, name in enumerate(run.cm.ARMS):
        if name == "frozen":
            continue
        family = name.split("_", 1)[1] if name.startswith(("tail_", "independent_")) else "adaptive"
        turn = angles.get(name, angles["bank"])
        base = nominal.astype(float)
        if name != "rotate_only":
            err = (goal-actual)@weights[family]-base.sum(1)
            correction = err/np.maximum(15., np.linalg.norm(err, axis=1, keepdims=True)/sigma)
            base[:, 10:] += correction[:, None]
        expected = complex_xy(base.astype(np.float32))*np.exp(1.j*turn[:, None])
        target = np.stack((expected.real, expected.imag), 2).astype(np.float32)
        worst = max(worst, float(abs(target-plans["physical"][h]).max()))
    check(worst < 1.e-5, f"Unverified camera commands {worst}")
    for name, state in states.items():
        state.commit(signals[name], init, index)
    after = max(s.verify(log["after"][k]) for k, s in states.items())
    return dict(command=worst, version=max(prior, after), phase=float(phase_error))
