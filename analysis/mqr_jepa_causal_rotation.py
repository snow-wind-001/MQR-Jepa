"""Independent QR and physical evidence checks for trajectory-conditioned rotation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, read, check
from experiments import mqr_jepa_causal_rotation as run

cr, old = run.cr, run.old
OUTPUT = old.frames.OUT/"causal_rotation_checked.json"


def thin(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positive diagonal QR of the [T,D] trajectory with vectors taken as columns."""
    q, r = np.linalg.qr(a.T, mode="reduced")
    sign = np.sign(np.diag(r))
    return q*sign[None, :], r*sign[:, None]


def ordered(x: np.ndarray, y: np.ndarray, limit: int) -> tuple[np.ndarray, tuple, float]:
    """Independent Gram extension. For truncation, apply the fitted map to the suffix."""
    raw, adjusted = [], []
    nzero = weak = reverse = 0
    d = x.shape[1]
    result = np.empty_like(x)
    operators = []
    for i, (step, proposed) in enumerate(zip(x, y, strict=True)):
        source, target = np.array(raw).reshape(-1, d), np.array(adjusted).reshape(-1, d)
        coeff = source@step
        residual = step-coeff@source
        scale = np.linalg.norm(residual)
        out = coeff@target
        if scale <= 1.e-10*max(1., np.linalg.norm(step)):
            nzero += 1
            result[i] = out
            continue
        u = residual/scale
        mapped = u.copy()
        for a, b, c, s in operators:
            m, n = a@mapped, b@mapped
            mapped += ((c-1.)*m-s*n)*a+(s*m+(c-1.)*n)*b
        v = proposed-(target@proposed)@target
        length = np.linalg.norm(v)
        direction = mapped
        if i < limit:
            if length <= 1.e-10*max(1., np.linalg.norm(proposed)):
                weak += 1
            elif mapped@v <= (-1.+1.e-8)*length:
                reverse += 1
            else:
                direction = v/length
                c = float(mapped@direction)
                tangent = direction-c*mapped
                s = np.linalg.norm(tangent)
                if s > 1.e-11:
                    operators.append((mapped, tangent/s, c, s))
        raw.append(u)
        adjusted.append(direction)
        result[i] = out+direction*scale
    discrepancy = 0.
    if limit == len(x) and nzero+weak+reverse == 0:
        q, r = thin(y)[0], thin(x)[1]
        discrepancy = float(abs((q@r).T-result).max())
        check(discrepancy < 1.e-8, "Gram-Schmidt and positive QR disagree")
    return result, (nzero, weak, reverse), discrepancy


def verify_sequence(start: np.ndarray, base: np.ndarray, actual: np.ndarray) -> dict:
    proposals = {k: base[:, :, i].astype(float)-start[:, None] for i, k in enumerate(old.NAMES)}
    raw = proposals["frozen"]
    norm = np.linalg.norm(proposals["channel_ring"], axis=2, keepdims=True)
    radius = np.linalg.norm(raw, axis=2, keepdims=True)
    reference = np.where(norm > 1.e-10, proposals["channel_ring"]*radius/np.maximum(norm, 1.e-30), raw)
    error = float(abs(reference+start[:, None]-actual[:, :, cr.NAMES.index("independent")]).max())
    for name in cr.REFERENCES:
        check(np.array_equal(base[:, :, old.NAMES.index(name)], actual[:, :, cr.NAMES.index(name)]),
              "Changed frozen prediction")
    diagnostics = {}
    base_gram = raw@raw.transpose(0, 2, 1)
    for name, (key, limit) in cr.READOUTS.items():
        adjusted = actual[:, :, cr.NAMES.index(name)].astype(float)-start[:, None]
        degenerate = np.zeros(3, dtype=int)
        qr = 0.
        for x, y, z in zip(raw, proposals[key], adjusted, strict=True):
            fitted, counts, delta = ordered(x, y, limit)
            error = max(error, float(np.max(abs(fitted-z))))
            qr = max(qr, delta)
            degenerate += counts
        mat = adjusted@adjusted.transpose(0, 2, 1)
        gram = float(abs(mat-base_gram).max())
        def distance(h):
            diagonal = h.diagonal(axis1=1, axis2=2)
            return np.sqrt(np.maximum(diagonal[:, None]+diagonal[:, :, None]-2.*h, 0.))
        drift = max(float(abs(distance(mat)-distance(base_gram)).max()),
                    float(abs(np.linalg.norm(adjusted, axis=-1)-radius[..., 0]).max()))
        check(drift < 1.e-5, "Pairwise geometry corrupted")
        diagnostics[name] = dict(degenerate=degenerate.tolist(), qr=qr, gram=gram, drift=drift)
    check(error < 1.e-5, f"Unverified causal direction {error}")
    return dict(error=error, methods=diagnostics)


def measure(data: dict, array: dict, target: np.ndarray, steps: np.ndarray,
            command: np.ndarray, decoder: np.ndarray, threshold: float) -> dict:
    """Post hoc stratification only. Sensor or contact masks cannot enter the controller."""
    pred, actor = array["forecast"].astype(float), array["action"].astype(float)
    observed = data["observed"][100:].astype(float)
    start = data["start"][100:].astype(float)
    live = steps[:, None] > np.arange(30, 50, 5)
    finish = steps == 50
    seen = (data["contact"][100:].cumsum(1) > 0)
    check(np.array_equal(data["valid"][100:, 4], finish) and (data["valid"][100:, :4] | ~live).all(),
          "Wrong action opportunities")
    action_err = np.square(actor[live]-target[live, None]).mean(2)
    endpoint = np.square(pred[finish, -1]-observed[finish, -1, None]).mean(2)
    sample = np.concatenate((start[:, None], observed), 1)
    time = run.reference.times(pred[finish], sample[finish])
    mask = live[:, :-1] & live[:, 1:]
    u, v = np.diff(pred[:, :4], axis=1)[mask], np.diff(observed[:, :4], axis=1)[mask]
    prod = np.einsum("nmd,nd->nm", u, v)
    norm = np.linalg.norm(v, axis=1)
    length = np.linalg.norm(u, axis=2)*norm[:, None]
    cosine = np.divide(prod, length, out=np.zeros_like(prod), where=length > 0.)
    cumulative = command.reshape(len(pred), 5, 5, 2).astype(float).sum(2).cumsum(1)
    decoded = (pred[finish]-start[finish, None, None])@decoder
    action_distance = np.square(decoded-cumulative[finish, :, None]).mean((1, 3))
    return dict(action=action_err, temporal=time, endpoint=endpoint, motion=cosine,
                moving=cosine[norm/np.sqrt(v.shape[1]) > threshold], signed=action_distance,
                action_contact=action_err[seen[:, :4][live]], action_free=action_err[~seen[:, :4][live]],
                endpoint_contact=endpoint[seen[finish, 4]], endpoint_free=endpoint[~seen[finish, 4]])


def pool(tables: list) -> dict:
    result = {}
    for k in tables[0]:
        x = np.concatenate([v[k] for v in tables])
        check(len(x) > 0 and np.isfinite(x).all(), "Invalid evidence")
        result[k] = dict(count=len(x), scores=dict(zip(cr.NAMES, x.mean(0).tolist(), strict=True)))
    return result


def main(verify: bool) -> None:
    record = read(run.OUTPUT)
    previous = read(old.OUTPUT)
    reference = read(old.motion.OUTPUT)
    check(record["code"] == run.versions() and record["methods"] == list(cr.NAMES)
          and previous["code"] == old.versions(), "Unverified calibration")
    inputs = old.prior.inputs()[0]
    details, by_panel = {}, {}
    for panel in ("validation", "replication"):
        weights = {}
        for w in TRAIN:
            results = []
            d = np.array(previous["channels"][str(w)]["covariance"]["w"])
            threshold = reference["thresholds"][str(w)]
            for key, r in sorted(record["records"].items()):
                if r["panel"] != panel or r["weight"] != w:
                    continue
                meta = inputs[key]
                data = old.enc.load(key, meta)
                slots, commands = old.signed.before(key, data, meta)
                base = run.cached(old.CACHE, key, previous["records"][key]["arrays"], ("forecast", "action", "target"))
                new = run.cached(run.CACHE, key, r["arrays"], ("forecast", "action"))
                check(len(slots) == r["rows"] and r["bytes"] == 2*5*8*data["start"].shape[-1]*len(slots)
                      and meta["weight"] == w and meta["panel"] == panel, "Missing row")
                details[key] = verify_sequence(data["start"][100:].astype(float), base["forecast"], new["forecast"])
                difference = float(np.max(abs(base["action"][:, :, :4]-new["action"][:, :, :4])))
                check(difference < 1.e-5, "Changed original actor reference")
                details[key]["action"] = difference
                row = read(old.frames.DEV/old.frames.PANELS[panel][0]/(key+"-identity.json"))
                steps = np.asarray(row["trace"]["live_steps"])[slots]
                results.append(measure(data, new, base["target"], steps, commands[100:], d, threshold))
                print("Checked QR", key, flush=True)
            check(len(results) == 6, "Missing evaluation batch")
            weights[str(w)] = pool(results)
        macro = {k: {m: float(np.mean([s[k]["scores"][m] for s in weights.values()])) for m in cr.NAMES}
                 for k in weights["0"]}
        for k in ("action", "endpoint", "temporal", "motion", "moving"):
            old_key = {"motion": "action_cosine", "moving": "action_cosine_moving"}.get(k, k)
            for arm in cr.REFERENCES:
                check(abs(macro[k][arm]-previous["panels"][panel]["macro"][old_key][arm]) < 1.e-6,
                      "Original metrics mismatch")
        checks = {k: macro[k]["causal"] < macro[k]["frozen"] if k in ("action", "endpoint") else
                  macro[k]["causal"] >= macro[k]["frozen"] for k in ("action", "endpoint", "temporal", "motion")}
        by_panel[panel] = dict(weights=weights, macro=macro, checks=checks)
    check(len(details) == 36, "Incomplete audit")
    output = dict(parent=old.e1.sha256_file(run.OUTPUT), code=old.e1.sha256_file(Path(__file__)),
                  diagnostics=details, panels=by_panel, fork=all(all(r["checks"].values()) for r in by_panel.values()))
    old.frames.save(OUTPUT, output, verify)
    print("Verified QR and recorded actions", len(details))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    main(p.parse_args().verify)
