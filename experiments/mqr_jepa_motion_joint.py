"""Train adjacent-horizon readouts on old PushT support and replay two known panels."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_arrival_content as content
from analysis import mqr_jepa_motion_pairs as pairs
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_actor_metric as metric
from experiments import mqr_jepa_arrival_memory as prior
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import arrival_memory as memory, motion_joint as joint

MODES = ("ring", "fifo", "scale", "swap", "sum", "no_feedback")
STRENGTHS = (0, 1, 4)
CONFIGS = {f"{m}_{a}": (m, a) for a in (*STRENGTHS, "uncoupled") for m in MODES}
NAMES = ("frozen", *CONFIGS)
PANELS = ("validation", "replication")
OUTPUT = frames.OUT/"motion_joint.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_motion_joint_protocol.md"
CACHE = enc.HOME/"cache/pusht-motion-joint"


def versions() -> dict:
    return {p.name: e1.sha256_file(p) for p in (
        PROTOCOL, Path(__file__), Path(joint.__file__), Path(content.__file__),
        Path(pairs.__file__), metric.OUTPUT, pairs.OUTPUT)}


class Source(metric.Fits):
    """Reuse the exact actor sensitivity pass. Only store extra links for plan two."""

    def __init__(self):
        super().__init__()
        self.links = {m: [joint.MotionLink() for _ in range(4)] for m in MODES}
        self.controls = {m: [joint.MotionLink(coupled=False) for _ in range(4)] for m in MODES}
        self.previous = None

    def update(self, j, k, x, valid, eligible, baseline, goal, u, actual, model):
        super().update(j, k, x, valid, eligible, baseline, goal, u, actual, model)
        if j != 1:
            return
        residual = actual-baseline
        if k > 1:
            last, before, old = self.previous
            check(not (valid & ~old).any(), "Reached a horizon without its predecessor")
            for m in MODES:
                for family in (self.links, self.controls):
                    family[m][k-2].observe(last[m], x[m], before, residual, valid)
        self.previous = None if k == 5 else (x, residual, valid)

    def state_joint(self) -> tuple[dict, dict]:
        heads, summary = {}, {}
        for m in MODES:
            fits = [self.stats[1, k, m] for k in range(1, 6)]
            links = self.links[m]
            info = []
            for i, link in enumerate(links):
                check(link.stats.count == fits[i+1].visual.count > 0, "Lost adjacent samples")
                ctrl = self.controls[m][i]
                check(ctrl.stats.count == link.stats.count and torch.equal(link.energy, ctrl.energy),
                      "Mismatched energy in control")
                torch.testing.assert_close(ctrl.stats.gram.diagonal(), link.stats.gram.diagonal(),
                                           rtol=1.e-12, atol=1.e-12)
                info.append(dict(n=link.stats.count, bytes=link.nbytes, widths=list(link.widths),
                                 hashes=[digest(v.cpu().numpy()) for v in
                                         (link.stats.gram, link.stats.rhs, link.energy,
                                          ctrl.stats.gram, ctrl.stats.rhs)]))
            coefs = {}
            for a in (*STRENGTHS, "uncoupled"):
                values = (joint.action_and_endpoint(fits, self.controls[m]) if a == "uncoupled"
                          else joint.action_and_endpoint(fits, links, a))
                check(all(v is not None and torch.isfinite(v).all() for v in values), "Incomplete readout")
                if not a:
                    for v, fit in zip(values, fits):
                        torch.testing.assert_close(v, fit.coefficients(), rtol=1.e-10, atol=1.e-11)
                heads[m, a] = values
                coefs[str(a)] = [v.tolist() for v in values]
            summary[m] = dict(links=info, heads=coefs)
        return heads, summary


@torch.no_grad()
def forecast(model, heads: dict, data: dict, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Forecast every second-solve row before consulting its observed states or lengths."""
    z, p, u, g = (torch.as_tensor(data[k], device=metric.DEVICE)
                  for k in ("start", "path", "commands", "goal"))
    slots = torch.as_tensor(data["slots"][n:], device=metric.DEVICE)
    first = memory.Path(z[:n], p[:n], u[:n])
    retained = {m: memory.Prior.store(first, m).select(slots) for m in MODES}
    predicted, actions = [], []
    for k in range(1, 6):
        path = memory.Path(z[n:], p[n:, :k], u[n:, :k])
        x = {m: memory.directions(path, m, retained[m]) for m in MODES}
        rows = [path.endpoint]+[memory.apply_readout(path.endpoint, x[m], heads[m, a][k-1])
                                for m, a in CONFIGS.values()]
        block = torch.stack(rows)
        predicted.append(block.transpose(0, 1))
        if k < 5:
            action = prior.actor(model, block, g[n:], u[n:, k-1], k)
            check((action[0]-u[n:, k]).abs().max().item() < 1.e-4, "Raw command changed")
            actions.append(action.transpose(0, 1))
    return (torch.stack(predicted, 1).cpu().numpy(), torch.stack(actions, 1).cpu().numpy())


def compare(key: str, meta: dict, pred: np.ndarray, actions: np.ndarray,
            n: int, reached: np.ndarray, live: np.ndarray) -> tuple[np.ndarray, float]:
    """Compare zero-link predictions and recover the reference actual-image actor response."""
    with np.load(metric.CACHE/(key+".npz"), allow_pickle=False) as f:
        old = {s: f[s] for s in ("forecast", "action", "index", "k", "live", "plan")}
    check(all(digest(v) == meta["arrays"][k] for k, v in old.items()), "Changed actor reference")
    select = old["plan"] == 1
    i, k = old["index"][select]-n, old["k"][select]-1
    table = np.zeros_like(reached, dtype=int)
    np.add.at(table, (i, k), 1)
    check(np.array_equal(table, reached) and np.array_equal(live[i, k], old["live"][select]),
          "Reassigned second plan")
    target = np.zeros(actions.shape[:2]+actions.shape[-1:], dtype=actions.dtype)
    m = k < 4
    target[i[m], k[m]] = old["action"][select][m, -1]
    error = 0.
    for method in ("frozen", *MODES):
        arm = NAMES.index(method if method == "frozen" else method+"_0")
        orig = metric.ARMS.index(method if method == "frozen" else "joint_"+method)
        dz = pred[i, k, arm]-old["forecast"][select, orig]
        da = actions[i[m], k[m], arm]-old["action"][select][m, orig]
        error = max(error, float(np.abs(dz).max()), float(np.abs(da).max()))
    check(error < 1.e-5, "Cannot restore the original actor readout")
    return target, error


def metrics(data: dict, steps: np.ndarray, pred: np.ndarray, act: np.ndarray, target: np.ndarray) -> dict:
    """Unpooled records. Only score adjacent actions on jointly live rows."""
    n = len(steps)
    ok, live = (v[n:] for v in prior.masks(steps, data["plan"], data["slots"]))
    check(np.array_equal(ok, data["valid"][n:]) and np.all(~live[:, 4]), "Incorrect arrival masks")
    observed = data["observed"][n:]
    y = observed.astype(np.float64)
    full, use = ok[:, -1], live[:, :4]
    active_pairs = use[:, 1:] & use[:, :-1]
    z = pred.astype(np.float64)
    out = dict(action=np.square(act[use].astype(np.float64)-target[use][:, None]).mean(2),
               visual=np.square(z[:, :4][use]-y[:, :4][use][:, None]).mean(2),
               endpoint=np.square(z[full, -1]-y[full, -1, None]).mean(2))
    actual = np.concatenate((data["start"][n:][full, None], observed[full]), axis=1)
    out["temporal"] = content.temporal(pred[full], actual).reshape(-1, len(NAMES))
    for key, k, mask in (("action", 0, active_pairs), ("terminal", 3, full)):
        if k:
            u = z[mask, k+1]-z[mask, k]
            v = y[mask, k+1]-y[mask, k]
        else:
            u = np.diff(z[:, :4], axis=1)[mask]
            v = np.diff(y[:, :4], axis=1)[mask]
        out.update({key+"_"+m: val for m, val in pairs.measure(u, v).items()})
    check(all(np.isfinite(v).all() for v in out.values()), "Invalid measurement")
    return out


def aggregate(items: list[dict], cutoff: float) -> dict:
    rows = {k: np.concatenate([r[k] for r in items]) for k in items[0]}
    scores, counts = {}, {}

    def add(name, value, median=False):
        counts[name] = len(value)
        check(len(value) > 0, "Empty aggregate")
        score = np.median(value, axis=0) if median else value.mean(0)
        scores[name] = dict(zip(NAMES, score.tolist(), strict=True))

    for field in ("endpoint", "visual", "action", "temporal"):
        add(field, rows[field])
    for group in ("action", "terminal"):
        moving = rows[group+"_rms"] > cutoff
        for col in ("cosine", "mse", "pair", "amplitude"):
            name = group+"_"+col
            if col != "amplitude":
                add(name, rows[name])
            add(name+"_moving", rows[name][moving], col == "amplitude")
    check(counts["temporal"] == 5*counts["endpoint"] == 5*counts["terminal_mse"], "Lost terminal row")
    return dict(counts=counts, scores=scores)


def summarize(lists: dict, reference: dict) -> dict:
    output = {}
    for label in PANELS:
        weights = lists[label]
        macro = {s: {arm: float(np.mean([v["scores"][s][arm] for v in weights.values()])) for arm in NAMES}
                 for s in weights["0"]["scores"]}
        ref = reference["diagnostics"][label]["macro"]
        for key, field, loss in (("action", "next_action", "a_mse"), ("endpoint", "endpoint", "z_mse")):
            for method in ("frozen", *MODES):
                arm = method if method == "frozen" else method+"_0"
                old = method if method == "frozen" else "joint_"+method
                check(abs(macro[key][arm]-ref[field][loss][old]) < 1.e-7, "Changed development baseline")
        all_tests = {}
        for k in ("action", "endpoint", "action_cosine", "action_cosine_moving"):
            s = macro[k]
            all_tests[k] = s["ring_1"] < s["frozen"] if k in ("action", "endpoint") else s["ring_1"] >= s["frozen"]
        output[label] = dict(macro=macro, weights=weights, checks=all_tests)
    return dict(panels=output, fork=all(all(v["checks"].values()) for v in output.values()))


def run(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    inputs, source = prior.inputs()
    ref, old = read(metric.OUTPUT), read(pairs.OUTPUT)
    check(ref["setup"] == metric.version() and ref["gpu"] == gpu and source == read(prior.OUTPUT)["inputs"]
          and old["parent"] == e1.sha256_file(metric.OUTPUT), "Unknown reference setup or device")
    manifest = versions()
    records, history, results = {}, {}, {label: {} for label in PANELS}
    CACHE.mkdir(parents=True, exist_ok=True)
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", w)
            sha = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(metric.DEVICE)
            fit = Source()
            heads, frozen = None, None
            history[str(w)] = {}
            for label in ("source", *PANELS):
                items = []
                for key, meta in sorted(inputs.items(), key=lambda r: r[1]["draw"]):
                    if meta["weight"] != w or meta["panel"] != label:
                        continue
                    check(meta["checkpoint"] == sha, "Unexpected parameters")
                    data = enc.load(key, meta)
                    row = read(frames.DEV/frames.PANELS[label][0]/f"{key}-identity.json")
                    steps = np.array(row["trace"]["live_steps"])
                    parent = ref["panels"][key]
                    if label == "source":
                        arrays, _ = metric.cell(data, steps, model, fit, True)
                        check({k: digest(x) for k, x in arrays.items()} == parent["arrays"] and
                              fit.state() == ref["weights"][str(w)]["history"][key], "Changed source fit")
                        heads, frozen = fit.state_joint()
                        history[str(w)][key] = frozen
                        print("Learned motion", key, flush=True)
                        continue
                    check(heads is not None and frozen is not None, "Need source-only estimates")
                    pred, acts = forecast(model, heads, data, len(steps))
                    reached, live = prior.masks(steps, data["plan"], data["slots"])
                    target, error = compare(key, parent, pred, acts, len(steps), reached[len(steps):],
                                            live[len(steps):])
                    values = metrics(data, steps, pred, acts, target)
                    items.append(values)
                    arrays = dict(forecast=pred, commands=acts, **values)
                    hashes = {k: digest(v) for k, v in arrays.items()}
                    path = CACHE/(key+".npz")
                    if verify or path.exists():
                        with np.load(path, allow_pickle=False) as f:
                            check(hashes == {k: digest(f[k]) for k in f.files}, "Changed motion scores")
                    else:
                        with path.open("xb") as handle:
                            np.savez_compressed(handle, **arrays)
                    records[key] = dict(panel=label, weight=w, hashes=hashes, reference_max_error=error)
                    print("Measured motion", key, flush=True)
                if label != "source":
                    check(len(items) == 6 and fit.state_joint()[1] == frozen and
                          fit.state() == ref["weights"][str(w)]["frozen"], "Unfrozen test fit")
                    results[label][str(w)] = aggregate(items, old["thresholds"][str(w)])
            del model, fit
            gc.collect()
            torch.cuda.empty_cache()
    check(len(records) == 36 and sum(map(len, history.values())) == 18 and manifest == versions(),
          "Incomplete motion comparison")
    outcome = summarize(results, ref)
    frames.save(OUTPUT, dict(scope="old_development_frozen_support", gpu=gpu, code=manifest, methods=list(NAMES),
                             thresholds=old["thresholds"], support=history, rows=records, **outcome), verify)
    print("Checked motion", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify)
