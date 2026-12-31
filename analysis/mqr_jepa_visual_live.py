"""Validate learned Reacher decisions against committed controls or new physical executions."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_visual_control as reference
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_live as run


def load(root: Path, cache: Path, s: dict, label: str) -> tuple:
    path = root/"runs"/(label+".json")
    item = signed(path)
    check(item["label"] == label and item["design"] == s["design"] and sha(path) == s["runs"][label],
          "Unmatched live result")
    return run.archive.retrieve(cache/(label+".npz"), item["arrays"]), item


def validate(trace: dict, group: dict, item: dict, scale: np.ndarray, parameters: dict | None) -> dict:
    """Check commands from the original nominal planner and a NumPy recurrence."""
    n = len(group["selection"])
    first = np.where(trace["success"], trace["hit"].argmax(0)+1, 0)
    durations = np.where(first > 0, first, 50)
    active = np.arange(durations.max())[:, None] < durations
    ids = np.flatnonzero(durations > 25)
    check(np.array_equal(active, trace["alive"]) and np.array_equal(trace["success"], trace["hit"].any(0))
          and len(first) == n and item["rounds"] == 30*(n+len(ids)) and item["state_bytes"] == n*4825,
          "Incorrect timing, call budget or episode storage")
    u = trace["mean_0"].copy().reshape(n, 25, 2)
    u *= scale[1]
    u += scale[0]
    h = np.where(np.arange(25)[None, :, None] < durations[:, None, None], u, 0.)
    check(np.array_equal(trace["history"], h), "Unexecuted history")
    sent = np.zeros((n, 50, 2), dtype=np.float32)
    sent[:, :25] = h
    computed = np.zeros((n, 2))
    if len(ids):
        if parameters is not None:
            x = dict(start=trace["path_0"][ids, 0].astype(float),
                     measured=trace["path_1"][:, 0].astype(float),
                     prediction=trace["path_0"][ids, 1:].astype(float), commands=h[ids].astype(float))
            computed[ids] = reference.independent.prior(x, parameters, "ring", "ring")["residual"]
        late = trace["mean_1"].copy().reshape(len(ids), 25, 2)
        late *= scale[1]
        late += scale[0]
        stored = trace["impulse"][ids]
        delta = stored/np.maximum(5., np.linalg.norm(stored, axis=1, keepdims=True)/.12)
        late[:, :5] = late[:, :5].astype(float)-delta[:, None]
        sent[ids, 25:] = late
    discrepancy = float(abs(trace["impulse"]-computed).max())
    check(discrepancy < .0001 and (parameters is not None or not trace["impulse"].any())
          and np.array_equal(sent.swapaxes(0, 1)[:len(active)][active], trace["sent"][active]),
          "Different motor estimates or live requests")
    return dict(rows=n, actions=int(active.sum()), first=first.tolist(), success=int((first > 0).sum()),
                survivors=len(ids), solves=n+len(ids), candidates=item["rounds"]*300,
                max_error=discrepancy, state_bytes=item["state_bytes"])


def earlier(k: str, pilot: int, group: dict, name: str, trace: dict, report: dict) -> None:
    """Only after both live passes, open the prior independently executed branch."""
    key = int(bool(pilot))
    world, stamp = run.prior.source(k, group)
    control, cache = run.prior.paths(key)
    path, cert = control/"plans"/(k+".json"), control/"checks"/(k+".json")
    source, audit = signed(path), signed(cert)
    summary = signed(control/"audit.json")
    check(summary["checks"][k] == sha(cert) and source["parent"] == stamp and audit["plan"] == sha(path)
          and signed(control/"submitted.json")["panels"][k] == sha(path), "Different prior branch")
    recorded = run.archive.retrieve(cache/(k+"-execution.npz"), audit["trace"])
    i = summary["names"].index(name)
    planned = run.archive.retrieve(cache/(k+".npz"), source["arrays"])
    check(np.array_equal(recorded["first"][i], report["first"]) and
          np.array_equal(recorded["sent"][i].swapaxes(0, 1)[:len(trace["alive"])], trace["sent"])
          and np.array_equal(trace["impulse"][planned["slots"]], planned["residual"][i]),
          "Previously dispatched commands or hit times differ")
    for stage in range(1+int(bool(report["survivors"]))):
        check(np.array_equal(trace[f"mean_{stage}"], world[f"{stage}_command"]) and
              np.array_equal(trace[f"path_{stage}"], world[f"{stage}_path"][:, 1:]), "Changed native plan")


def physics(env, f, trace: dict, group: dict, verify: bool, report: dict) -> None:
    """Replay each actually issued request, separately checking both internal motor steps."""
    for i, (idx, e, t) in enumerate(group["selection"]):
        check(t in range(176) and idx == e*201+t and f["ep_offset"][e]+t == idx, "Wrong start")
        init = f["qpos"][idx], f["qvel"][idx], f["qpos"][idx+25]
        active = trace["alive"][:, i]
        first, _, _, _ = reference.integrate(env, init, group["seed"]+i, trace["sent"][active, i], verify)
        check(first == report["first"][i] and (first or 50) == active.sum(), "Replayed hit differs")


def primary(rows: dict, keys: list) -> dict:
    """Combine CEM redraws per episode before any bootstrap or sign flip."""
    diffs = []
    for k in keys:
        left, right = [np.asarray(rows[k+"-"+name]["first"]) > 0 for name in ("ring", "original")]
        diffs.append(left.astype(int)-right.astype(int))
    d = np.stack(diffs)
    sample = np.random.default_rng(931881).integers(0, d.shape[1], size=(10000, d.shape[1]))
    p = reference.exact(d.sum(0).tolist())
    return dict(n=d.shape[1], redraws=len(keys), by_stream=d.sum(1).tolist(), delta=float(d.mean()),
                saved=(d > 0).sum(1).tolist(), lost=(d < 0).sum(1).tolist(), p=p,
                interval=np.quantile(d.mean(0)[sample].mean(1), [.025, .975]).tolist(),
                passed=bool((d.sum(1) > 0).all() and p < .05))


def main() -> None:
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    args = run.options()
    root, cache = run.paths(args)
    cfg = run.design(args)[4]
    sub = signed(root/"submitted.json")
    check(read(root/"design.json") == cfg and sub["design"] == sha(root/"design.json")
          and set(sub["runs"]) == {k+"-"+a for k in cfg["groups"] for a in cfg["arms"]}, "Missing live policy")
    bank = run.prior.weights(int(bool(args.pilot)))[0]
    weights = run.archive.state(bank["ring"])
    comparisons = {}
    env = ReacherDMControlWrapper(task="qpos_match", seed=0)
    try:
        env.reset(seed=0)
        reference.actuators(env)
        with h5py.File(run.native.DATA, "r", swmr=True) as data:
            for k, group in cfg["groups"].items():
                raw = None
                for name in cfg["arms"]:
                    tag = k+"-"+name
                    trace, stamp = load(root, cache, sub, tag)
                    r = validate(trace, group, stamp, np.asarray(cfg["common"]["scale"]),
                                 weights if name == "ring" else None)
                    if args.pilot or args.panel == "known":
                        earlier(k, args.pilot, group, name, trace, r)
                    if raw is not None:
                        check(all(np.array_equal(trace[field], raw[field])
                                  for field in ("mean_0", "path_0", "mean_1", "path_1", "history")),
                              "Changed camera codes or nominal CEM plan")
                    physics(env, data, trace, group, args.verify, r)
                    comparisons[tag] = r
                    raw = trace
                    print("Checked live visual Reacher", tag, flush=True)
    finally:
        env.close()
    effect = primary(comparisons, list(cfg["groups"])) if args.panel == "extra" and not args.pilot else None
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), comparisons=comparisons, primary=effect),
             args.verify)


if __name__ == "__main__":
    main()
