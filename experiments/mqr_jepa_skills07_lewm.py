"""Matched LeWM Reacher at the second and final camera decision.

All arms reuse exactly the same two CEM solves. Validate the entire native
prefix and restore the real task for each subsequent queue. Only the evaluator
sees true states, target poses, termination results and previously stored scores.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import sha256
from importlib import import_module
import json
from math import comb
from pathlib import Path

import h5py
import numpy as np
import torch

from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_lewm_reacher as native
from mqr.jepa.skills07_lewm import CameraTransfer, compensate

ROOT = Path(__file__).resolve().parents[1] / "analysis/skill_checkpoints/lewm07"
ORDER = ("dev", *map(str, range(10)), "public")
LEGACY = ("original", "frozen", "ring", "endpoint", "camera")
ARMS = LEGACY + ("dynamic", "readout_only")
LEGACY_DIGEST = "45dace950dfee22e8b3678a6f278469d09ac3768c9f8800cd1151a041c4a7880"


def verify_layout(manifest: dict) -> None:
    e, t = np.divmod(np.arange(2010000), 201)
    expected = native.partition(e, t, np.full(10000, 201))
    seen = set()
    for name in ORDER:
        panel = manifest["panels"][name]
        rows = np.asarray(panel["rows"])
        if name in ("public", "dev"):
            check(np.array_equal(expected[name][:, 0], rows) and panel["seed"] == native.SEEDS[name],
                  "Wrong release selection or dev seed")
        else:
            check(panel["seed"] == 770964+101*int(name), "Wrong additional solver stream")
        ids = set(rows//201)
        check(len(rows) == len(ids) == 50 and not seen.intersection(ids) and (rows >= 0).all()
              and (rows < len(e)).all() and (rows % 201 <= 175).all(), "Invalid or reused source")
        seen.update(ids)


def verify_world(raw: dict, panel: dict) -> None:
    signatures = {k: digest(v) for k, v in raw.items()}
    check(sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest() == panel["world"],
          "Native world, solver state or release output changed")


def release(manifest: dict) -> dict:
    record = manifest["release"]
    check(record["repo"] == "quentinll/lewm-reacher" and
          record["revision"] == "62adae4b71dc474ddf8f794c476ebfe737a743ca", "Wrong release")
    for name in ("weights.pt", "config.json"):
        check(native.sha(native.WEIGHTS / name) == record["files"][name]["sha256"], "Changed weights")
    for name in ("stable_worldmodel.envs.dmcontrol.reacher",
                 "stable_worldmodel.envs.dmcontrol.dmcontrol",
                 "stable_worldmodel.envs.dmcontrol.custom_tasks.reacher"):
        check(native.sha(Path(import_module(name).__file__)) == manifest["libs"][name],
              "Changed public benchmark code")
    return record


@torch.inference_mode()
def regenerate(mode: str) -> None:
    """Rebuild identical unmodified CEM decisions if the local caches are absent."""
    from sklearn.preprocessing import StandardScaler
    manifest = read(ROOT / "manifest.json")
    verify_layout(manifest)
    native.base.released.visual.setup()
    native.native.backend.nvidia_card()
    release(manifest)
    for file, fingerprint in manifest["reference"].items():
        check(native.sha(native.ROOT / file) == fingerprint, "Wrong upstream script")
    upstream = native.base.source()
    cfg = native.config("public")
    data = upstream.get_dataset(cfg, "reacher")
    actions = data.get_col_data("action")
    scale = StandardScaler().fit(actions[~np.isnan(actions).any(axis=1)])
    check(np.array_equal([scale.mean_, scale.scale_], manifest["scale"]), "Wrong action standardization")
    net = upstream.swm.wm.utils.load_pretrained(cfg.policy).eval().requires_grad_(False).cuda()
    net.interpolate_pos_encoding = True
    for name in ORDER if mode == "all" else ("public",):
        panel = manifest["panels"][name]
        cfg.seed = panel["seed"]
        check(cfg.solver.seed == cfg.seed, "Wrong CEM stream")
        selection = [[i, i//201, i % 201] for i in panel["rows"]]
        model = native.base.Recorder(net, "original", torch.ones(25, dtype=torch.float64, device="cuda:0"))
        # A previously verified shared renderer is optional. The original World
        # allocates one GL context per env and can require more device memory.
        verified = native.native.backend.output("nvidia").exists()
        with native.native.renderer() if verified else nullcontext():
            raw = native.base.collect(upstream, cfg, data, scale, dict(selection=selection), model)
        verify_world(raw, panel)
        folder = native.CACHE / ("repeat" if name.isdigit() else "") / name
        native.archive.retain(folder / "world.npz", raw, False)
        print("Verified native World", name, flush=True)


def cached(name: str, panel: dict) -> dict:
    folder = native.CACHE / ("repeat" if name.isdigit() else "") / name
    with np.load(folder / "world.npz", allow_pickle=False) as f:
        raw = {k: f[k] for k in f.files}
    verify_world(raw, panel)
    return raw


def queue(raw: dict, learner: CameraTransfer, scale: np.ndarray) -> tuple:
    """Expose only the released current and predicted codes, own commands and current RGB."""
    live = np.flatnonzero(raw["alive"][25])
    check(len(live) and raw["alive"][:25, live].all(), "Wrong replan mask")
    issued = raw["sent"][:25, live].swapaxes(0, 1).copy()
    path = raw["0_path"][live, 1:].copy()
    measured = raw["1_path"][:, 1].copy()
    rgb = raw["cameras"][4, live].copy()
    nominal = raw["1_command"].copy().reshape(len(live), 25, 2)
    nominal *= scale[1]
    nominal += scale[0]
    check(np.array_equal(nominal[:, 0], raw["sent"][25, live]), "Wrong native units")
    plans = learner.plan(path, measured, issued, nominal)
    # The instantaneous camera control uses the image that is a delayed
    # training target for the learned arms. All learned decisions are now locked.
    errors, target, ok = learner.observe(rgb)
    plans.update(original=nominal, camera=compensate(issued, nominal, np.where(ok, target, 0.)))
    for k in ARMS:
        check(np.array_equal(plans[k][:, 5:], nominal[:, 5:])
              and np.linalg.norm(plans[k]-nominal, axis=2).max() <= .120001, "Invalid revision")
    return live, plans, rgb, errors, int(ok.sum())


def execute(env, data, panel: dict, raw: dict, live: np.ndarray, plans: dict) -> tuple:
    """Real MuJoCo branches. Actor-independent prefixes and equal full queues are shared."""
    hit = np.zeros((len(ARMS), 50), dtype=int)
    slots = dict(zip(live.tolist(), range(len(live)), strict=True))
    for i, idx in enumerate(panel["rows"]):
        state, velocity, goal = data["qpos"][idx], data["qvel"][idx], data["qpos"][idx+25]
        seen = {}
        first = raw["sent"][:25, i]
        for j, name in enumerate(ARMS):
            u = np.vstack((first, plans[name][slots[i]])) if i in slots else first
            key = u.tobytes()
            if key not in seen:
                env.reset(seed=panel["seed"]+i)
                env.set_state(state, velocity)
                env.set_target_qpos(goal)
                for t, request in enumerate(u, 1):
                    _, _, done, truncated, _ = env.step(request.copy())
                    check(not truncated, "Early timeout")
                    if done:
                        break
                check(done or t == 50, "Incomplete execution")
                seen[key] = t if done else 0
            hit[j, i] = seen[key]
    native_hit = np.where(raw["success"], raw["hit"].argmax(0)+1, 0)
    check(np.array_equal(hit[0], native_hit) and
          np.array_equal(np.where(hit <= 25, hit, 0), np.broadcast_to(
              np.where(native_hit <= 25, native_hit, 0), hit.shape)), "Wrong original or causal prefix")
    return hit


def counts(hit: np.ndarray, main: str = "ring") -> dict:
    """Exact paired comparisons are conditional on the incoming frozen state."""
    rows = {}
    primary = hit[ARMS.index(main)] > 0
    for k, v in zip(ARMS, hit, strict=True):
        ok = v > 0
        saved, lost = int((primary & ~ok).sum()), int((ok & ~primary).sum())
        n = saved+lost
        p = min(1., 2*sum(comb(n, j) for j in range(min(saved, lost)+1))/2**n)
        rows[k] = dict(success=int(ok.sum()), steps=int(np.where(ok, v, 50).sum()),
                       **{main+"_saved": saved, main+"_lost": lost}, p_two=p)
    return rows


def legacy_digest(result: dict) -> str:
    """Check all old outcomes, command hashes, measurements and learned readouts."""
    legacy = {k: result[k] for k in ("release", "layout", "order", "incoming")}
    legacy["support_success"] = {k: result["support_success"][k] for k in LEGACY}
    legacy["batches"] = {}
    for name, row in result["batches"].items():
        panel = {k: row[k] for k in ("rows", "active", "usable", "rounds", "preceding_examples")}
        for k in ("counts", "proxy_sse", "queues", "changed_first_vs_ring"):
            panel[k] = {m: v for m, v in row[k].items() if m in LEGACY}
        panel["hit"] = row["legacy_hit"]
        legacy["batches"][name] = panel
    return sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def evaluate() -> dict:
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    torch.set_num_threads(1)
    manifest = read(ROOT / "manifest.json")
    verify_layout(manifest)
    record = release(manifest)
    learner = CameraTransfer()
    env = ReacherDMControlWrapper(task="qpos_match", seed=0)
    details, hits = {}, []
    try:
        with h5py.File(native.DATA, "r", swmr=True) as data:
            for name in ORDER:
                spec = manifest["panels"][name]
                raw = cached(name, spec)
                live, plans, rgb, errors, usable = queue(raw, learner, np.array(manifest["scale"]))
                signature = {k: digest(v) for k, v in plans.items()}
                hit = execute(env, data, spec, raw, live, plans)
                check(signature == {k: digest(v) for k, v in plans.items()}, "Plan mutated during evaluation")
                changed = {k: int((v[:, 0] != plans["ring"][:, 0]).any(1).sum()) for k, v in plans.items()}
                row = dict(rows=50, active=len(live), usable=usable, rounds=30*(50+len(live)),
                           preceding_examples=learner.learners["ring"].count, proxy_sse=errors,
                           queues=signature, hit=digest(hit), changed_first_vs_ring=changed, counts=counts(hit))
                row.update(legacy_hit=digest(hit[:len(LEGACY)]), usage=learner.usage,
                           dynamic_vs=counts(hit, "dynamic"), changed_first_vs_dynamic={
                               k: int((v[:, 0] != plans["dynamic"][:, 0]).any(1).sum())
                               for k, v in plans.items()})
                details[name] = row
                print(name, row["preceding_examples"], {k: v["success"] for k, v in row["counts"].items()},
                      flush=True)
                hits.append(hit)
                gate = learner.local.gate
                before = len(gate.regions)
                seen = sum(r.seen for r in gate.regions)
                submitted = usable if name != "public" else 0
                if name != "public":
                    learner.settle(rgb)
                routed = sum(r.seen for r in gate.regions) - seen
                rejected = submitted - routed
                check(0 <= routed <= submitted and (not rejected or len(gate.regions) == gate.capacity),
                      "Local feedback accounting mismatch")
                check(name != "public" or learner.learners["ring"].count == row["preceding_examples"],
                      "Public batch fed back")
                row["local_feedback"] = dict(prototypes_before=before, prototypes_after=len(gate.regions),
                                             submitted=submitted, routed=routed, capacity_rejected=rejected,
                                             missing=len(live)-usable, held_out=usable-submitted)
    finally:
        env.close()
    result = dict(release=record["revision"], layout=sha256((ROOT / "manifest.json").read_bytes()).hexdigest(),
                order=list(ORDER), batches=details, support_success={
                    k: int(np.count_nonzero(v)) for k, v in zip(ARMS, np.column_stack(hits[:-1]), strict=True)},
                incoming={k: dict(gram=digest(v.gram), rhs=digest(v.rhs),
                                  ridge_bytes=v.gram.nbytes+v.rhs.nbytes) for k, v in learner.learners.items()})
    result["legacy_digest"] = legacy_digest(result)
    check(result["legacy_digest"] == LEGACY_DIGEST, "The five archived arms changed")
    gate = learner.local.gate
    result["admission"] = dict(radius=gate.radius, capacity=gate.capacity, support=gate.support,
                               validation=gate.validation, events=learner.local.events,
                               regions=[dict(status=r.status, seen=r.seen, support=len(r.support),
                                             validation=len(r.validation), center=digest(r.center))
                                        for r in gate.regions])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "continual.json")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--regenerate", choices=("public", "all"))
    args = parser.parse_args()
    if args.regenerate:
        regenerate(args.regenerate)
        return
    result = evaluate()
    if args.verify:
        check(read(args.out) == result, "Changed results")
    else:
        with args.out.open("x") as handle:
            json.dump(result, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")


if __name__ == "__main__":
    main()
