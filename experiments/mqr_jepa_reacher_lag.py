"""Measure which hidden actuator dynamics are identifiable at the first replan."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_control as prior
from mqr.jepa import reacher_lag as lag

native, archive, seal = prior.native, prior.archive, prior.seal
visual = prior.training.data.visual
ACTUAL = (0., .55, .82)
DEVICE = "cuda:0"


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = native.CACHE/"lag"/f"trial{pilot}"
        return root, root/"arrays"
    return native.OUT/"lag", native.CACHE/"lag"


def design(pilot: int) -> dict:
    gpu = visual.setup()
    groups = {k: v for k, v in prior.groups(pilot).items() if k.isdigit() or k == "pilot"}
    groups["dev"] = prior.groups(0)["dev"]
    check(len(groups) == (2 if pilot else 11), "Unknown lag cohorts")
    refs = {}
    episodes = []
    for name, g in groups.items():
        parent, root, _ = prior.source_paths(name)
        sig = signed(parent/"audit.json")
        check(sig["submitted"] == sha(parent/"submitted.json")
              and signed(root/"submitted.json")["plans"] == sha(root/"plans.json"), "Unverified plan")
        if name.isdigit():
            check(sig["cells"][int(name)] == sha(root/"audit.json")
                  and signed(parent/"submitted.json")["cells"][int(name)] == sha(root/"submitted.json"),
                  "Different signed panel")
        refs[name] = sha(root/"plans.json")
        episodes.extend(e for _, e, _ in g["selection"])
    check(len(episodes) == len(set(episodes)), "Overlapping lag panels")
    common = read(native.OUT/"dev/design.json")["common"]
    check(gpu == common["gpu"] and native.release() == common["release"]
          and native.native.backend.nvidia_card() == common["egl"]
          and all(v == sha(ROOT/k) for k, v in common["code"].items()), "LeWM or renderer changed")
    files = [Path(__file__), Path(prior.__file__), Path(visual.__file__), Path(lag.__file__),
             ROOT/"analysis/mqr_jepa_reacher_lag.py", ROOT/"test_mqr_jepa_reacher_lag.py",
             ROOT/"analysis/mqr_jepa_reacher_lag_protocol.md"]
    return dict(pilot=pilot, settings=sha(native.OUT/"dev/design.json"), groups=groups, refs=refs,
                scale=common["scale"], physical=list(ACTUAL), grid=list(lag.GRID),
                methods=list(lag.METHODS), gpu=gpu, files={str(p.relative_to(ROOT)): sha(p) for p in files})


def commands(raw: dict, scale: np.ndarray) -> np.ndarray:
    """Recover the entire original first plan, including the unissued tail of early hits."""
    u = prior.queue(raw["0_command"], scale)
    delivered = raw["alive"][:25]
    check(np.array_equal(u.swapaxes(0, 1)[:len(delivered)][delivered], raw["sent"][:25][delivered]),
          "First CEM queue changed")
    return u


def transmit(u: np.ndarray, a: float) -> np.ndarray:
    """Zero-initialized scalar transmission with unit steady-state response, at the request clock."""
    if (u.ndim != 2 or u.shape[1] != 2 or not len(u) or not np.isfinite(u).all() or not 0. <= a < 1.):
        raise ValueError("Invalid trajectory or unstable actuator")
    state = np.zeros(2)
    force = []
    for v in u.astype(float).clip(-1., 1.):
        state = a*state + (1.-a)*v
        force.append(state)
    return np.asarray(force)


def capture(env, data, group: dict, requests: np.ndarray, original: dict) -> tuple:
    """Diagnostic full horizon only. Record the first actual hit before continuing."""
    n = len(requests)
    frames = np.zeros((n, len(ACTUAL), 224, 224, 3), dtype=np.uint8)
    ticks = np.zeros((n, len(ACTUAL)), dtype=np.int64)
    positions = np.empty((n, len(ACTUAL), 50, 2))
    check(env.action_repeat == 2, "Command clock mismatch")
    for j, (idx, e, t) in enumerate(group["selection"]):
        check(idx == 201*e+t and np.array_equal(data["pixels"][idx], original["pixels"][j]),
              "Unexpected original frame")
        goal = data["qpos"][idx+25]
        for s, a in enumerate(ACTUAL):
            env.reset(seed=group["seed"]+j)
            env.set_state(data["qpos"][idx], data["qvel"][idx])
            check(env.env.task.target_qpos is None, "The diagnostic must not auto-reset on first hit")
            phy = env.env.physics
            for i, force in enumerate(transmit(requests[j], a)):
                for substep in range(2):
                    event = env.env.step(force.astype(env.action_spec_dtype))
                    h = i*2+substep
                    check(not event.last() and np.max(abs(phy.data.actuator_force-force)) < 1.e-12,
                          "Different or interrupted force sequence")
                    positions[j, s, h] = phy.data.qpos
                    if ticks[j, s] == 0 and (abs(phy.data.qpos-goal) < .05).all():
                        ticks[j, s] = h+1
            frames[j, s] = env.render()
    expected = np.where(original["hit"][:25].any(0), original["hit"][:25].argmax(0)+1, 0)
    rows = ticks[:, 0] == 0
    check(np.array_equal(expected, (ticks[:, 0]+1)//2) and
          np.array_equal(frames[rows, 0], original["cameras"][4, rows]), "Native A did not reproduce")
    return frames, ticks, positions


def images(net, rgb: np.ndarray) -> torch.Tensor:
    flat = rgb.reshape(-1, 224, 224, 3)
    chunks = [visual.encode(net, flat[i:i+128]) for i in range(0, len(flat), 128)]
    return torch.as_tensor(np.concatenate(chunks), device=DEVICE).reshape(*rgb.shape[:-3], 192)


def proposal(net, raw: dict, unit: torch.Tensor, reference: bool) -> tuple:
    u = commands(raw, unit.cpu().numpy())
    z = images(net, raw["pixels"])
    hypotheses = lag.histories(torch.as_tensor(u, device=DEVICE))
    predicted = lag.predict(net, z, hypotheses[:, :1] if reference else hypotheses, unit)
    return u, z, predicted


@torch.inference_mode()
def main() -> None:
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    from stable_worldmodel.wm.utils import load_pretrained
    args = prior.live.study.options()
    root, cache = paths(args.pilot)
    cfg = design(args.pilot)
    seal(root/"design.json", cfg, False)
    ref = sha(root/"design.json")
    model = load_pretrained(str(native.WEIGHTS/"weights.pt")).eval().requires_grad_(False).to(DEVICE)
    frozen = archive.hashes(model)
    units = torch.tensor(cfg["scale"], device=DEVICE, dtype=torch.float64)
    raw, record = prior.source("dev", cfg["groups"]["dev"])
    check(record == cfg["refs"]["dev"], "Different endpoint prototype source")
    _, _, calibration = proposal(model, raw, units, True)
    prototypes = calibration[:, 0].double().mean(0)
    locked = archive.retain(cache/"prototypes.npz", dict(means=prototypes.cpu().numpy(),
                            predicted=calibration[:, 0].cpu().numpy()), args.verify)
    receipts = {}
    with native.native.renderer() as gl, h5py.File(native.DATA, "r", swmr=True) as f:
        env = ReacherDMControlWrapper(task="qpos_match", seed=0)
        try:
            for k, g in cfg["groups"].items():
                if k == "dev":
                    continue
                path = root/"requests"/(k+".json")
                ready = path.with_suffix(".verified.json") if args.verify else path
                if not (args.resume and ready.exists()):
                    raw, record = prior.source(k, g)
                    check(record == cfg["refs"][k], "Different native plan")
                    u, z, expected = proposal(model, raw, units, False)
                    rgb, times, positions = capture(env, f, g, u, raw)
                    observed = images(model, rgb)
                    scores = torch.stack([lag.scores(z, expected, frame, prototypes)
                                          for frame in observed.unbind(1)], 1)
                    x = dict(requests=u, ticks=times, positions=positions, measured=observed.cpu().numpy(),
                             start=z.cpu().numpy(), expected=expected.cpu().numpy(), scores=scores.cpu().numpy())
                    check(all(np.isfinite(v).all() for v in x.values()), "Nonfinite observation")
                    saved = archive.retain(cache/(k+".npz"), x, args.verify)
                    seal(path, dict(design=ref, key=k, rgb=digest(rgb), arrays=saved, renderer=gl["gl"]),
                         args.verify)
                row = signed(path) if args.verify else read(path)
                check(row["design"] == ref and row["key"] == k, "Stale lag batch")
                receipts[k] = sha(path)
                print("Submitted Reacher lag observations", k, flush=True)
        finally:
            env.close()
    check(cfg == design(args.pilot) and frozen == archive.hashes(model), "LeWM changed")
    seal(root/"submitted.json", dict(design=ref, model=frozen, prototypes=locked, observations=receipts),
         args.verify)


if __name__ == "__main__":
    main()
