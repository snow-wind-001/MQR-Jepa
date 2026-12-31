"""Reconstruct the hidden transmission, rendered observations and common nominal plans."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_erasure_control as control
from analysis import mqr_jepa_erasure_data as camera
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_marker_response import markers
from analysis.mqr_jepa_room_excitation import diagnostic
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_actuator_stream as run


def filtered(command: np.ndarray, mode: str) -> np.ndarray:
    """Direct convolution over the unbroken request using closed-form channel taps."""
    u = np.clip(command.astype(float), -1., 1.)
    if mode == "A":
        return u.astype("f")
    if mode == "B":
        lag = np.ones(1)
    elif mode == "C":
        lag = [0., 0., 0., 0., 1.]
    elif mode == "D":
        lag = .2*np.power(.8, np.arange(len(u)))
    else:
        raise ValueError("Unknown audit mode")
    a, b = [np.convolve(v, lag)[:len(u)] for v in u.T]
    return np.clip(.4*np.stack((a-np.sqrt(3.)*b, b+np.sqrt(3.)*a), 1), -1., 1.).astype("f")


def schedule(cfg: dict, f) -> None:
    """Check exclusion at the video level without loading any reserved sensor data."""
    if cfg["pilot"]:
        check(cfg["channels"] == ["C", "D"] and len(cfg["origins"]) == 8, "Changed wiring rows")
        return
    info, sets = run.data.split(f)
    held = set(run.data.room.allocation()[1]["confirm"][:, 0])
    held.update(np.concatenate([sets[k][:, 0] for k in ("fit", "confirm", "pilot")]))
    length = f["ep_len"][:]
    ep = np.array(cfg["origins"])[:, 0]
    check(cfg["source"] == info and len(ep) == len(set(ep)) == 512 and not set(ep).intersection(held)
          and all(0 <= t < length[i]-25 for i,t in cfg["origins"]), "Invalid evaluation cohort")
    for i, expected in enumerate(("ABCDBDAC", "ADCBCADB", "BCADACBD", "CDABDCBA")):
        seen = cfg["channels"][32*i:32*i+32]
        durations = [4, 3, 5, 5, 4, 3, 4, 4]
        schedule = "".join(c*durations[(j-i)%8] for j,c in enumerate(expected))
        check("".join(seen) == schedule and all(schedule.count(c) >= 6 for c in "ABCD"),
              "Hidden condition changed")


def replay(env, f, origins, b: int, label: str, x: dict) -> tuple:
    frames, measured, motions, front, stops = [], [], [], [], []
    for j, (e, t) in enumerate(origins):
        initial = int(f["ep_offset"][e])+t
        env.reset(seed=11+4*b+j)
        env._set_state(f["proprio"][initial])
        env._set_goal_state(f["proprio"][initial+25])
        motor = filtered(x["first_request"][j], label)
        for n, v in enumerate(motor, 1):
            _, _, hit, timeout, _ = env.step(v.copy())
            p = env.agent_position.clone()
            check(not timeout and bool(hit) == bool(torch.norm(p-env.target_position)<16),
                  "Non-native or truncated transition")
            frames.append(env.render().copy())
            measured.append(p.numpy())
            motions.append(v)
            if hit:
                break
        stops.append(n)
        if not hit:
            front.append(j)
    check(np.array_equal(front, x["active"]) and np.array_equal(stops, x["stop"]), "Late/absent first event")
    return np.stack(frames), np.stack(measured), np.stack(motions)


def compare_plan(net, b: int, x: dict, phase: str, j: int) -> int:
    slot = j if phase == "first" else int(x["active"][j])
    seed = 847131 + 2*(4*b + slot) + int(phase == "second")
    initial = torch.from_numpy(x[phase+"_current"][j]).cuda()
    goal = torch.from_numpy(x["goal"][slot]).cuda()
    result = run.er.reference.official(net, initial, goal, seed)
    check(all(np.array_equal(v.numpy(), x[phase+"_"+k][j]) for k,v in result._asdict().items()),
          "Different official search output")
    return slot


def get(folder: Path, cache: Path, record: dict, b: int) -> tuple:
    tag = f"{b:03d}"
    path = folder/"batches"/(tag+".json")
    item = signed(path)
    check(record["batches"][tag] == sha(path) and item["design"] == record["design"] and item["batch"] == b,
          "Unverified sequence")
    return item, run.archive.retrieve(cache/(tag+".npz"), item["arrays"])


@torch.inference_mode()
def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args, gpu = run.options(), run.data.setup()
    net = load_pretrained(str(run.data.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
    chart = run.fit.restore("chart", 0)
    folder, cache = run.paths(args.pilot)
    record = signed(folder/"submitted.json")
    spec = read(folder/"design.json")
    check(record["design"] == sha(folder/"design.json")
          and len(record["batches"]) == len(spec["channels"]), "Missing entire batches")
    trials, first, observed = [], [], []
    with h5py.File(run.data.DB, "r", swmr=True) as f, run.native.simulator("tworoom") as env:
        check(spec == run.design(f, args.pilot, gpu), "Different acquisition")
        schedule(spec, f)
        for b, label in enumerate(spec["channels"]):
            item, x = get(folder, cache, record, b)
            origins = spec["origins"][4*b:4*b+4]
            sel = [int(f["ep_offset"][e])+t for e,t in origins]
            images = np.stack([f["pixels"][i] for i in sel+[i+25 for i in sel]])
            public = camera.independent(net, images)
            frames, pos, motor = replay(env, f, origins, b, label, x)
            check(item["history"] == dict(archive=digest(images), positions=digest(pos), signals=digest(motor),
                  frames=digest(frames)), "Mismatched transmission or camera")
            z = camera.independent(net, frames)
            check(np.array_equal(public[:4], x["first_current"]) and np.array_equal(public[4:], x["goal"])
                  and np.array_equal(z, x["z"]) and np.array_equal(x["second_current"],
                  z[x["stop"].cumsum()[x["active"]]-1]), "Replan using a nonobserved image")
            path = np.concatenate((public[:4], z))
            q = chart(torch.from_numpy(path).cuda()).cpu().numpy() * 20.
            pixels = markers(np.concatenate((images[:4], frames)))[:, :2]
            check(np.array_equal(q, x["q"]) and np.allclose(pixels, x["pixels"], rtol=0., atol=1.e-10),
                  "Wrong motion observation")
            for phase in ("first", "second"):
                control.verify_standardized(x[phase+"_mean"], x[phase+"_request"], np.asarray(spec["scale"]))
                n = len(x[phase+"_mean"])
                check(n == (4 if phase == "first" else len(x["active"])), "Insufficient planning")
                if (args.pilot or b%32 in (0, 31)) and n:
                    j = 0 if b%32==0 else n-1
                    trials.append([b, phase, compare_plan(net, b, x, phase, j)])
            first.extend(x["first_request"])
            observed.append(int(x["stop"].sum()))
    report = {str(t): diagnostic(np.stack(first), t) for t in (1, 5)}
    run.seal(folder/"audit.json", dict(submitted=sha(folder/"submitted.json"), frames=observed,
             checked_requests=trials, excitation=report), args.verify)
    print("Verified actuator histories", len(observed), len(trials))


if __name__ == "__main__":
    main()
