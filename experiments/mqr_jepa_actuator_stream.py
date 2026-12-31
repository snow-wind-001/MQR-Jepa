"""Execute the same released LeWM plans under hidden TwoRoom actuator dynamics."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_control as er
from mqr.jepa import marker_response

data, fit, native = er.data, er.fit, er.native
archive, seal = fit.archive, fit.seal
OUT, CACHE = data.OUT/"actuator", data.CACHE/"actuator"
GROUP = 4
ORDERS = ("ABCDBDAC", "ADCBCADB", "BCADACBD", "CDABDCBA")
DURATIONS = (4, 3, 5, 5, 4, 3, 4, 4)
SAMPLE_SEED, CONTROL_SEED = 477113, 847131


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pilot < 0:
        p.error("Positive wiring trial numbers required")
    return args


def paths(pilot: int, label: str = "observations") -> tuple[Path, Path]:
    if pilot:
        root = CACHE/f"trial{pilot}"/label
        return root, root/"arrays"
    return OUT/label, CACHE/label


def environments(pilot: int) -> list[str]:
    if pilot:
        return ["C", "D"]
    return [k for i, path in enumerate(ORDERS)
            for k, n in zip(path, np.roll(DURATIONS, i), strict=True) for _ in range(n)]


def allocation(f, pilot: int) -> tuple:
    info, splits = data.split(f)
    if pilot:
        return splits["pilot"][:8].tolist(), info
    previous = data.room.allocation()[1]
    excluded = set(previous["confirm"][:, 0])
    for key in ("fit", "pilot", "confirm"):
        excluded.update(splits[key][:, 0])
    lengths = f["ep_len"][:].astype(np.int64)
    pool = np.array([j for j, n in enumerate(lengths) if j not in excluded and n >= 26], dtype=np.int64)
    check(len(pool) == 624, "Changed eligible origins")
    rng = np.random.default_rng(SAMPLE_SEED)
    episodes = rng.permutation(pool)[:512]
    starts = rng.integers(0, lengths[episodes]-25)
    return np.c_[episodes, starts].tolist(), info


def design(f, pilot: int, gpu: str) -> dict:
    origins, info = allocation(f, pilot)
    path = fit.folders(0, 0)[0]
    parent = signed(path/"audit.json")
    solver = data.CACHE/"planner1"
    cfg = read(solver/"design.json")
    check(parent["models"]["chart"]["file"] == sha(path/"chart.json")
          and read(path/"design.json")["partition"] == info
          and signed(solver/"audit.json")["design"] == sha(solver/"design.json")
          and cfg["gpu"] == gpu and cfg["releases"] == er.reference.libs()
          and all(sha(ROOT/k) == v for k,v in cfg["src"].items()), "Unverified model")
    refs = (Path(__file__), Path(native.__file__), Path(marker_response.__file__), Path(data.__file__),
            Path(er.__file__), Path(fit.__file__), ROOT/"analysis/mqr_jepa_actuator_stream.py",
            ROOT/"analysis/mqr_jepa_actuator_stream_protocol.md", ROOT/"test_mqr_jepa_actuator_stream.py",
            ROOT/"analysis/mqr_jepa_erasure_control.py", ROOT/"analysis/mqr_jepa_erasure_data.py",
            ROOT/"analysis/mqr_jepa_marker_response.py", ROOT/"analysis/mqr_jepa_room_excitation.py")
    channels = environments(pilot)
    check(len(origins) == GROUP*len(channels), "Wrong arm count")
    return dict(gpu=gpu, pilot=pilot, origins=origins, channels=channels, seed=CONTROL_SEED, source=info,
                solver=sha(solver/"audit.json"), chart=sha(path/"audit.json"), weights=data.release(),
                scale=data.units(f).tolist(), code={str(p.relative_to(ROOT)):sha(p) for p in refs})


def applied(commands: np.ndarray, regime: str) -> np.ndarray:
    """Environment-only causal transducer over the whole prefix, preserving its boundary."""
    if (commands.ndim != 2 or commands.shape[1] != 2 or not len(commands)
            or not np.isfinite(commands).all() or regime not in ("A", "B", "C", "D")):
        raise ValueError("Invalid actuator trace")
    u = np.clip(commands, -1., 1.).astype(float)
    if regime == "A":
        return u.astype("f")
    if regime == "C":
        u = np.vstack((np.zeros((4, 2)), u))[:len(u)]
    if regime == "D":
        velocity = np.zeros(2)
        for j, x in enumerate(u):
            velocity = .8*velocity + .2*x
            u[j] = velocity
    angle = np.pi/3
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return np.clip(.8*(u @ rot.T), -1., 1.).astype("f")


def solve(planner, slots, stage, z, target, scale) -> er.Issued:
    """Shared public optimizer with reproducible per-slot noise."""
    check(z.shape == target.shape == (len(slots), 192), "Missing visual codes")
    plans = [planner.solve(torch.from_numpy(x).cuda(), torch.from_numpy(g).cuda(),
                           CONTROL_SEED+2*int(i)+stage) for i,x,g in zip(slots, z, target, strict=True)]
    if plans:
        mean, std, cost = [torch.stack(v).cpu().numpy() for v in zip(*plans)]
        command = inverse_transform(mean, scale)
    else:
        mean = np.empty((0, 5, 10), np.float32)
        std, cost, command = mean.copy(), np.empty(0, np.float32), np.empty((0, 25, 2), np.float32)
    return er.Issued(z, mean, std, cost, command)


def gather(env, f, origins: list, indices: np.ndarray, requests: np.ndarray, actuator: str) -> tuple:
    """Record only images up to and including the first terminal observation."""
    frames, live, stops, positions, signals = [], [], [], [], []
    for j, (i, pair, u) in enumerate(zip(indices, origins, requests, strict=True)):
        native.reset(env, "tworoom", native.initial("tworoom", f, pair), 11, int(i))
        applied_actions = applied(u, actuator)
        obs, trace = [], []
        for action in applied_actions:
            _, _, hit, timeout, _ = env.step(action.copy())
            check(not timeout, "Unexpected early time limit")
            obs.append(env.render().copy())
            trace.append(env.agent_position.numpy().copy())
            if hit:
                break
        if not hit:
            live.append(j)
        stops.append(len(trace))
        positions.extend(trace)
        signals.extend(applied_actions[:len(trace)])
        frames.extend(obs)
    return (np.array(live, np.int64), np.array(stops, np.int64), np.stack(frames),
            np.stack(positions), np.stack(signals))


def source_frames(f, origins: list) -> np.ndarray:
    return np.stack([f["pixels"][int(f["ep_offset"][e])+t+d] for d in (0, 25) for e,t in origins])


def collect(env, f, net, chart, planner, spec: dict, batch: int) -> tuple[dict, dict]:
    slots = np.arange(batch*GROUP, (batch+1)*GROUP)
    origins = spec["origins"][slots[0]:slots[-1]+1]
    rgb = source_frames(f, origins)
    z, goal = np.split(data.encode(net, rgb), 2)
    scale = np.asarray(spec["scale"])
    first = solve(planner, slots, 0, z, goal, scale)
    active, stop, frames, pos, motor = gather(env, f, origins, slots, first.request,
                                              spec["channels"][batch])
    # Always use padded inference. This occurs only after the entire first queue was executed.
    code = data.encode(net, frames)
    last = stop.cumsum()-1
    front = code[last[active]]
    second = solve(planner, slots[active], 1, front, goal[active], scale)
    camera = np.concatenate((rgb[:GROUP], frames))
    visual = torch.from_numpy(np.concatenate((z, code))).cuda()
    coordinates = 20.*chart(visual).cpu().numpy()
    markers = marker_response.detect(camera)[:, :2].copy()
    arrays = dict(**first.pack("first"), **second.pack("second"), goal=goal, active=active,
                  stop=stop, z=code, q=coordinates, pixels=markers)
    check(len(frames) <= data.BATCH and np.isfinite(coordinates).all(), "Missing physical inputs")
    audit = dict(archive=digest(rgb), positions=digest(pos), signals=digest(motor), frames=digest(frames))
    return arrays, audit


@torch.inference_mode()
def main() -> None:
    args = options()
    gpu = data.setup()
    folder, cache = paths(args.pilot)
    net, chart = data.model(), fit.restore("chart", 0)
    planner = er.cem.Planner(net)
    with h5py.File(data.DB, "r", swmr=True) as f, native.simulator("tworoom") as env:
        config = design(f, args.pilot, gpu)
        seal(folder/"design.json", config, False)
        stamp, items = sha(folder/"design.json"), {}
        for b in range(len(config["channels"])):
            tag = f"{b:03d}"
            file = folder/"batches"/(tag+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            if args.resume and ready.exists():
                r = signed(file) if args.verify else read(file)
                check(r["design"] == stamp and r["batch"] == b, "Changed environment")
                archive.retrieve(cache/(tag+".npz"), r["arrays"])
            else:
                values, history = collect(env, f, net, chart, planner, config, b)
                sig = archive.retain(cache/(tag+".npz"), values, args.verify)
                seal(file, dict(batch=b, design=stamp, arrays=sig, history=history), args.verify)
                print("Submitted actuator observations", tag, flush=True)
            items[tag] = sha(file)
        check(config == design(f, args.pilot, gpu), "Changed dependencies")
        seal(folder/"submitted.json", dict(design=stamp, batches=items), args.verify)


if __name__ == "__main__":
    main()
