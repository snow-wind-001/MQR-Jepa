"""Run one chosen neural control branch per P0 decision, without outcome tables.

Frozen JEPA features are prepared separately. Only the simulator accesses
the hidden goal. Feedback for the online learner is returned after stopping.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_neural_memory as learn
from mqr.jepa.innovation_memory import Decision, InnovationBasis
from mqr.jepa.innovation_reference import ConfirmedMemory, ResidualReference

options, base = learn.options, learn.base
low = options.low
OUT = low.OUT / "live"
CACHE = low.CACHE / "live"
METHOD = "tracking"
SEEDS = options.SEEDS


def sources(seed: int) -> dict:
    result = {**low.sources(), **learn.stable.code()}
    for path in (Path(__file__), Path(options.__file__), ROOT/"analysis/mqr_jepa_neural_live_protocol.md",
                 low.starts.paths(seed)[1], base.tape.paths(base.tape.TAPES, seed)[1]):
        result[str(path.relative_to(ROOT))] = sha256(path.read_bytes()).hexdigest()
    return result


def features(seed: int) -> tuple[dict, dict]:
    """Materialize whitelisted observations only. The old outcome members remain unopened."""
    path, receipt = base.tape.paths(base.tape.TAPES, seed)
    meta = read(receipt)
    blocks = meta["blocks"]
    check(meta["seed"] == seed and len(blocks) == 21 and blocks[base.SOURCE]["n"] == 96,
          "Incomplete frozen input")
    selected = {}
    with np.load(path, allow_pickle=False) as data:
        for stage in blocks:
            for channel in ("encoder", "innovation", "offsets"):
                k = stage+"."+channel
                v = data[k]
                check(base.tape.array_digest(v) == meta["array_sha256"][k], "Stale frozen input")
                selected[k] = v
    return selected, {"idle": meta["idle"], "backbone": meta["backbone"]}


def prepare(seed: int, verify: bool) -> None:
    """Restore the unsupervised centering and whitening using unlabeled source alone."""
    data, meta = features(seed)

    def source(name: str) -> np.ndarray:
        return np.concatenate([v[1:] for v in base.episodes(data, base.SOURCE, name)])

    ref = ResidualReference.fit(source("encoder"), source("innovation"), device="cuda:0")
    basis = InnovationBasis.fit(learn.stable.corrected(ref, data, base.SOURCE, METHOD), meta["idle"])
    calibration = dict(seed=seed, sources=sources(seed), observations=meta,
                       reference={k: v.tolist() for k, v in vars(ref).items()},
                       center=basis.center.tolist(), matrix=basis.matrix.tolist(), spectrum=list(basis.spectrum))
    low.write(OUT/f"source-{seed}.json", calibration, verify)
    print("SOURCE", seed, meta["backbone"][:12], flush=True)


def observations(seed: int) -> dict:
    x, meta = features(seed)
    fit = read(OUT/f"source-{seed}.json")
    check(fit["observations"] == meta and fit["sources"] == sources(seed) and fit["seed"] == seed,
          "Wrong history calibration")
    ref = ResidualReference(**{k: np.asarray(v) for k, v in fit["reference"].items()})
    basis = InnovationBasis(np.asarray(fit["center"]), np.asarray(fit["matrix"]),
                            meta["idle"], tuple(fit["spectrum"]))
    stream = {}
    for name in {k.split(".")[0] for k in x} - {base.SOURCE}:
        stream[name] = [basis.encode(v) for v in learn.stable.corrected(ref, x, name, METHOD)]
    return stream


class ChosenPlant:
    """Keep one MuJoCo instance. No precomputed outcomes are accessible here."""

    def __init__(self, model, fields: list[str]):
        self.model = model
        self.fields = fields
        self.env = low.starts.environment()

    @torch.inference_mode()
    def execute(self, block: dict, index: int, side: int) -> dict:
        if side not in (-1, 1):
            raise ValueError("Commit one binary choice first")
        command = np.zeros((low.STEPS, 2), np.float32)
        states = np.zeros((low.BATCH, 23), np.float32)
        signs = torch.ones(low.BATCH)
        signs[0] = side
        states[0] = low.init(self.env, block, index, self.fields)
        visible = block["obs_goal_xy"][index:index+1]
        previous = None
        contact = delivered = wall = success = False
        for t in range(low.STEPS):
            low.policy.assert_neutral(states[:1], visible)
            u, previous = self.model.step(torch.from_numpy(states), signs, previous, "jepa")
            v = u[0].numpy()
            check(np.isfinite(v).all() and float(v @ v) < 1.00001, "Invalid command")
            command[t] = v
            obs, info = self.env.step_physics(v)
            states[0] = obs[:23]
            contact |= bool(info["pusher_cube_contact"])
            wall = bool(info["contact_violation"])
            if wall:
                delivered = False
                break
            distance = (obs[4] - visible[0, 0])**2 + (obs[5] - .28*side)**2
            delivered |= bool(contact and distance <= .089**2)
            if info["reached"]:
                success = True
                break
        low.policy.assert_neutral(states[:1], visible)
        return dict(success=success, delivered=delivered, wall=wall, contact=contact,
                    duration=t+1, actions=command)


def phase(plant: ChosenPlant, physical: dict, inputs: list[np.ndarray], bank: ConfirmedMemory,
          order_seed: int | None) -> tuple[dict, dict]:
    """Training commits before execution. Frozen tests commit the entire panel first."""
    n = len(inputs)
    start = bank.fingerprint()
    choices: list[Decision] = []
    responses = []
    records = []
    if order_seed is not None:
        order = np.random.default_rng(order_seed).permutation(n)
        fixed = {i: bank.decide(inputs[i]) for i in order}
        choices = [fixed[i] for i in range(n)]
    for i in range(n):
        if order_seed is None:
            choices.append(bank.decide(inputs[i]))
        d = choices[i]
        outcome = plant.execute(physical, i, d.side)
        responses.append((outcome["success"], outcome["delivered"]))
        if order_seed is None:
            bank.observe(d, success=outcome["success"], delivered=outcome["delivered"])
        records.append(outcome)
    end = bank.fingerprint()
    check(order_seed is None or start == end, "Frozen test changed live state")
    data = {k: np.stack([v[k] for v in records]) for k in records[0]}
    data["duration"] = data["duration"].astype(np.int16)
    summary = base.summarize(choices, responses)
    summary.update(before=start, after=end, order_seed=order_seed, steps=int(data["duration"].sum()),
                   walls=int(data["wall"].sum()), readers={str(s.uid): s.reader.digest() for s in bank.slots},
                   sha256={k: base.tape.array_digest(v) for k, v in data.items()})
    return summary, data


def run(seed: int, verify: bool) -> None:
    """No exposure to stored decisions or their results until a separate verification pass."""
    infile = OUT/f"source-{seed}.json"
    dest = OUT/f"chosen-{seed}.json"
    cache = CACHE/f"chosen-{seed}.npz"
    if not verify and (dest.exists() or cache.exists()):
        raise FileExistsError("Preserve prior live actions")
    before = sources(seed)
    streams = observations(seed)
    snapshots, meta = low.starts.load(seed)
    model = options.frozen(seed, "jepa")
    key = model.fingerprint()
    plant = ChosenPlant(model, meta["fields"])
    payload, items = {}, {}
    for k, (suite, phases) in enumerate(base.STAGES.items()):
        bank = ConfirmedMemory()
        for i, (stage, probes) in enumerate(phases):
            def block(kind: str, label: str, name: str, j: int | None):
                tag = ".".join([suite, kind, label])
                order = 1000*seed + 100*k + 10*i + j if j is not None else None
                check((meta["blocks"][name]["split"] == "train") == (order is None), "Wrong update boundary")
                data = low.subset(snapshots, name)
                check(len(streams[name]) == len(data["init_qpos"]), "Missing observation")
                row, traces = phase(plant, data, streams[name], bank, order)
                items[tag] = dict(row, block=name)
                payload.update({tag+"."+field: v for field, v in traces.items()})
                print(seed, tag, row["n"], row["hits"], row["steps"], flush=True)

            if stage.endswith("_revisit"):
                block("before_feedback", stage, probes[0], 9)
            block("train", stage, stage, None)
            for j, probe in enumerate(probes):
                block("tests", probe, probe, j)
    check(len(items) == 22 and before == sources(seed) and key == model.fingerprint(),
          "Missing stages or base changed")
    result = dict(scope="chosen_single_neural_execution", seed=seed, model=key, sources=before,
                  source_file=sha256(infile.read_bytes()).hexdigest(), blocks=items,
                  executions=sum(v["n"] for v in items.values()), steps=sum(v["steps"] for v in items.values()))
    if verify:
        with np.load(cache, allow_pickle=False) as handle:
            check(set(handle) == set(payload) and all(
                base.tape.array_digest(handle[k]) == base.tape.array_digest(v) for k, v in payload.items()),
                "Different selected actions")
    else:
        CACHE.mkdir(exist_ok=True, parents=True)
        with cache.open("xb") as output:
            np.savez(output, **payload)
    low.write(dest, result, verify)
    print("CHOSEN", seed, result["executions"], result["steps"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run"))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command == "prepare":
        low.bind()
    for seed in args.seeds:
        (prepare if args.command == "prepare" else run)(seed, args.verify)
