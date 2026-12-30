"""Prequential memory decisions on reconstructed P0 development observations.

The learning interface sees a prefix, one final query, and (only after a
committed training decision) the physical outcome of the chosen side. The
frozen evaluation is permuted separately from the original pair ordering.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_innovation_tape as tape
from mqr.jepa.innovation_memory import AddressMemory, Decision, InnovationBasis
from mqr.jepa.route_a_p0_memory import DEV_SEEDS, T2_DELAYS, T3_PHASES

DEST = tape.BASE.parent / "innovation"
SOURCE = "ambient_full_circle"
ARMS = {
    "ring": ("innovation", {}),
    "preallocated": ("innovation", {"reserve": True}),
    "one_slot": ("innovation", {"capacity": 1}),
    "two_slots": ("innovation", {"capacity": 2}),
    "clear_128": ("innovation", {"clear_after": 128}),
    "shared": ("innovation", {"shared": True}),
    "sum": ("innovation", {"method": "sum"}),
    "fifo": ("innovation", {"method": "fifo"}),
    "short_fifo": ("innovation", {"method": "fifo", "planes": 2}),
    "encoder": ("encoder", {}),
    "public": ("public", {}),
}
STAGES = {
    "T1": (("t1_online_train", ("t1_paired_eval",)),),
    "T2": (("t2_source_phi01", ()), ("t2_target_unseen_phi23", tuple(f"t2_eval_L{d}" for d in T2_DELAYS))),
    "T3": tuple((name, (f"{name}_eval",)) for name in T3_PHASES),
}


def code() -> dict[str, str]:
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in (
        "mqr/jepa/innovation_memory.py", "experiments/mqr_jepa_innovation_memory.py",
        "experiments/mqr_jepa_innovation_tape.py", "analysis/mqr_jepa_innovation_protocol.md")}


def episodes(arrays: dict, name: str, channel: str) -> list[np.ndarray]:
    """Slice one block without exposing a second input channel to any policy."""
    offsets = arrays[name + ".offsets"]
    data = arrays[name + "." + channel]
    if offsets[0] != 0 or offsets[-1] != len(data) or np.min(np.diff(offsets)) < 3:
        raise ValueError("Inconsistent tape offsets")
    return [data[i:j] for i, j in zip(offsets, offsets[1:])]


def binary(values) -> str:
    return "".join("1" if x else "0" for x in values)


def summarize(decisions: list[Decision], responses: list[tuple[bool, bool]]) -> dict:
    """Retain decision and feedback bits in acquisition order."""
    success = binary(row[0] for row in responses)
    return {
        "n": len(decisions), "positive": binary(d.side > 0 for d in decisions),
        "delivered": binary(row[1] for row in responses), "success": success,
        "hits": success.count("1"), "cold": sum(d.uid < 0 for d in decisions),
        "four_writes": sum(d.writes == 4 for d in decisions),
        "assigned": [d.uid for d in decisions],
        "commit_sha256": sha256(json.dumps([vars(d) for d in decisions], sort_keys=True,
                                            allow_nan=False).encode()).hexdigest(),
    }


def selected(table: np.ndarray, row: int, decision: Decision) -> tuple[bool, bool]:
    """This is the sole per-trial outcome access; never expose the other option."""
    result = table[row, int(decision.side > 0)]
    return bool(result[0]), bool(result[1])


def train(bank: AddressMemory, sequence: list[np.ndarray], table: np.ndarray) -> dict:
    """One score/observe pair per training episode, in the original order."""
    decisions, responses, allocations, gaps = [], [], [], []
    resident, scratch = [], []
    for i, rows in enumerate(sequence):
        resident.append(bank.payload)
        scratch.append(bank.event_bytes)
        d = bank.decide(rows)
        decisions.append(d)
        success, delivered = selected(table, i, d)
        responses.append((success, delivered))
        before = bank.created
        bank.observe(d, success=success, delivered=delivered)
        if before != bank.created:
            allocations.append([i, before])
        if d.gap >= 128:
            gaps.append([i, d.uid, d.gap, d.reader_digest])
    result = summarize(decisions, responses)
    result.update({
        "new_slots": allocations, "gap_128": gaps, "sum_state_bytes": sum(resident),
        "sum_event_bytes": sum(scratch), "first_32": result["success"][:32].count("1"),
        "end_state_bytes": bank.payload, "end_event_bytes": bank.event_bytes,
        "end_readers": {str(s.uid): s.reader.digest() for s in bank.slots},
        "end_reader_updates": {str(s.uid): s.reader.updates for s in bank.slots},
    })
    return result


def evaluate(bank: AddressMemory, sequence: list[np.ndarray], table: np.ndarray,
             pair_ids: np.ndarray, seed: int) -> dict:
    """Commit all choices on one fixed state before accessing any evaluation outcome."""
    before = bank.fingerprint()
    order = np.random.default_rng(seed).permutation(len(sequence)).tolist()
    choices = {i: bank.decide(sequence[i]) for i in order}
    decisions = [choices[i] for i in range(len(sequence))]
    if before != bank.fingerprint():
        raise RuntimeError("Feedback or mutable evaluation state")
    responses = [selected(table, i, d) for i, d in enumerate(decisions)]
    result = summarize(decisions, responses)
    unique, counts = np.unique(pair_ids, return_counts=True)
    if len(pair_ids) != len(decisions) or not (counts == 2).all() or np.min(unique) < 0:
        raise ValueError("Missing bilateral observations")
    hits = np.array([r[0] for r in responses])[np.argsort(pair_ids)]
    result.update({
        "pairs": len(unique), "both": int(hits.reshape(-1, 2).all(1).sum()),
        "state_sha256": before, "order_seed": seed,
        "reader_versions": {str(d.uid): d.reader_digest for d in decisions if d.uid >= 0},
        "long_idle": binary(d.gap >= 128 for d in decisions),
    })
    return result


def execute(data: dict, streams: dict, metadata: dict, options: dict, seed: int,
            *, factory: type[AddressMemory] = AddressMemory) -> dict:
    """The phase loop is external to the model. No phase-specific reset within a suite."""
    out = {}
    for k, (name, phases) in enumerate(STAGES.items()):
        bank = factory(**options)
        training, tests, entry = {}, {}, {}
        for i, (stage, probes) in enumerate(phases):
            if metadata[stage]["split"] != "train" or metadata[stage]["kind"] != name:
                raise ValueError("Wrong training block")

            def frozen(probe: str, j: int) -> dict:
                if metadata[probe]["split"] != "eval" or metadata[probe]["kind"] != name:
                    raise ValueError("Wrong frozen block")
                return evaluate(bank, streams[probe], data[probe + ".outcomes"], data[probe + ".pairs"],
                                1000 * seed + 100 * k + 10 * i + j)

            if stage.endswith("_revisit"):
                entry[stage] = frozen(probes[0], 9)
            training[stage] = train(bank, streams[stage], data[stage + ".outcomes"])
            for j, test in enumerate(probes):
                tests[test] = frozen(test, j)
        out[name] = {"train": training, "tests": tests, "before_feedback": entry}
    return out


def replay(seed: int, directory: Path, *, require_reference: bool = True) -> dict:
    """Recreate all decisions from checked tapes. Do not inspect evaluation pairs to fit."""
    sources = code()
    arrays, info = tape.load(directory, seed, require_reference=require_reference)
    results, bases = {}, {}
    for channel in ("innovation", "encoder", "public"):
        calibration = episodes(arrays, SOURCE, channel)
        basis = InnovationBasis.fit(calibration, info["idle"] if channel == "innovation" else None)
        bases[channel] = {"threshold": basis.threshold, "spectrum": list(basis.spectrum),
                          "payload": basis.payload, "center": basis.center.tolist(), "matrix": basis.matrix.tolist()}
        streams = {block: [basis.encode(x) for x in episodes(arrays, block, channel)]
                   for block in info["blocks"] if block != SOURCE}
        for name, (kind, options) in ARMS.items():
            if channel != kind:
                continue
            arm = execute(arrays, streams, info["blocks"], options, seed)
            results[name] = arm
            print(seed, name, "T1", arm["T1"]["tests"]["t1_paired_eval"]["both"],
                  "L96", arm["T2"]["tests"]["t2_eval_L96"]["hits"],
                  "S2 entry", arm["T3"]["before_feedback"]["S2_revisit"]["hits"], flush=True)
    if sources != code():
        raise ValueError("Source changed during replay")
    return {"scope": "reconstructed_p0_development", "seed": seed, "sources": sources,
            "tape_sha256": sha256(tape.paths(directory, seed)[1].read_bytes()).hexdigest(),
            "basis": bases, "arms": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=DEV_SEEDS, default=list(DEV_SEEDS))
    parser.add_argument("--tapes", type=Path, default=tape.TAPES)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--provisional", action="store_true",
                        help="Allow unmerged P0 reference runs only during development")
    args = parser.parse_args()
    if args.provisional and args.verify:
        parser.error("Cannot verify against incomplete P0 references")
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        path = args.out / f"innovation-{seed}.json"
        result = replay(seed, args.tapes, require_reference=not args.provisional)
        if args.verify:
            if result != json.loads(path.read_text()):
                raise ValueError(f"Decision reconstruction changed for {seed}")
        else:
            with path.open("x") as fp:
                json.dump(result, fp, sort_keys=True, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
