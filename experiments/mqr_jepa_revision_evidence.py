"""Commit release decisions using only verified first plans and actual t25 observations."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_world as official
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_temporal_response as response
from mqr.jepa import revision_evidence as gate

world, sha = official.run, official.sha
fork, prior, clips = response.fork, response.prior, response.clips
OUT = world.OUT.parent / "revision_evidence"
DEV = ("temporal", "response")
PUBLIC = ("e1", "e5")
KEYS = {key + "_" + scope for key in DEV for scope in ("planar", "nvidia", "cube")}
KEYS |= {key + "_" + scope for key in PUBLIC for scope in ("mesa", "nvidia")}


def receipt(folder: Path, key: str) -> str:
    """Check the dual receipt before using any source."""
    tag = folder / (key + ".verified.json")
    check(tag.exists(), "Pending source " + str(tag))
    signature = sha(folder / (key + ".json"))
    check(read(tag) == {"record": signature}, "Changed verified result")
    return signature


def certified(folder: Path) -> tuple[dict, dict]:
    inputs = {n: receipt(folder, n) for n in ("submitted", "outcomes")}
    log = read(folder / "submitted.json")
    check(log["design"] == sha(folder / "design.json"), "Incorrect protocol")
    return log, inputs


def load_fields(base: Path, signatures: dict, names: tuple) -> dict:
    return {name: clips.load(base / (name + ".npy"), signatures[name]) for name in names}


@dataclass
class Cell:
    """A loader for the control inputs. Suffix successes are excluded from this interface."""
    task: str
    weight: int
    draw: int
    folder: Path
    first: Path
    manifest: dict
    cases: dict
    visual: np.ndarray
    nominal: np.ndarray

    @property
    def name(self) -> str:
        return world.kernel.name(self.task, self.weight, self.draw)

    def inputs(self) -> tuple:
        original = self.visual
        check(original.shape == (100, 7, 192) and self.nominal.shape[:2] == (100, 5),
              "Unexpected nominal grid")
        entry = load_fields(self.first, self.manifest, ("actions", "gradient"))
        values = (original[:, 0], original[:, -1], original[:, 1], self.nominal,
                  entry["actions"], entry["gradient"])
        return values

    def observed(self) -> tuple:
        """Read only the second solve's image encoding, goal and two unscored action options."""
        group = self.cases["ring"]
        slots = group["log"]["slots"]
        if not slots:
            return slots, None, None, None
        arrays = group["arrays"]
        path = self.folder / "ring"
        live = load_fields(path / "live", arrays["live"], ("seen", "nominal"))
        nominal = load_fields(path / "first_ring", arrays["first_ring"], ("actions",))["actions"]
        revised = load_fields(path / "ring", arrays["ring"], ("actions",))["actions"]
        check(np.array_equal(nominal, live["nominal"]) and nominal.shape[0] == len(slots)
              and live["seen"].shape == (len(slots), 7, 192), "Changed second actor or wrong slots")
        return slots, live["seen"][:, 0], nominal, revised


def development(method: str, scope: str) -> tuple:
    parent = response if method == "response" else fork
    root, cache = parent.root(scope, 0)
    log, inputs = certified(root)
    if method == "response":
        key = sha(root / "graph_replay.json")
        check(read(root / "graph_replay.verified.json") == {"record": inputs["outcomes"], "replay": key},
              "Missing response precision check")
        inputs.update(graph_replay=key)
    else:
        prefix = "planar" if scope == "nvidia" else scope
        before, first_cache = prior.root(prefix, False)
        first_log, inputs["prefix"] = certified(before)
    cells = {}
    for task, weight in fork.grid(scope, False):
        base, _, seen, u = prior.starts(task, weight, scope == "nvidia")
        draw = base["eval_seed"]
        key = world.kernel.name(task, weight, draw)
        cases = log["batches"][key]
        if method == "response":
            stem = cache / key / "ring/prefix"
            signs = cases["ring"]["arrays"]["prefix"]
        else:
            stem = first_cache / key / "ring"
            signs = first_log["batches"][key]["ring"]
        cells[key] = Cell(task, weight, draw, cache / key, stem, signs, cases, seen, u)
    check(set(cells) == set(log["batches"]), "Partial development input")
    return inputs, cells, root


def published(method: str, scope: str) -> tuple:
    """Re-use released native branches, never open an episode dataset or re-estimate scaling."""
    if method == "e1":
        root, cache = world.OUT / scope, world.CACHE / "formal" / scope
    else:
        root = OUT.parent / "e5_causal" / scope
        cache = clips.HOME / "cache/e5-causal/public" / scope
    inputs = {"outcomes": receipt(root, "outcomes"), "selection": sha(root / "design.json")}
    design = read(root / "design.json")["design"]
    signature = inputs["selection"]
    for task in design["tasks"]:
        inputs[task] = receipt(root, "audit-" + task)
    cells = {}
    for task, weight, draw in product(design["tasks"], design["weights"], design["draws"]):
        key = world.kernel.name(task, weight, draw)
        left, right = (world.record(root, signature, "branch", j, task, key)["stages"] for j in (1, 2))
        check(left.keys() == right.keys() and all(left[k]["saved"] == right[k]["saved"] for k in left),
              "Unmatched branches")
        cases = {k: v["saved"] for k, v in left.items()}
        if method == "e1":
            _, row = world.kernel.references(design, task, weight, draw)
            seen = world.unpack_array(row["trace"]["identity_latents"][0])
            u = world.unpack_array(row["trace"]["initial_blocks"])
            first = "first"
        else:
            first = "origin"
            live = load_fields(cache / key / first / "live", cases[first]["arrays"]["live"],
                               ("seen", "nominal"))
            seen, u = live["seen"], live["nominal"]
        signs = cases[first]["arrays"]["ring"]
        cells[key] = Cell(task, weight, draw, cache / key, cache / key / first / "ring",
                          signs, cases, seen, u)
    return inputs, cells, root


def panel(key: str) -> tuple:
    check(key in KEYS, "Unknown or private panel")
    method, scope = key.split("_")
    return (development if method in DEV else published)(method, scope)


def proposal(cell: Cell) -> dict:
    inputs = cell.inputs()
    state = gate.Commitment.store(*(torch.from_numpy(v) for v in inputs))
    signed = dict(before=[digest(v) for v in inputs], size=state.nbytes)
    slots, y, u, updated = cell.observed()
    signed.update(slots=slots)
    if slots:
        decision = state.observe(torch.from_numpy(y), slots)
        chosen = decision.apply(torch.from_numpy(u), torch.from_numpy(updated))
        signed.update(observation=digest(y), work=decision.work.tolist(), motion=decision.motion.tolist(),
                      progress=decision.progress.tolist(), accept=decision.accept.tolist(),
                      actions=digest(chosen.numpy()))
    return signed


def design(name: str, inputs: dict) -> dict:
    files = [Path(__file__), Path(gate.__file__), Path(official.__file__), Path(fork.__file__),
             Path(response.__file__), Path(prior.__file__), Path(world.__file__),
             ROOT / "analysis/mqr_jepa_revision_evidence.py",
             ROOT / "analysis/mqr_jepa_revision_evidence_protocol.md",
             ROOT / "test_mqr_jepa_revision_evidence.py"]
    return dict(name=name, parent=inputs, version=1, primary="ring", draws=10000, seed=64213,
                code={str(f.relative_to(ROOT)): sha(f) for f in files})


def run(name: str, verify: bool) -> None:
    inputs, cells, _ = panel(name)
    root = OUT / name
    config = design(name, inputs)
    clips.save(root / "design.json", config, verify)
    data = {k: proposal(cell) for k, cell in cells.items()}
    path = root / "submitted.json"
    check(config == design(name, inputs), "Changed implementation")
    clips.save(path, dict(design=sha(root / "design.json"), cells=data), verify)
    if verify:
        clips.save(path.with_suffix(".verified.json"), dict(record=sha(path)), False)
    print("Verified revision proposals", name, len(data))


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=sorted(KEYS), required=True)
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = options()
    run(args.panel, args.verify)
