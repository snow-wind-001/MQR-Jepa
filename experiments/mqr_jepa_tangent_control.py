"""PushT development replay of learned path sensitivities at each Direct first proposal."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_joint_control as old
from experiments import mqr_jepa_tangent_eval as panel

archive, seal, cp, base = panel.archive, panel.seal, panel.cp, old.base
PRIOR = {"frozen": "frozen", "backward": "backward", "joint": "joint", "old_gru": "gru"}
MIX = {"jac_only": ("uniform", "ring"), "pose_only": ("ring", "uniform")}
MODELS = (*panel.MODES, *MIX)
PREFIXES = (*PRIOR, *MODELS)
ARMS = {k: (k, k != "frozen") for k in PREFIXES}
ARMS["ring_only"] = ("ring", False)
PRIMARY = ("frozen", "backward", "joint", "uniform", "gru", "last")
RECEIPT = "0c5566a44c6bcde8e60f5b6283e07f3e315b8e75dbbcb4bdfe91d006878485d2"
OUTCOME = "6fa7cb0ec974761555c3a0f9c8196b15cceac05d6d039be845406eb01094f443"


def paths(pilot: int) -> tuple[Path, Path]:
    a, b = panel.train.data.paths(0)
    if pilot:
        folder = b / "control" / f"trial{pilot}"
        return folder, folder / "arrays"
    return a / "control", b / "control"


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    check(a.pilot >= 0 and 1 <= a.workers <= 8, "Invalid pilot or worker count")
    return a


def prior_cell(key: str, receipt: dict) -> dict:
    path = old.OUT / "cells" / (key + ".json")
    check(sha(path) == receipt["cells"][key], "Different control reference")
    return read(path)


def disjoint(dev: dict, ordinary: list, pairs: dict) -> set[int]:
    """Split on whole recordings before considering a timestamp or released weight."""
    sources = {int(s) for rows in dev.values() for s, _ in rows}
    support = {int(s) for s, _ in ordinary}
    interventions = {int(s) for item in pairs.values() for s, _ in item["origins"]}
    if not sources or not support or not interventions or sources & (support | interventions):
        raise ValueError("Missing or overlapping recordings")
    return sources


def design(pilot: int, gpu: str, table: dict) -> tuple:
    trial = int(bool(pilot))
    source = panel.sources(trial, gpu)
    root, _ = panel.paths(trial)
    passed = signed(root / "audit.json")
    check(passed["submitted"] == sha(root / "submitted.json")
          and signed(root / "submitted.json")["design"] == sha(root / "design.json")
          and read(root / "design.json") == source[0], "Unverified deployment derivatives")
    receipt = signed(old.OUT / "receipts.json")
    check(sha(old.OUT / "receipts.json") == RECEIPT and sha(old.OUT / "outcomes.json") == OUTCOME
          and read(old.OUT / "outcomes.verified.json") == dict(record=OUTCOME)
          and receipt["design"] == sha(old.OUT / "design.json")
          and old.design(gpu, table) == read(old.OUT / "design.json"), "Joint study changed")
    controls = {k: prior_cell(k, receipt)["origins"] for k in receipt["cells"]}
    ordinary = read(panel.train.old.tape.data.OUT / "clips.json")["windows"]
    pairs = panel.train.data.sources(0)[0]["partition"]
    allowed = disjoint(controls, ordinary, pairs)
    check(len(controls) == 36 and len(allowed) == 1200 and len(ordinary) == 4827
          and sum(len(p["origins"]) for p in pairs.values()) == 1920, "Incorrect splits")
    files = (Path(__file__), ROOT / "analysis/mqr_jepa_tangent_control.py",
             ROOT / "test_mqr_jepa_tangent_control.py", ROOT / "analysis/mqr_jepa_tangent_control_protocol.md",
             ROOT / "analysis/mqr_jepa_object_gradient.py", ROOT / "analysis/mqr_jepa_state_reference.py",
             ROOT / "analysis/mqr_jepa_object_reference.py", Path(old.control.__file__))
    spec = dict(pilot=pilot, gpu=gpu, evaluation=sha(root / "audit.json"), reference=RECEIPT,
                outcome=OUTCOME, sources=sorted(allowed), panels=list(base.physical.PANELS),
                primary=list(PRIMARY), arms={k: list(v) for k, v in ARMS.items()}, prior=PRIOR,
                crossed={k: list(v) for k, v in MIX.items()},
                code={str(p.relative_to(ROOT)): sha(p) for p in files})
    return spec, source, receipt


class Readers:
    """Read a single immutable set of double-precision networks per released weight."""

    def __init__(self, source: tuple):
        self.source = source
        self.w = None
        self.nets = {}
        self.frozen = {}

    def at(self, w: int) -> dict:
        if w != self.w:
            self.check()
            self.nets = {k: panel.restore(self.source, w, k) for k in panel.train.VARIANTS}
            self.frozen = {k: archive.hashes(t[0]) for k, t in self.nets.items()}
            check(all(x[2] == self.nets["ring"][2] for x in self.nets.values()), "Changed motion fit")
            self.w = w
        return self.nets

    def check(self) -> None:
        check(self.frozen == {k: archive.hashes(t[0]) for k, t in self.nets.items()},
              "Changed response weights")


def cross(pose: cp.Linearization, slope: cp.Linearization) -> cp.Linearization:
    """Replace only the four-by-eight derivative on a common set of observations."""
    if not torch.equal(pose.valid, slope.valid) or not torch.equal(pose.desired, slope.desired):
        raise ValueError("Mismatched visibility or goal")
    return pose._replace(derivative=slope.derivative)


def prior_plans(key: str, previous: dict, first: dict, nominal: dict, stats: np.ndarray) -> dict:
    data = archive.retrieve(old.root(0)[1] / key / "plans.npz", previous["decision"])
    plans = {k: data["motor_" + name] for k, name in PRIOR.items()}
    check(np.array_equal(plans["frozen"], nominal["plan_off"])
          and np.array_equal(plans["backward"], old.inverse_transform(first["first"], stats)),
          "Different Direct proposal or original gradient")
    return plans


@torch.no_grad()
def propose(first: dict, b: dict, history: np.ndarray, stats: np.ndarray, limit: float,
            plans: dict, nets: dict, device: str) -> dict:
    """Use only inputs available to the first actor. No images from future actions."""
    def tensor(x):
        return torch.as_tensor(x, device=device)
    u, g, step = (tensor(first[k]) for k in ("first_proposed", "first_gradient", "first_step"))
    z, path = tensor(b["start"]), tensor(b["path"])
    args = (tensor(b["cls_late"]), tensor(b["goal_cls_late"]), tensor(history[:, -1]),
            tensor(b["plan_off"]), z, cp.od.increments(z, path))
    data, inputs = {}, {}
    for name, (arm, method) in panel.MODES.items():
        net, _, coefficients = nets[arm]
        inputs[name] = cp.linearize(net, *args, cp.od.Motion(*coefficients), limit, method)
    for k, (p, j) in MIX.items():
        inputs[k] = cross(inputs[p], inputs[j])
    for name, local in inputs.items():
        result = old.control.solve(u, g, step, tensor(stats[1]), local)
        plans[name] = old.inverse_transform(result.actions.cpu().numpy(), stats)
        for tag, row in (("local", local), ("solve", result)):
            data.update({name + "_" + tag + "_" + k: v.cpu().numpy() for k, v in row._asdict().items()})
    check(set(plans) == set(PREFIXES)
          and all(np.array_equal(plans[k][:, 20:], plans["backward"][:, 20:]) for k in MODELS),
          "Changed terminal requests")
    data.update({"motor_" + k: v for k, v in plans.items()})
    return data


def compare(cell: dict, previous: dict) -> None:
    check(cell["origins"] == previous["origins"] and set(cell["arms"]) == set(ARMS)
          and set(cell["prefixes"]) == set(PREFIXES)
          and all(cell["arms"][k] == previous["arms"][j]
                  and cell["prefixes"][k] == previous["prefixes"][j] for k, j in PRIOR.items()),
          "Changed action, RGB observation or terminal event in a control")


@torch.no_grad()
def execute(model, processor, readers, scale, database, pool, key: str, meta: dict,
            folder: Path, previous: dict, nets: dict, verify: bool) -> dict:
    raw, _, a, _, b = old.initial(key)
    baseline = base.physical.baseline(key, meta)
    origins = raw["origins"]
    check(baseline["starts"] == origins == previous["origins"] and len(origins) == 100,
          "Different starts")
    _, goal, private, history = base.physical.camera.inputs(old.restricted.selected(database, origins), origins)
    stats, limit = base.checked_input(baseline, scale, history)
    check(np.array_equal(stats, raw["scale"]) and limit == raw["limit"], "Different command units")
    plans = prior_plans(key, previous, a, b, stats)
    decision = propose(a, b, history, stats, limit, plans, nets, old.fit.DEVICE)
    cell = dict(origins=origins, prefixes={}, arms={},
                decision=archive.retain(folder / "plans.npz", decision, verify))
    for prefix in PREFIXES:
        issued = plans[prefix]
        stage, slots, states = base.active(private, meta["draw"], issued, pool)
        after = dict(slots=slots, prefix=states)
        calls = [raw["call"]]
        if len(slots):
            rgb = np.stack([stage[i][3] for i in slots])
            past = issued[slots, -5:].copy()
            fields, call = base.scene.observe(model, processor, scale, rgb, goal[slots], past,
                                              readers.readers, old.previous.STAGES)
            after.update(fields)
            calls.append(call)
            nominal = old.inverse_transform(fields["commands"], stats)
        cell["prefixes"][prefix] = dict(calls=calls, after=archive.retain(
            folder / ("after_" + prefix + ".npz"), after, verify))
        for name, (kind, late) in ARMS.items():
            if kind != prefix:
                continue
            plan = (base.commands(readers, after, past, nominal, "late" if late else "off", limit, old.fit.DEVICE)
                    if len(slots) else np.empty_like(issued[:0]))
            result = base.observer.continue_from(private, meta["draw"], issued, plan, stage, slots, pool)
            if name == "frozen":
                base.physical.check_baseline(baseline, dict(calls=calls), dict(result, slots=slots, prefix=states))
            cell["arms"][name] = archive.retain(folder / (name + ".npz"), result, verify)
    compare(cell, previous)
    return cell


def main() -> None:
    a, gpu = options(), old.previous.e1.bind_gpu()
    table = base.observer.frames.groups()
    config, source, receipt = design(a.pilot, gpu, table)
    folder, cache = paths(a.pilot)
    seal(folder / "design.json", config, False)
    models = Readers(source)

    def cell(*fields):
        key, meta = fields[-2:]
        path = folder / "cells" / (key + ".json")
        if a.resume and not a.verify and path.exists():
            return sha(path)
        value = execute(*fields, cache / key, prior_cell(key, receipt), models.at(meta["weight"]), a.verify)
        seal(path, value, a.verify)
        print("Submitted path controls", key, flush=True)
        return sha(path)

    rows = old.visit(a, gpu, table, cell)
    models.check()
    check(config == design(a.pilot, gpu, base.observer.frames.groups())[0], "Changed trial")
    seal(folder / "submitted.json", dict(design=sha(folder / "design.json"), cells=rows), a.verify)


if __name__ == "__main__":
    main()
