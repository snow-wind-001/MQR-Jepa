"""Locked repeat of the coupled JEPA/contact update on the published and reused E1 panels."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_contact_repeat as contact
from experiments import mqr_jepa_joint_control as dev
from experiments import mqr_jepa_motion_repeat as common
from experiments import mqr_jepa_staged_repeat as staged

base, fit, clips, sha, panel = staged.base, staged.fit, staged.clips, staged.sha, staged.panel
stage, old, armatures = staged.stage, staged.old, dev.object_study
OUT, CACHE = dev.OUT / "repeat", dev.CACHE / "repeat"
PARENTS = ("d06492dda6252ab32a84a02bd19b1d842877713f11ebfe80baeef61268415e9c",
           "2bdec4db2f69f8d0c9a302b0440288d7cb6798194ca807ca2970c4de8d9b6bea")
DECISION = "6fa7cb0ec974761555c3a0f9c8196b15cceac05d6d039be845406eb01094f443"
WORLD = ("frozen", "backward", "joint", "free", "reset", "swap", "gru")


def design() -> dict:
    check(sha(dev.OUT/"outcomes.json") == DECISION
          and read(dev.OUT/"outcomes.verified.json") == {"record": DECISION}
          and read(dev.OUT/"outcomes.json")["candidate"], "Development condition not met")
    cfg = dev.design(panel.environment()["gpu"], base.observer.frames.groups())
    check(cfg == read(dev.OUT/"design.json"), "Policy or inputs changed")
    files = [Path(__file__), Path(common.__file__), Path(common.selective.__file__),
             Path(common.world.__file__), ROOT/"experiments/mqr_jepa_joint_world.py",
             ROOT/"analysis/mqr_jepa_joint_repeat.py", ROOT/"analysis/mqr_jepa_joint_repeat_protocol.md",
             ROOT/"test_mqr_jepa_joint_repeat.py", ROOT/"analysis/mqr_jepa_joint_control_results.md",
             dev.OUT/"outcomes.json", dev.OUT/"receipts.json"]
    prior = {}
    for study, lock in zip((staged, contact), PARENTS, strict=True):
        study.bind(lock)
        previous = read(study.OUT/"design.json")["design"]["code"]
        check(all(cfg["code"].get(k, v) == v for k, v in previous.items()), "Different parent method")
        prior.update(previous)
        files.extend(study.OUT/file for file in ("receipts.json", "world.json", "outcomes.json"))
    check(len(dev.ARMS) == 23 and set(WORLD) <= dev.ARMS.keys(), "Missing branches")
    return dict(**{k:v for k, v in cfg.items() if k != "code"}, world=list(WORLD), parents=list(PARENTS),
                panels=old.PARENTS, code={**prior, **cfg["code"], **{str(k.relative_to(ROOT)):sha(k) for k in files}})


def bind(selection: str) -> None:
    spec = panel.selection(OUT, selection)
    check(spec["design"] == design() and spec["runtime"] == panel.environment()
          and spec["code"] == panel.sources(), "Locked joint repeat differs")


@dataclass(frozen=True)
class Batch(staged.Batch):
    nets: armatures.Networks

    @property
    def root(self) -> Path:
        return CACHE / "pilot" if self.group == "pilot" else OUT

    @property
    def name(self) -> str:
        return self.group + "/" + self.key

    @property
    def record(self) -> Path:
        return self.root / (self.name + ".json")

    @property
    def folder(self) -> Path:
        return CACHE / "native" / self.name

    def external(self, method: str) -> Path:
        return self.root / "world" / (self.name + "-" + method + ".json")


def batches(selection: str, pilot: bool, world: bool = False):
    """Original data grids with fresh frozen weights and bounded PushT row access."""
    import cv2

    cv2.setNumThreads(1)
    gpu = staged.e1.bind_gpu()
    if not pilot:
        bind(selection)
    else:
        check(not selection, "Do not mix pilot and evaluation")
    inventory, _, _ = stage.previous.forecast.training()
    _, processor = fit.tokens.preprocess()
    n = 0
    for group in (("pilot",) if pilot else ("published",) if world else old.PARENTS):
        spec, book = old.development() if pilot else old.audited(group)
        for w in spec["weights"]:
            info = inventory["weights"][str(w)]
            check(info["weights"] == spec["checkpoints"][str(w)], "Changed E1 weights")
            model = fit.checkpoint(w, info)
            controllers, nets = stage.controllers(w, gpu), armatures.networks(w, gpu)
            before = stage.fingerprints(model, controllers), armatures.hashes(model, nets)
            for draw in spec["draws"]:
                yield Batch(model, controllers, processor, spec, book[old.name(w, draw)], w, draw, nets)
                n += 1
            check(before == (stage.fingerprints(model, controllers), armatures.hashes(model, nets)),
                  "Weights changed during test")
            del model, controllers, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(n == (1 if pilot else 9 if world else 81), "Truncated grid")
    if not pilot:
        bind(selection)


def previous(study, b: Batch) -> dict:
    proof = read(study.OUT/"receipts.json")
    path = study.OUT/b.group/(b.key+".json")
    check(sha(path) == proof["cells"][b.group][b.key] and proof["selection"] ==
          PARENTS[int(study is contact)], "Invalid prior execution")
    return read(path)


def initial(b: Batch) -> tuple:
    """Load prior nominal tensors only. The controller receives no stops, route or outcomes."""
    if b.group == "pilot":
        origin, _, adj, actor, fields = dev.initial("dev-pusht-"+b.key)
        return origin["call"], adj, actor, fields
    left, right = previous(staged, b), previous(contact, b)
    check(all(left[k] == right[k] for k in ("origins", "weight", "draw", "scale", "limit"))
          and left["origins"] == b.fact["starts"], "Wrong origin pairing")
    call = right["call"]
    fields = fit.retrieve(contact.CACHE/b.name/"initial.npz", right["first"])
    fields.update(plan_off=fields["plan_direct"], plan_b=fields["plan_ring"])
    groups = []
    for name in ("adjoint_frozen", "adjoint_ring"):
        entry = left["prefixes"][name]
        earlier = entry["calls"][0]
        check(all(earlier[k] == call[k] for k in ("inputs", "rgb", "goal", "issued", "calls")),
              "First inputs not shared")
        groups.append(fit.retrieve(staged.CACHE/b.name/("first_"+name+".npz"), entry["first"]))
    check(np.array_equal(fields["commands"], groups[0]["first_proposed"])
          and np.array_equal(fields["plan_off"], dev.inverse_transform(fields["commands"], np.asarray(left["scale"]))),
          "Changed model coordinates")
    return call, *groups, fields


def matching(b: Batch, case: dict) -> None:
    check(set(case["arms"]) == set(dev.ARMS) and set(case["prefixes"]) == set(dev.PREFIXES)
          and case["origins"] == b.fact["starts"] and case["weight"] == b.weight and case["draw"] == b.draw
          and digest(np.asarray(case["scale"])) == b.fact["action_statistics_sha256"], "Unpaired execution")
    if b.group == "pilot":
        key = "dev-pusht-"+b.key
        path = dev.OUT/"cells"/(key+".json")
        check(sha(path) == read(dev.OUT/"receipts.json")["cells"][key], "Changed pilot")
        known = read(path)
        check(known["arms"] == case["arms"] and known["decision"] == case["decision"],
              "Pilot should reproduce all 23 development branches")
    else:
        a, c = previous(staged, b), previous(contact, b)
        for key in ("frozen", "late", "backward", "actor_ring"):
            check(case["arms"][key] == a["arms"][dev.HISTORICAL[key]], "Earlier staged method changed")
        check(case["arms"]["contact"] == c["arms"]["ring_late"]
              and case["arms"]["contact_only"] == c["arms"]["ring_first"], "Changed contact-only branch")


@torch.no_grad()
def native(b: Batch, archive, pool, verify: bool) -> dict:
    scale = old.scaler(b.fact, b.original)
    stats = np.stack([scale.mean_, scale.scale_])
    unit = float(np.sqrt(np.square(stats[1]).mean()))
    start = b.fact["starts"]
    view = dev.restricted.selected(archive, start)
    _, goal, private, history = base.physical.camera.inputs(view, start)
    call, a, actor, fields = initial(b)
    check(call["issued"] == digest(history) == b.fact["initial_history_sha256"], "Wrong initial history")
    plans, log = dev.proposals(a, actor, fields, stats, fit.DEVICE)

    def retain(name, values):
        return fit.retain(b.folder/(name+".npz"), values, verify)

    row = dict(origins=start, weight=b.weight, draw=b.draw, scale=stats.tolist(), limit=unit,
               decision=retain("decision", log), prefixes={}, arms={})
    for first, issued in plans.items():
        state, slots, prefix = base.active(private, b.draw, issued, pool)
        after, calls = dict(prefix=prefix, slots=slots), [call]
        if len(slots):
            rgb = np.stack([state[i][3] for i in slots])
            past = issued[slots, -5:].copy()
            values, record = base.scene.observe(b.model, b.processor, scale, rgb, goal[slots], past,
                                                 b.nets.actuator.readers, stage.STAGES)
            after.update(values)
            calls.append(record)
            nominal = dev.inverse_transform(values["commands"], stats)
        row["prefixes"][first] = dict(calls=calls, after=retain("after_"+first, after))
        for key, (prefix_name, late) in dev.ARMS.items():
            if first != prefix_name:
                continue
            plan = (base.commands(b.nets.actuator, after, past, nominal, "late" if late else "off", unit, fit.DEVICE)
                    if len(slots) else issued[:0])
            result = base.observer.continue_from(private, b.draw, issued, plan, state, slots, pool)
            if key == "frozen":
                old.check_direct(b.group, b.weight, b.draw, b.original, calls, fields, after, result)
            row["arms"][key] = retain(key, result)
    matching(b, row)
    return row


@torch.no_grad()
def collect(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context
    from experiments import mqr_jepa_joint_world as live

    pilot, verify = args.pilot, args.verify
    world = args.phase == "world"
    root = CACHE/"pilot" if pilot else OUT
    parent = common.submission(root, "native", args.selection, pilot) if world else None
    signed = {}
    with h5py.File(clips.SOURCE, "r", swmr=True) as f, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for b in batches(args.selection, pilot, world):
            if world:
                check(sha(b.record) == parent[b.name], "Altered physical repeat")
                native_row = read(b.record)
                for arm in WORLD:
                    record = live.upstream(b, f, arm)
                    live.validate(b, record, arm, native_row)
                    clips.save(b.external(arm), record, verify)
                    signed[b.name+"/"+arm] = sha(b.external(arm))
                    gc.collect()
            else:
                clips.save(b.record, native(b, f, pool, verify), verify)
                signed[b.name] = sha(b.record)
            print("Submitted joint repeat", args.phase, b.name, flush=True)
            del b
    path = root/(args.phase+".json")
    clips.save(path, dict(selection=args.selection, files=signed), verify)
    if verify:
        clips.save(path.with_suffix(".verified.json"), dict(record=sha(path)), False)
    print("Verified joint repeat", args.phase, len(signed), flush=True)


if __name__ == "__main__":
    args = common.options()
    if args.phase == "freeze":
        panel.make_lock(OUT, design(), "Repeat the paired first-order and contact solver, same preset.")
        print(sha(OUT/"design.json"))
    else:
        collect(args)
