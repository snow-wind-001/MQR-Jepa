"""Commit label-free, learned corrections to the original LeWM second action queue."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_reacher_live as live
from experiments import mqr_jepa_visual_port as training
from mqr.jepa import coast

native, vp, archive, seal = live.native, training.vp, live.archive, live.seal
NAMES = ("original", *vp.VARIANTS, *vp.INTERVENTIONS, "opposite", "random")
EXTRA = ("calibrated", "simple")


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = native.CACHE/"visual_control"/f"trial{pilot}"
        return root, root/"arrays"
    return native.OUT/"visual_control", native.CACHE/"visual_control"


def weights(pilot: int) -> tuple[dict, str]:
    parent, cache = training.paths(int(bool(pilot)))
    audit = signed(parent/"audit.json")
    src = signed(parent/"submitted.json")
    spec = read(parent/"design.json")
    check((pilot or audit["advance"]) and audit["submitted"] == sha(parent/"submitted.json")
          and src["design"] == sha(parent/"design.json") and spec["seeds"][0] == 0
          and all(sha(ROOT/k) == v for k, v in spec["codes"].items()), "Invalid training or gate")
    bank = {}
    for kind in vp.VARIANTS:
        key = "0-"+kind
        file = parent/"fits"/(key+".json")
        item = signed(file)
        check(item["key"] == key and item["design"] == src["design"]
              and src["items"][key] == sha(file)
              and signed(parent/"checks"/(key+".json"))["parent"] == sha(file), "Wrong model")
        params = archive.retrieve(cache/(key+".npz"), item["fit"])
        params.pop("trace")
        model = vp.Observer(kind)
        model.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()})
        bank[kind] = model.requires_grad_(False).eval()
    torch.manual_seed(289013)
    basic = vp.Observer()
    for k in ("rms", "center", "change_scale"):
        getattr(basic, k).copy_(getattr(bank["ring"], k))
    check(archive.hashes(basic) == signed(parent/"fits/0-ring.json")["initial"],
          "Random comparator is not the initial model")
    bank["random"] = basic.requires_grad_(False).eval()
    return bank, sha(parent/"audit.json")


def source_paths(key: str) -> tuple[Path, Path, Path]:
    if key.isdigit():
        root, cache = live.study.paths(0)
        return root, root/key, cache/key
    if key == "pilot":
        root = native.CACHE/"trial1"
        return root, root, root/"arrays"
    if key not in ("dev", "public"):
        raise ValueError("Unknown panel")
    return native.OUT/key, native.OUT/key, native.CACHE/key


def source(key: str, group: dict) -> tuple[dict, str]:
    """Load the world trace, deliberately no previously computed compensation or results."""
    parent, folder, storage = source_paths(key)
    snapshot = read(parent/"design.json")
    if key.isdigit():
        check(snapshot["batches"][int(key)] == group, "Incorrect extension")
    else:
        check(snapshot["selection"] == group["selection"] and snapshot["config"]["seed"] == group["seed"],
              "Wrong native plan")
    ref = folder/"plans.json"
    receipt = signed(ref)
    check(receipt["design"] == sha(parent/"design.json") and signed(folder/"submitted.json")["plans"] == sha(ref),
          "Plan changed")
    return archive.retrieve(storage/"world.npz", receipt["world"]), sha(ref)


def groups(pilot: int) -> dict:
    e, j = np.divmod(np.arange(2010000), 201)
    selected = native.partition(e, j, np.full(10000, 201))
    names = ("pilot",) if pilot else ("dev", "public")
    out = {k: dict(seed=native.SEEDS[k], selection=selected[k].tolist()) for k in names}
    if not pilot:
        out.update({str(i): item for i, item in enumerate(live.study.allocation(live.study.permitted(), 0))})
    return out


def design(pilot: int, gpu: str, fit: str) -> dict:
    paths = (Path(__file__), Path(training.__file__), Path(native.__file__), Path(vp.__file__), Path(coast.__file__),
             Path(live.study.__file__), ROOT/"analysis/mqr_jepa_visual_control.py",
             ROOT/"analysis/mqr_jepa_visual_control_protocol.md", ROOT/"analysis/mqr_jepa_visual_port.py",
             ROOT/"analysis/mqr_jepa_reacher_live.py", ROOT/"test_mqr_jepa_visual_control.py")
    settings = read(native.OUT/"public/design.json")["common"]
    check(settings["gpu"] == gpu and native.release() == settings["release"], "Different release")
    return dict(pilot=pilot, fit=fit, groups=groups(pilot), names=list(NAMES), seed=0,
                scale=settings["scale"], gpu=gpu, source=sha(native.OUT/"public/design.json"),
                code={str(p.relative_to(ROOT)): sha(p) for p in paths})


def extract(raw: dict, device: str = "cuda:0") -> tuple[np.ndarray, vp.History]:
    """Extract exactly four arrays from the first queue and the second camera, per live slot."""
    if len(raw["alive"]) <= 25:
        raise ValueError("No queued second stage in this panel")
    slots = np.flatnonzero(raw["alive"][25])
    if (not len(slots) or not raw["alive"][:25, slots].all()
            or raw["1_path"].shape != (len(slots), 7, 192)):
        raise ValueError("Unsynchronized replan")
    fields = (raw["0_path"][slots, 1], raw["1_path"][:, 1], raw["0_path"][slots, 2:],
              raw["sent"][:25, slots].swapaxes(0, 1))
    h = vp.History(*(torch.tensor(a.copy(), device=device) for a in fields))
    h.validate()
    return slots, h


def queue(normal: np.ndarray, scale: np.ndarray) -> np.ndarray:
    if (normal.shape != (len(normal), 5, 10) or normal.dtype != np.float32
            or not np.isfinite(normal).all() or scale.shape != (2, 2) or (scale[1] <= 0.).any()):
        raise ValueError("Malformed LeWM request")
    u = normal.copy().reshape(-1, 25, 2)
    u *= scale[1]
    u += scale[0]
    return u


def prepare(bank: dict[str, vp.Observer], history: vp.History) -> np.ndarray:
    """No future actions are available here, even for the negative and ablated controls."""
    base = vp.features(history)
    values = {"original": np.zeros((len(history.start), 2))}
    for kind in (*vp.VARIANTS, "random"):
        values[kind] = bank[kind].estimate(base).residual.detach().cpu().numpy().astype(float)
    for k in vp.INTERVENTIONS:
        a = bank["ring"].estimate(vp.features(history, k), k)
        values[k] = a.residual.detach().cpu().numpy().astype(float)
    values["opposite"] = -values["ring"]
    return np.stack([values[k] for k in NAMES])


@torch.inference_mode()
def main() -> None:
    args = live.study.options()
    gpu = training.data.visual.setup()
    bank, ref = weights(args.pilot)
    cfg = design(args.pilot, gpu, ref)
    device = "cuda:0"
    bank = {k: m.to(device) for k, m in bank.items()}
    root, cache = paths(args.pilot)
    seal(root/"design.json", cfg, False)
    fingerprint = sha(root/"design.json")
    files = {}
    for k, group in cfg["groups"].items():
        path = root/"plans"/(k+".json")
        ready = path.with_suffix(".verified.json") if args.verify else path
        if not (args.resume and ready.exists()):
            raw, plan = source(k, group)
            slots, history = extract(raw, device)
            estimate = prepare(bank, history)
            nominal = queue(raw["1_command"], np.array(cfg["scale"]))
            revised = np.stack([coast.cancel_impulse(nominal, s) for s in estimate])
            arrays = archive.retain(cache/(k+".npz"), dict(slots=slots, residual=estimate,
                                    queues=revised), args.verify)
            seal(path, dict(key=k, design=fingerprint, parent=plan, arrays=arrays,
                            inputs=[digest(t.cpu().numpy()) for t in history]), args.verify)
            print("Committed Reacher plans", k, flush=True)
        stamp = signed(path) if args.verify else read(path)
        check(stamp["key"] == k and stamp["design"] == fingerprint, "Wrong control panel")
        files[k] = sha(path)
    seal(root/"submitted.json", dict(design=fingerprint, panels=files), args.verify)


if __name__ == "__main__":
    main()
