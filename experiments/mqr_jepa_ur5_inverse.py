"""Offline inverse decisions for recorded UR5 targets. Only completed batches supply actions."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_compact_recording as prior
from mqr.jepa import goal_feedback as control

old, sha, save = prior.old, prior.sha, prior.save
fit = old.prior.fit
OUT, CACHE = prior.OUT.parent / "inverse", prior.CACHE.parent / "inverse"
PREVIOUS = {"design": "30b82484adc433ca302ea971eefc087e890402632547e8dbc2557790ea540618",
            "scores": "50d8f7863075a38128884a969f6565a664b2088aff4ca428e8b371a41ef51a4d",
            "submitted": "5e9a23c691ba2417ea7f17290062277d60363210b3964077699d78a7e5ef6467"}


def design(gpu: str) -> dict:
    paths = (Path(__file__), Path(control.__file__), ROOT / "analysis/mqr_jepa_ur5_inverse.py",
             ROOT / "analysis/mqr_jepa_ur5_inverse_protocol.md", ROOT / "test_mqr_jepa_ur5_inverse.py")
    for name, signature in PREVIOUS.items():
        check(sha(prior.OUT / (name+".json")) == signature, "Wrong prior UR5 results")
        if name != "design":
            check(read(prior.OUT / (name+".verified.json")) == {"record": signature}, "Unverified prior")
    previous = prior.design(gpu)
    check(previous == read(prior.OUT / "design.json"), "Different recorded split")
    return dict(code={**previous["code"], **{str(p.relative_to(ROOT)):sha(p) for p in paths}},
                gpu=gpu, prior=PREVIOUS, primary="ring", base="none", directions=list(control.DIRECTIONS),
                clip=control.MAX_SCALE, support=80, stop=136, width=256, batch=4, block=5,
                seed=73513, role="offline comparison with recorded commands")


def signed(path: Path, payload: dict, verify: bool) -> None:
    save(path, payload, verify)
    if verify:
        save(path.with_suffix(".verified.json"), {"record":sha(path)}, False)


def folders(pilot: bool) -> tuple:
    return (CACHE / "pilot", CACHE / "pilot") if pilot else (OUT, CACHE / "native")


def paths(pilot: bool) -> tuple:
    return (72, 80, TRAIN[:1], old.prior.VIEWS[:1]) if pilot else (80, 136, TRAIN, old.prior.VIEWS)


def load(gpu: str, archive: dict, w: int, view: str) -> tuple:
    parts = old.prior.load(gpu, view, w, archive)
    stats = parts["support"]["statistics"]
    check(all(np.array_equal(src["statistics"], stats) for src in parts.values()), "Changed recording units")
    return old.combine(parts), stats


def packet(src: dict, rows: np.ndarray, cap: torch.Tensor) -> tuple:
    """Use only after issuing this block, or during support fitting."""
    return (old.tensor(src["raw"][rows, 25:]), old.tensor(src["context"][rows, 4]),
            old.labels(src, rows, "policy", cap))


def simulate(model, data: dict, stats: np.ndarray, pilot: bool) -> tuple:
    start, stop, *_ = paths(pilot)
    ids = data["starts"][:, 0]
    train, batches = old.schedule(ids, start, stop)
    cap = old.threshold(old.tensor(data["raw"][train, 25:]))
    anchors = torch.as_tensor(prior.anchor_indices(len(train), 256), device=old.DEVICE)
    support, parts = old.inputs(data, train, "policy")
    method = control.Inverse(model, old.tensor(stats), anchors, support, parts[1], *packet(data, train, cap))
    arrays, logs = {}, []
    for step, rows in enumerate(batches):
        prefix, policy = old.inputs(data, rows, "policy")
        check(method.proposal.learner.rows == rows[0] == method.heads["ring"].learner.rows,
              "Future rows participated in fitting")
        issued, alpha, gradients, targets = method.issue(step, prefix, policy[1])

        def store(group, values):
            for key, value in values.items():
                arrays.setdefault(group+"_"+key, []).append(value.detach().cpu().numpy().copy())

        store("u", issued)
        store("grad", gradients)
        store("target", targets)
        logs.append(dict(batch=step, before=int(rows[0]), n=len(rows), alpha=alpha.tolist()))
        previous = method.learn(step, *packet(data, rows, cap))
        store("observed", previous)
    check(method.pending is None and method.trust.round == len(batches) and method.proposal.learner.rows == len(ids)
          and all(h.learner.rows == len(ids) for h in method.heads.values()), "Truncated updates")
    main = method.heads["ring"]
    values = {k:np.concatenate(v) for k, v in arrays.items()}
    check(all(np.isfinite(v).all() for v in values.values()), "Nonfinite command or derivative")
    record = dict(logs=logs, n=int(len(train)), cap=float(cap), radius=float(method.trust.radius),
                  proposal_bytes=method.proposal.nbytes, ring_bytes=main.nbytes,
                  other_head_bytes=sum(h.nbytes for k,h in method.heads.items() if k != "ring"),
                  anchors=anchors.tolist(), clock=method.trust.round)
    return values, record


def validate_old(label: str, values: dict) -> dict:
    """Check old outputs only after the stream closes. No historical arrays enter the new proposal."""
    book = read(prior.OUT / "submitted.json")["cells"][label]
    cache = prior.CACHE / "native"
    nominal = fit.retrieve(cache / (label+"-policy.npz"), book["policy"]["arrays"])["none"]
    exact = fit.retrieve(cache / (label+"-f25.npz"), book["f25"]["arrays"])
    gaps = {k: float(np.abs(exact[k]-values["observed_"+k]).max()) for k in control.MODES}
    gaps["base"] = float(np.abs(nominal-values["u_base"].reshape(len(nominal), 50)).max())
    check(max(gaps.values()) < 1.e-10, "Inconsistent prior policy or visual readout")
    return gaps


def run(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    spec = design(gpu)
    root, cache = folders(args.pilot)
    save(root / "design.json", spec, args.verify)
    print("Locked UR5 inverse decisions", sha(root / "design.json"), flush=True)
    archive, _ = prior.inventory(args.pilot)
    weights = read(fit.tokens.OUT)["weights"]
    _, _, seeds, cameras = paths(args.pilot)
    cells = {}
    with sdpa_kernel_context("math"):
        for w in seeds:
            model = fit.checkpoint(w, weights[str(w)])
            before = fit.hashes(model)
            for view in cameras:
                label = f"{view}-s{w}"
                source, stats = load(gpu, archive, w, view)
                values, record = simulate(model, source, stats, args.pilot)
                check(before == fit.hashes(model), "Updated frozen world model")
                arrays = fit.retain(cache / (label+".npz"), values, args.verify)
                gaps = {} if args.pilot else validate_old(label, values)
                cells[label] = dict(arrays=arrays, stats=stats.tolist(), gaps=gaps, **record)
                print("Submitted UR5 inverse decisions", label, len(record["logs"]), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == design(gpu), "Revised protocol")
    signed(root / "submitted.json", dict(design=sha(root / "design.json"), cells=cells, pilot=args.pilot),
           args.verify)
    print("Verified UR5 inverse decisions", len(cells), flush=True)


if __name__ == "__main__":
    run(prior.options())
