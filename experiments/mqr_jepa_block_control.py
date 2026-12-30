"""Render new PushT episodes and apply five-block amplitude corrections at t=25."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_reset as reset
from experiments import mqr_jepa_intact_temporal as prior
from mqr.jepa import block_control as control
from mqr.jepa import intact_ring
from mqr.jepa.intact_ring import RingConfig

DRAWS = (33127, 33229, 33331, 33433, 33539, 33641)
ARMS = ("direct", "identity", *control.MODES)
OUTPUT = prior.OUTPUT.parent / "pusht-live-blocks"
SUPPORT = prior.OUTPUT.parent / "pusht-progress-six/block_revisions.json"
SUPPORT_HASH = "ba85178c070d1fe55c998c6b77cc15f1665d7c0130fa9bf7cf8d8ef6545090b3"


def versions() -> dict:
    paths = (Path(__file__), Path(control.__file__), Path(prior.__file__), Path(reset.__file__),
             ROOT/"mqr/jepa/intact_blocks.py", ROOT/"analysis/mqr_jepa_block_control_protocol.md")
    return {str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}


def verify_medians() -> None:
    check(e1.sha256_file(SUPPORT) == SUPPORT_HASH, "Different support panel")
    alpha = [r["outputs"]["k0_ring"]["alpha"] for r in read(SUPPORT)["records"] if r["live"]]
    check(len(alpha) == 497 and np.array_equal(np.median(alpha, 0), control.MEDIAN),
          "Unexpected support statistics")


def partitions(home: Path, previous: Path) -> dict[int, Path]:
    """Exclude all starts previously used for control, official or development."""
    import h5py
    import hdf5plugin  # noqa: F401

    old = prior.manifests(home, previous)
    ref = read(old[prior.DRAWS[0]])
    with h5py.File(home/"datasets/pusht_expert_train.h5", "r") as f:
        valid = np.flatnonzero(f["ep_len"][:].ravel() > 25)
    train = ref["splits"]["train"]
    pool = np.intersect1d(train, valid)
    selected = np.random.default_rng(51259).choice(pool, (6, 100), replace=False)
    active = np.setdiff1d(train, selected.ravel())
    check(len(active) and len(np.unique(selected)) == 600, "Insufficient unseen origins")
    paths = {}
    for seed, group in zip(DRAWS, selected, strict=True):
        path = home/"cache"/f"live-blocks-pusht-{seed}.json"
        excluded = np.setdiff1d(np.arange(ref["num_episodes"]), np.union1d(active, group))
        meta = dict(ref, seed=51259, splits=dict(train=active.tolist(), val=excluded.tolist(),
                                                 test=sorted(group.tolist())))
        if path.exists():
            check(read(path) == meta, "Changed development group")
        else:
            e1.write_json(path, meta)
        paths[seed] = path
    return paths


@dataclass(frozen=True)
class BlockConfig:
    mode: str
    gain: float
    harmonic: float
    steer_intent: bool
    steer_prediction: bool
    sources: dict = field(default_factory=versions)

    def __post_init__(self) -> None:
        check(self.mode in control.MODES and self.gain == .5 and self.harmonic == .75,
              "Unregistered block modification")
        # The correction acts on issued controls, never the neural computations.
        object.__setattr__(self, "steer_intent", False)
        object.__setattr__(self, "steer_prediction", False)


def wrapper(instrument):
    """Run the existing identity logger, then change only the final plan on the second solve."""
    def history(upstream, cfg: BlockConfig, trace: dict):
        parent = instrument(upstream, RingConfig("identity"), trace)

        class Updated(parent):
            def __init__(self, policy, initial_history):
                super().__init__(policy, initial_history)
                model = policy.solver.model
                get = model.get_action
                scaler = policy.process["action"].scaler
                trace["primitive_mean_scale"] = np.stack([scaler.mean_, scaler.scale_]).tolist()
                first = None

                @torch.inference_mode()
                def apply(*args, **kwargs):
                    nonlocal first
                    nominal = get(*args, **kwargs)
                    log = model.ring_log[-1]
                    slots = log["slots"]
                    frame, = trace.pop("_latents")
                    path = torch.stack(frame, 1).detach().cpu()
                    log.update(path_sha256=e1.array_digest(path), nominal_sha256=e1.array_digest(nominal))
                    if len(model.ring_log) == 1:
                        check(slots == list(range(len(path))) and self.t == 0, "Different initial order")
                        if cfg.mode not in ("block_median", "block_identity"):
                            first = path
                        log["persistent_path_bytes"] = 0 if first is None else first.numel()*first.element_size()
                        return nominal
                    check(len(model.ring_log) == 2 and self.t == 25, "Unexpected third solve")
                    raw = nominal.detach().cpu().numpy()
                    updated = control.adjust(cfg.mode, None if first is None else first[slots],
                                             None if cfg.mode == "block_median" else path, raw, scaler)
                    log.update(nominal=e1.packed_array(raw), standardized=e1.packed_array(updated.plan),
                               alpha=updated.alpha.tolist(), angle=updated.angle.tolist(),
                               energy=updated.delta_energy.tolist(), peak_rounding=updated.peak_rounding,
                               online_updates=len(slots), nonzero_updates=int((updated.delta_energy > 0).sum()),
                               first_path_used=first is not None, second_path_used=cfg.mode != "block_median",
                               nominal_peak=float(abs(updated.nominal).max()),
                               revised_peak=float(abs(updated.revised).max()))
                    first = None
                    return torch.from_numpy(updated.plan).to(nominal)

                model.get_action = apply
        return Updated
    return history


@contextmanager
def registered(smoke: bool):
    original = e1.run_cell
    implementation = versions()
    groups = {}

    def run(evaluator, args, task, train_seed, seed, mode, policy, manifest, pairs, uuid):
        check(mode in ARMS and task == "pusht" and args.split == "dev" and args.actuator == "nominal"
              and seed in ((32171,) if smoke else DRAWS) and args.n_dev == (12 if smoke else 100)
              and train_seed in ((3072,) if smoke else e1.TRAINING_SEEDS)
              and implementation == versions(), "Unexpected development trial")
        if not smoke:
            if not groups:
                groups.update(partitions(args.home, manifest))
            manifest = groups[seed]
        dest = args.out / f"dev-pusht-s{train_seed}-e{seed}-{mode}.json"
        if dest.is_file():
            row = read(dest)
            reset.validate(row)
            check((row["mode"], row["n_eval"], row["train_seed"], row["eval_seed"]) ==
                  (mode, args.n_dev, train_seed, seed) and row["manifest_sha256"] == e1.sha256_file(manifest)
                  and row["script_sha256"] == e1.sha256_file(Path(e1.__file__))
                  and (mode not in control.MODES or row["adapter"]["sources"] == implementation),
                  "Changed control or data")
            return row
        print("BLOCKS", train_seed, seed, mode, flush=True)
        arguments = evaluator, args, task, train_seed, seed, mode, policy, manifest, pairs, uuid
        if mode in ("direct", "identity"):
            return original(*arguments)
        with patch.object(e1, "instrumented_history", wrapper(e1.instrumented_history)), \
                patch.object(intact_ring, "RingConfig", BlockConfig):
            result = original(*arguments)
        check(result["adapter"]["sources"] == versions() == implementation, "Source changed during control")
        return result

    with patch.object(e1, "MODES", (*e1.MODES, *control.MODES)), patch.object(e1, "run_cell", run):
        yield


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path)
    p.add_argument("--train", type=int, choices=e1.TRAINING_SEEDS)
    p.add_argument("--draw", type=int, choices=DRAWS, nargs="+")
    args = p.parse_args()
    smoke = args.smoke is not None
    check(not smoke or (not args.draw and args.train is None and args.smoke.resolve() != OUTPUT),
          "Keep smoke executions separate")
    verify_medians()
    seeds = [32171] if smoke else (args.draw or DRAWS)
    weights = [3072] if smoke else (e1.TRAINING_SEEDS if args.train is None else [args.train])
    check(len(set(seeds)) == len(seeds), "Repeated draw")
    argv = [__file__, "--tasks", "pusht", "--train-seeds", *map(str, weights), "--eval-seeds",
            *map(str, seeds), "--n-dev", "12" if smoke else "100", "--modes", *ARMS,
            "--out", str(args.smoke or OUTPUT)]
    with patch.object(sys, "argv", argv), reset.registered(), registered(smoke):
        e1.main()


if __name__ == "__main__":
    main()
