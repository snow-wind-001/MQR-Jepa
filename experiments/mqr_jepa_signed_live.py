"""Run the signed PushT readout with either held-out sources or the canonical INTACT draw."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import EVAL, TRAIN, check, check_cell, dev_starts, digest, executed, read, source_facts
from experiments import mqr_jepa_clean_pusht as clean
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_reset as reset
from experiments import mqr_jepa_signed_fit as fit
from mqr.jepa import intact_ring, signed_live as live, signed_control as ctl
from mqr.jepa.intact_ring import RingConfig

HOME = clean.HOME
COMMON = ("direct", "identity")
ARMS = (*COMMON, *live.CONTROLS)
SUPPORT_HASH = "605d9c458fecaed13d0bae35ba0eb48392da0566c1eb0e5c0d2ce58cf2116111"
GROUPS = ("pilot", "reserve", "published")


@dataclass(frozen=True)
class SignedConfig:
    mode: str
    correction: ctl.Correction
    readout: str = SUPPORT_HASH
    gain: float = 1.


def versions() -> dict:
    files = (Path(__file__), Path(live.__file__), Path(ctl.__file__), Path(fit.__file__),
             ROOT/"analysis/mqr_jepa_signed_live.py", ROOT/"analysis/mqr_jepa_signed_control.py",
             ROOT/"analysis/mqr_jepa_arrival_live.py", ROOT/"analysis/mqr_jepa_visual_failures.py",
             ROOT/"analysis/mqr_jepa_intact_guarded.py", ROOT/"analysis/mqr_jepa_actor_control.py",
             ROOT/"experiments/mqr_jepa_arrival_live.py", ROOT/"experiments/mqr_jepa_intact_panel.py",
             ROOT/"analysis/mqr_jepa_intact_audit.py", Path(reset.__file__))
    return {**fit.versions(), **{str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in files}}


def directory(group: str, pilot: Path | None) -> Path:
    if group == "pilot":
        check(pilot is not None and HOME/"cache" in pilot.resolve().parents, "Require separate wiring directory")
        return pilot.resolve()
    check(group in GROUPS and pilot is None, "Unknown comparison group")
    return clean.DEV/("pusht-signed-"+group)


def setup(group: str) -> tuple[dict, dict, dict]:
    check(group in GROUPS and e1.sha256_file(fit.OUTPUT) == SUPPORT_HASH, "Changed fitted readout")
    head = read(fit.OUTPUT)
    check(head["code"] == fit.versions() and head["lock"] == fit.LOCK and
          head["parent"] == fit.PARENT and len(head["history"]) == 18, "Unknown support data")
    n = 12 if group == "pilot" else 100
    weights = (3072,) if group == "pilot" else TRAIN
    split = "official" if group == "published" else "dev"
    if group == "reserve":
        paths, allocation, lengths = clean.prepare()
        check(allocation == panel.selection(clean.OUT, fit.LOCK)["design"]["assignments"]
              and head["action_statistics"] == allocation["action_statistics"], "Reassigned sources")
        draws = clean.GROUPS["reserve"][:12]
        manifests = {d: paths[d] for d in draws}
        facts = {d: dict(starts=dev_starts(read(paths[d])["splits"]["test"], lengths, n, d),
                         manifest_sha256=e1.sha256_file(paths[d]),
                         action_statistics_sha256=allocation["action_statistics"]) for d in draws}
    else:
        draws = EVAL if group == "published" else (32171,)
        manifests = {d: None if split == "official" else HOME/"cache/dev-v2-pusht-400.json" for d in draws}
        facts = source_facts(HOME, "pusht", split, n, list(draws))
    support = {e for d in clean.GROUPS["support"] for e in
               read(HOME/"cache"/f"arrival-clean-pusht-{d}.json")["splits"]["test"]}
    origins = {e for v in facts.values() for e, _ in v["starts"]}
    check(not origins.intersection(support) and (group != "reserve" or len(origins) == 1200),
          "Repeated or support sources")
    design = dict(group=group, split=split, task="pusht", weights=list(weights), draws=list(draws),
                  arms=list(ARMS), n=n, primary="signed_ring", mechanism="signed_fixed",
                  configs={m: asdict(SignedConfig(m, v)) for m, v in live.CONTROLS.items()},
                  inputs={str(k): v for k, v in facts.items()}, origins=len(origins), readouts=SUPPORT_HASH,
                  code=versions(), parent=panel.sources(), runtime=panel.environment())
    return design, head["weights"], manifests


def filename(d: dict, w: int, draw: int, mode: str) -> str:
    return f"{d['split']}-pusht-s{w}-e{draw}-{mode}.json"


def wrap_history(instrument, state: dict):
    """Collect latent values already produced by the upstream solver. No in-place model update."""
    def history(upstream, config: SignedConfig, trace):
        parent = instrument(upstream, RingConfig("identity"), trace)
        cfg = config.correction

        class Calibrate(parent):
            def __init__(self, policy, initial_history):
                super().__init__(policy, initial_history)
                model = policy.solver.model
                original = model.get_action
                first = None
                scaler = policy.process["action"].scaler
                stats = np.stack((scaler.mean_, scaler.scale_))
                limit = float(np.sqrt(np.mean(stats[1]**2)))
                trace["primitive_mean_scale"] = stats.tolist()
                w = torch.tensor(state[cfg.mapping]["coefficients"], device=next(model.parameters()).device,
                                 dtype=torch.float64)

                @torch.inference_mode()
                def apply(*args, **kwargs):
                    nonlocal first
                    nominal = original(*args, **kwargs)
                    log = model.ring_log[-1]
                    slots = log["slots"]
                    frames, = trace.pop("_latents")
                    path = live.Path(frames[0], torch.stack(frames[2:], 1), nominal)
                    raw = nominal.cpu().numpy()
                    physical = torch.as_tensor(live.physical_commands(raw, stats), device=nominal.device)
                    log.update(nominal_sha256=e1.array_digest(nominal), parameter_updates=0,
                               visual_sha256=e1.array_digest(torch.stack(frames, 1)))
                    if len(model.ring_log) == 1:
                        check(self.t == 0 and slots == list(range(len(raw))), "Wrong first solve")
                        first = live.remember(path, physical, cfg)
                        log["extra_bytes"] = first.nbytes if first is not None else 0
                        return nominal
                    check(self.t == 25 and len(model.ring_log) == 2, "Unexpected solve")
                    previous = None if first is None else first.select(slots)
                    revised, evidence = live.revise(path, frames[1], physical, w, limit, cfg, previous)
                    plan, error = live.encode_tail(raw, revised.cpu().numpy(), stats, cfg.tail)
                    log.update(**evidence, online_updates=evidence["calibrated_slots"],
                               nonzero_updates=evidence["effective_history"], max_roundtrip_error=error,
                               nominal=e1.packed_array(raw), adjusted=e1.packed_array(plan))
                    first = None
                    return torch.from_numpy(plan).to(nominal)

                model.get_action = apply
        return Calibrate
    return history


def validate(folder: Path, lock: str, d: dict, w: int, draw: int, mode: str) -> dict:
    name = filename(d, w, draw, mode)
    panel.bind_cell(folder, name, lock)
    row = read(folder/name)
    facts = d["inputs"][str(draw)]
    t = row["trace"]
    check((row["task"], row["split"], row["mode"], row["train_seed"], row["eval_seed"],
           row["n_eval"], row["actuator"]) == ("pusht", d["split"], mode, w, draw, d["n"], "nominal")
          and row["signed_selection"] == lock and row["starts"] == facts["starts"]
          and d["runtime"] == dict(gpu=row["physical_gpu_uuid"], render=row["render_environment"])
          and row["manifest_sha256"] == facts["manifest_sha256"]
          and t["action_statistics_sha256"] == facts["action_statistics_sha256"]
          and t["initial_history_sha256"] == facts.get("initial_history_sha256", t["initial_history_sha256"]),
          "Unexpected task, origins, scale or solver")
    raw = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
    check(row["upstream_sha256"] == e1.sha256_file(raw) and
          row["episode_successes"] == read(raw)["metrics"]["episode_successes"], "Upstream score mismatch")
    reset.validate(row)
    if mode in COMMON:
        check_cell(row)
    if mode != "direct":
        base = read(folder/filename(d, w, draw, "direct"))
        panel.validate_pair(base, row)
    if mode in COMMON:
        return row
    cfg = live.CONTROLS[mode]
    check(row["adapter"] == d["configs"][mode] and
          digest(np.asarray(t["primitive_mean_scale"])) == t["action_statistics_sha256"], "Unregistered method")
    steps = np.asarray(t["live_steps"])
    timing = row["solver_timing"]
    check(len(steps) == len(row["episode_successes"]) == d["n"] and
          set(row["episode_successes"]) <= {0, 1} and sum(row["episode_successes"]) == row["successes"]
          and all(1 <= q <= 50 and (ok or q == 50) for q, ok in zip(steps, row["episode_successes"]))
          and max(steps) == t["primitive_steps"] and timing["num_solves"] == len(t["plans"])
          == len(t["solver_calls"]) == (max(steps)+24)//25 and timing["forward_calls_sum"] == 5*len(t["plans"])
          and all(timing[k+"_sum"] == 0 for k in ("get_cost_calls", "candidate_action_sequences",
              "candidate_action_steps", "configured_candidate_sequences_per_solve",
              "configured_candidate_action_steps_per_solve", "candidate_sequences",
              "final_mean_rescored_sequences")), "Incorrect budget or terminal state")
    for j, plan in enumerate(t["plans"]):
        direct = base["trace"]["solver_calls"][j]
        use = len(direct["slots"]) if j and live.family(cfg) else 0
        check(plan["forward_calls"] == 5 and plan["parameter_updates"] == 0 and
              plan["online_updates"] == use and 0 <= plan["nonzero_updates"] <= use and
              plan["slots"] == direct["slots"] and plan["nominal_sha256"] == direct["plan_sha256"]
              and (not j or (0 <= plan["max_previous_action_error"] <= 1.e-4
                             and 0 <= plan["max_roundtrip_error"] <= 1.e-6)), "Nonmatching nominal path")
    old, new = executed(base), executed(row)
    for i, end in enumerate(steps):
        n = min(end, base["trace"]["live_steps"][i], 50-cfg.tail)
        check(np.array_equal(old[:n, i], new[:n, i]), "Changed protected prefix")
    return row


def run(folder: Path, lock: str, d: dict, state: dict, manifests: dict) -> None:
    original = e1.run_cell

    def dispatch(evaluator, args, task, w, draw, mode, policy, fallback, pairs, gpu):
        check(args.out == folder and args.split == d["split"] and args.n_dev == d["n"] and
              w in d["weights"] and draw in manifests and mode in ARMS and task == "pusht",
              "Unregistered call")
        name = filename(d, w, draw, mode)
        if (folder/name).exists():
            return validate(folder, lock, d, w, draw, mode)
        panel.bind_cell(folder, name, lock, before=True)
        print("Signed live", d["group"], w, draw, mode, flush=True)
        text = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
        check(not text.exists(), "Unexpected previous attempt")
        logfile = HOME/"log"/(folder.name+"-"+name+f"-{time.time_ns()}.txt")

        def adapter(**kwargs):
            check(kwargs["mode"] == mode and kwargs["gain"] == 1., "Unexpected scaling")
            return SignedConfig(mode, live.CONTROLS[mode])

        def record(path, row):
            check(path == folder/name and versions() == d["code"], "Sources changed during trial")
            row.update(signed_selection=lock, upstream_sha256=e1.sha256_file(text), paired_reset=dict(receipt))
            reset.validate(row)
            panel.create(path, row)

        history = e1.instrumented_history
        if mode not in COMMON:
            history = wrap_history(history, state[str(w)])
        with patch.object(e1, "write_json", record), reset.common_prefix(evaluator.swm.World, draw) as receipt, \
                patch.object(e1, "instrumented_history", history), \
                patch.object(intact_ring, "RingConfig", RingConfig if mode in COMMON else adapter), \
                logfile.open("x") as log, redirect_stdout(log):
            original(evaluator, args, task, w, draw, mode, policy, manifests[draw] or fallback, pairs, gpu)
        return validate(folder, lock, d, w, draw, mode)

    argv = [__file__, "--out", str(folder), "--split", d["split"], "--tasks", "pusht", "--gain", "1",
            "--train-seeds", *map(str, d["weights"]), "--n-dev", str(d["n"]),
            "--eval-seeds", *map(str, d["draws"]), "--modes", *d["arms"]]
    with patch.object(e1, "MODES", (*e1.MODES, *live.CONTROLS)), patch.object(e1, "run_cell", dispatch), \
            patch.object(sys, "argv", argv):
        e1.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot", "freeze", "run"))
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--selection")
    args = parser.parse_args()
    dest = directory(args.group, args.pilot)
    cfg, weights, paths = setup(args.group)
    if args.command in ("pilot", "freeze"):
        check(not dest.exists() and (args.command == "pilot") == (args.group == "pilot"), "Keep existing files")
        panel.create(dest/"design.json", dict(design=cfg, created_ns=time.time_ns()))
        stamp = e1.sha256_file(dest/"design.json")
        print("Selection", stamp, flush=True)
        if args.command == "freeze":
            sys.exit(0)
    else:
        stamp = args.selection or ""
    check(panel.selection(dest, stamp)["design"] == cfg, "Different locked design")
    run(dest, stamp, cfg, weights, paths)
    check(cfg == setup(args.group)[0], "Changed run inputs")
    print("Completed signed", args.group, flush=True)
