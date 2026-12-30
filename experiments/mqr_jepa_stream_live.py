"""Run a precommitted stream of upstream PushT batches with past-only inverse calibration."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_arrival_live import unpack_array
from analysis.mqr_jepa_intact_audit import TRAIN, check, check_cell, dev_starts, digest, executed, read, source_facts
from experiments import mqr_jepa_clean_pusht as clean
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_reset as reset
from experiments import mqr_jepa_signed_live as signed
from mqr.jepa import intact_ring, stream_live as live
from mqr.jepa.intact_ring import RingConfig
from mqr.jepa.signed_live import encode_tail, physical_commands
from mqr.jepa.signed_stream import FirstSolve, calibrate

HOME = clean.HOME
PROTOCOL = ROOT/"analysis/mqr_jepa_stream_live_protocol.md"
COMMON = ("direct", "identity")
VARIANTS = {"past_"+name: name for name in live.MODES}
ARMS = (*COMMON, *VARIANTS)
OUT = clean.DEV/"pusht-stream-live"
ALLOC = "26577cb6893277b5073cf0e6d26d0117b8c5af419c2106b4cc39fe64b9aa8fe5"


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(live.__file__), ROOT/"mqr/jepa/signed_stream.py",
             ROOT/"mqr/jepa/temporal_planes.py", ROOT/"analysis/mqr_jepa_temporal_planes.py",
             ROOT/"analysis/mqr_jepa_stream_live.py", ROOT/"experiments/mqr_jepa_temporal_planes.py",
             ROOT/"experiments/mqr_jepa_signed_stream.py", Path(signed.__file__))
    return {**signed.versions(), **{str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in files}}


def directory(pilot: Path | None) -> Path:
    if pilot is None:
        return OUT
    check(HOME/"cache" in pilot.resolve().parents, "Use a separate local wiring folder")
    return pilot.resolve()


def setup(pilot: bool) -> tuple[dict, dict]:
    """Do not load earlier learned readouts. Every stream starts with empty normal equations."""
    if pilot:
        n, weights, draws = 12, (3072,), (32171, 32173)
        facts = source_facts(HOME, "pusht", "dev", n, list(draws))
        manifests = {d: HOME/"cache/dev-v2-pusht-400.json" for d in draws}
    else:
        paths, allocation, lengths = clean.prepare()
        check(allocation == panel.selection(clean.OUT, ALLOC)["design"]["assignments"], "Reassigned sources")
        n, weights, draws = 100, TRAIN, clean.GROUPS["reserve"][12:]
        manifests = {d: paths[d] for d in draws}
        facts = {d: dict(starts=dev_starts(read(paths[d])["splits"]["test"], lengths, n, d),
                         manifest_sha256=e1.sha256_file(paths[d]),
                         action_statistics_sha256=allocation["action_statistics"]) for d in draws}
    sources = {episode for d in draws for episode, _ in facts[d]["starts"]}
    check(pilot or len(sources) == 1200, "Incorrect independent origin count")
    design = dict(pilot=pilot, task="pusht", split="dev", n=n, weights=list(weights), draws=list(draws),
                  origins=len(sources), inputs={str(d): v for d, v in facts.items()}, arms=list(ARMS),
                  primary="past_adaptive", mechanism="past_action_matched", allocation=ALLOC,
                  configs={m: asdict(live.Policy(m)) for m in VARIANTS}, code=versions(),
                  parent=panel.sources(), runtime=panel.environment())
    return design, manifests


def snapshot(learner: live.OnlineReadouts, number: int) -> tuple[dict, dict]:
    heads = learner.begin(number)
    record = {}
    for name, model in learner.models.items():
        stat = [v.cpu().numpy() for v in (model.gram, model.rhs) if v is not None]
        w = heads[name]
        record[name] = dict(rows=model.count, statistics=[digest(v) for v in stat],
                            statistic_bytes=sum(v.nbytes for v in stat),
                            head=None if w is None else w.tolist(),
                            head_sha256=None if w is None else digest(w.cpu().numpy()))
    return heads, record


def ledger(folder: Path, w: int, draw: int, stage: str, info: dict) -> tuple[str, int]:
    path = folder/"learning"/f"s{w}-e{draw}-{stage}.json"
    if path.exists():
        saved = read(path)
        check(saved["content"] == info, "Changed chronological state")
        stamp = saved["time_ns"]
    else:
        stamp = time.time_ns()
        panel.create(path, dict(time_ns=stamp, content=info))
    return e1.sha256_file(path), stamp


def extract(identity: dict, stats: np.ndarray, device: str = "cuda:0") -> FirstSolve:
    """Input whitelist: previously imagined first blocks, slots, z0 and the actual replan embedding."""
    t = identity["trace"]
    blocks = unpack_array(t["initial_blocks"])
    frames = t["identity_latents"]
    path = unpack_array(frames[0])
    slots = t["solver_calls"][1]["slots"] if len(frames) == 2 else []
    current = unpack_array(frames[1])[:, 0] if slots else path[:0, 0]
    commands = physical_commands(blocks, stats)
    check(digest(blocks) == t["solver_calls"][0]["plan_sha256"]
          and digest(stats) == t["action_statistics_sha256"], "Different learning command scale")
    if slots:
        check(np.array_equal(commands[slots], executed(identity)[:25, slots].transpose(1, 0, 2)),
              "Real feedback included an unexecuted command")
    z, y, u, h = [torch.as_tensor(a, device=device) for a in (path[:, 0], path[:, 2:], commands, current)]
    return FirstSolve(z, y, u, torch.tensor(slots, dtype=torch.long, device=device), h,
                      float(np.sqrt(np.square(stats[1]).mean())))


def history_wrapper(instrument, head: torch.Tensor | None):
    """The current solver can only read its frozen [D,2] matrix. It cannot access the learner."""
    def instrumented(upstream, config: live.Policy, trace):
        base = instrument(upstream, RingConfig("identity"), trace)

        class Controller(base):
            def __init__(self, policy, initial_history):
                super().__init__(policy, initial_history)
                model = policy.solver.model
                get_action = model.get_action
                scaler = policy.process["action"].scaler
                stats = np.stack((scaler.mean_, scaler.scale_))
                trace["primitive_mean_scale"] = stats.tolist()
                limit = float(np.sqrt(np.square(stats[1]).mean()))

                @torch.inference_mode()
                def step(*args, **kwargs):
                    nominal = get_action(*args, **kwargs)
                    log = model.ring_log[-1]
                    frames, = trace.pop("_latents")
                    log.update(nominal_sha256=e1.array_digest(nominal),
                               visual_sha256=e1.array_digest(torch.stack(frames, 1)), parameter_updates=0)
                    if len(model.ring_log) == 1:
                        check(self.t == 0, "First solve out of order")
                        return nominal
                    check(self.t == 25 and len(model.ring_log) == 2, "Unexpected solve")
                    raw = nominal.cpu().numpy()
                    u = torch.as_tensor(physical_commands(raw, stats), device=nominal.device)
                    proposal = calibrate(head, frames[0], frames[1], u, limit)
                    revised, err = encode_tail(raw, proposal.cpu().numpy(), stats, config.tail)
                    log.update(nominal=e1.packed_array(raw), adjusted=e1.packed_array(revised),
                               max_roundtrip_error=err, frozen_head=head is not None)
                    return torch.from_numpy(revised).to(nominal)

                model.get_action = step
        return Controller
    return instrumented


def validate(folder: Path, selection: str, d: dict, w: int, draw: int, mode: str, before: str) -> dict:
    name = signed.filename(d, w, draw, mode)
    panel.bind_cell(folder, name, selection)
    r = read(folder/name)
    facts = d["inputs"][str(draw)]
    t = r["trace"]
    check((r["task"], r["split"], r["n_eval"], r["train_seed"], r["eval_seed"], r["mode"], r["actuator"])
          == ("pusht", "dev", d["n"], w, draw, mode, "nominal")
          and r["stream_selection"] == selection and r["prior"] == before
          and r["starts"] == facts["starts"] and r["manifest_sha256"] == facts["manifest_sha256"]
          and t["action_statistics_sha256"] == facts["action_statistics_sha256"]
          and d["runtime"] == dict(gpu=r["physical_gpu_uuid"], render=r["render_environment"]),
          "Changed data, runtime or selection")
    original = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
    check(r["upstream_sha256"] == e1.sha256_file(original)
          and r["episode_successes"] == read(original)["metrics"]["episode_successes"], "Upstream outcome drift")
    reset.validate(r)
    if mode in COMMON:
        check_cell(r)
    if mode == "direct":
        return r
    base = read(folder/signed.filename(d, w, draw, "direct"))
    panel.validate_pair(base, r)
    if mode == "identity":
        check(t["solver_calls"] == base["trace"]["solver_calls"] and
              t["all_actions_sha256"] == base["trace"]["all_actions_sha256"]
              and t["live_steps"] == base["trace"]["live_steps"]
              and r["episode_successes"] == base["episode_successes"], "Instrumented replay mismatch")
        return r
    check(r["adapter"] == d["configs"][mode] and
          digest(np.array(t["primitive_mean_scale"])) == t["action_statistics_sha256"], "Different policy")
    ref = read(folder/signed.filename(d, w, draw, "identity"))["trace"]
    timing = r["solver_timing"]
    calls = t["solver_calls"]
    steps = t["live_steps"]
    check(len(steps) == len(r["episode_successes"]) == d["n"] and set(r["episode_successes"]) <= {0, 1}
          and sum(r["episode_successes"]) == r["successes"] and
          all(1 <= n <= 50 and (ok or n == 50) for n, ok in zip(steps, r["episode_successes"]))
          and max(steps) == t["primitive_steps"] and len(calls) == (max(steps)+24)//25
          and len(calls) == len(t["plans"]) == timing["num_solves"] == len(ref["solver_calls"])
          and timing["forward_calls_sum"] == len(calls)*5
          and all(timing[k+"_sum"] == 0 for k in ("get_cost_calls", "candidate_action_sequences",
                  "candidate_action_steps", "configured_candidate_sequences_per_solve",
                  "configured_candidate_action_steps_per_solve", "candidate_sequences",
                  "final_mean_rescored_sequences")), "Changed inference or stop rule")
    for j, plan in enumerate(t["plans"]):
        ref_call = ref["solver_calls"][j]
        check(plan["forward_calls"] == 5 and plan["parameter_updates"] == 0 and
              plan["slots"] == calls[j]["slots"] == ref_call["slots"]
              and plan["visual_sha256"] == ref["identity_latents"][j]["sha256"]
              and plan["nominal_sha256"] == ref_call["plan_sha256"]
              and (not j or 0. <= plan["max_roundtrip_error"] <= 1.e-6), "Different control or learning input")
    x, y = executed(r), executed(base)
    for i, end in enumerate(steps):
        n = min(end, base["trace"]["live_steps"][i], 35)
        check(np.array_equal(x[:n, i], y[:n, i]), "Intervention before step 36")
    return r


def run(folder: Path, lock: str, d: dict, manifests: dict) -> None:
    original = e1.run_cell
    learner, current, previous, opened, payload, prior, heads = None, None, None, None, None, None, None
    sequence = iter((w, draw, m) for w in d["weights"] for draw in d["draws"] for m in d["arms"])

    def dispatch(evaluator, args, task, w, draw, mode, policy, fallback, pairs, gpu):
        nonlocal learner, current, previous, opened, payload, prior, heads
        check(args.out == folder and args.split == "dev" and args.n_dev == d["n"] and task == "pusht"
              and (w, draw, mode) == next(sequence), "Unregistered or reordered call")
        number = d["draws"].index(draw)
        if mode == "direct":
            if not number:
                learner = live.OnlineReadouts()
                previous, current = None, w
            check(w == current and learner.number == number, "History crossed a boundary")
            heads, recorded = snapshot(learner, number)
            prior, opened = ledger(folder, w, draw, "before",
                                   dict(records=recorded, previous=previous, selection=lock, batch=number))
            payload = {}
        name = signed.filename(d, w, draw, mode)
        if not (folder/name).exists():
            panel.bind_cell(folder, name, lock, before=True)
            print("Stream live", w, draw, mode, flush=True)
            archive = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
            check(not archive.exists(), "Preserve the prior attempt")
            log = HOME/"log"/(folder.name+"-"+name+f"-{time.time_ns()}.txt")

            def adapter(**kwargs):
                check(kwargs["mode"] == mode and kwargs["gain"] == 1., "Unexpected controller")
                return live.Policy(mode)

            def record(path, row):
                check(path == folder/name and versions() == d["code"], "Code changed during control")
                row.update(stream_selection=lock, prior=prior, upstream_sha256=e1.sha256_file(archive),
                           paired_reset=dict(receipt))
                reset.validate(row)
                panel.create(path, row)

            instrument = e1.instrumented_history
            if mode not in COMMON:
                instrument = history_wrapper(instrument, heads[VARIANTS[mode]])
            with patch.object(e1, "write_json", record), reset.common_prefix(evaluator.swm.World, draw) as receipt, \
                    patch.object(e1, "instrumented_history", instrument), \
                    patch.object(intact_ring, "RingConfig", RingConfig if mode in COMMON else adapter), \
                    log.open("x") as stream, redirect_stdout(stream):
                original(evaluator, args, task, w, draw, mode, policy, manifests[draw], pairs, gpu)
        row = validate(folder, lock, d, w, draw, mode, prior)
        check(opened < row["rollout_started_ns"], "Readout was not committed before planning")
        payload[mode] = row
        if mode == ARMS[-1]:
            check(tuple(payload) == ARMS, "Partial batch not eligible for learning")
            state = np.array(payload[d["primary"]]["trace"]["primitive_mean_scale"])
            batch = extract(payload["identity"], state)
            info = learner.complete(number, batch)
            inputs = {m: e1.sha256_file(folder/signed.filename(d, w, draw, m)) for m in ARMS}
            previous, end = ledger(folder, w, draw, "after", dict(rows=info, before=prior, inputs=inputs))
            check(end > max(r["rollout_finished_ns"] for r in payload.values()), "Observed partial batch")
            if not number:
                check(all(r["trace"]["all_actions_sha256"] == payload["direct"]["trace"]["all_actions_sha256"]
                          for r in payload.values()), "Warm initialization")
            payload = None
            print("Committed stream batch", w, number, flush=True)
        return row

    argv = [__file__, "--out", str(folder), "--split", "dev", "--tasks", "pusht", "--gain", "1",
            "--train-seeds", *map(str, d["weights"]), "--n-dev", str(d["n"]),
            "--eval-seeds", *map(str, d["draws"]), "--modes", *d["arms"]]
    with patch.object(e1, "MODES", (*e1.MODES, *VARIANTS)), patch.object(e1, "run_cell", dispatch), \
            patch.object(sys, "argv", argv):
        e1.main()
    check(next(sequence, None) is None and learner.number == len(d["draws"]) and not learner.pending,
          "Unfinished stream")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("pilot", "freeze", "run"))
    p.add_argument("--pilot", type=Path)
    p.add_argument("--selection")
    args = p.parse_args()
    dest = directory(args.pilot)
    cfg, paths = setup(args.pilot is not None)
    if args.command in ("pilot", "freeze"):
        check(not dest.exists() and (args.command == "pilot") == cfg["pilot"], "Preserve previous runs")
        panel.create(dest/"design.json", dict(design=cfg, created_ns=time.time_ns()))
        stamp = e1.sha256_file(dest/"design.json")
        print("Selection", stamp, flush=True)
        if args.command == "freeze":
            sys.exit(0)
    else:
        stamp = args.selection or ""
    check(panel.selection(dest, stamp)["design"] == cfg, "Changed design")
    run(dest, stamp, cfg, paths)
    check(cfg == setup(cfg["pilot"])[0], "Changed inputs during the stream")
    print("Completed stream live", flush=True)
