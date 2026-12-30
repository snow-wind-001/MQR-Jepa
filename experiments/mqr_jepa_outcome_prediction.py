"""Exploratory ablations of JEPA pretraining and action probes on PushCube v4.

Preserve the primary study. Compare a separately retrained source without the
forward prediction loss, a probe-only intervention, and the recorded joint run.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.mqr_jepa_outcome_validation import DEFAULT, holm, load_run, paired
from experiments import mqr_jepa_outcome_control as study
from mqr.jepa.grow_prediction import open_loop_errors
from mqr.jepa.grow_world_model import (
    BALANCED_BASE_KWARGS, MQRJEPAGrowConfig, MQRJEPAGrowWorldModel, train_grow_world_model,
)
from mqr.jepa.push_history import DirectionReadout, PrefixTrace, prefix_trace
from mqr.jepa.sadl import effective_rank
from mqr.jepa.push_value import PushValueAgent, ValueConfig


def zero_loss_model(seed: int, cache: Path, source: dict, training: list,
                    *, train: bool = False) -> tuple[MQRJEPAGrowWorldModel, dict]:
    """Use the exact same initialization, minibatches, steps and remaining losses."""
    recipe = study.SOURCE
    cfg = replace(MQRJEPAGrowConfig(**source["config"]), w_pred=0.)
    protocol = dict(joint_key=source["key"], base=asdict(cfg), balanced=PROFILE, seed=seed)
    key = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    path = cache / f"zero_prediction_{seed}_{key[:16]}.pt"
    if not path.exists() and train:
        start = time.perf_counter()
        model = train_grow_world_model(
            training, replace(cfg, **PROFILE), seed=seed, steps=recipe.base_train_steps,
            batch_size=recipe.base_batch_size, lr=recipe.base_lr, device=source["device"]).cpu()
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(dict(key=key, state=model.state_dict(), config=asdict(cfg),
                        training_s=time.perf_counter() - start, device=source["device"],
                        gpu_uuid=os.environ.get("CUDA_VISIBLE_DEVICES")), tmp)
        tmp.replace(path)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["key"] != key or saved["config"] != asdict(cfg):
        raise ValueError("Incorrect source ablation checkpoint")
    model = MQRJEPAGrowWorldModel(cfg)
    model.load_state_dict(saved.pop("state"))
    saved["state_file_sha256"] = sha256(path.read_bytes()).hexdigest()
    return model.eval().requires_grad_(False), saved


PROFILE = BALANCED_BASE_KWARGS if study.SOURCE.balanced_base else {}


def prepare(seeds: list[int], cache: Path) -> None:
    """Use physical GPU 0 with the source cache from the paired development run."""
    study.check_seeds(seeds)
    torch.set_num_threads(1)
    uuid = study._pin_gpu_zero()
    for seed in seeds:
        training = study.source_stream(seed)
        _, joint = study.load_source(seed, cache, "cuda:0", study.source_view(training))
        if uuid != joint["gpu_uuid"]:
            raise RuntimeError("The nominal model was trained on a different GPU")
        _, meta = zero_loss_model(seed, cache, joint, training, train=True)
        print(f"[no prediction loss] {seed} {uuid} {meta['training_s']:.1f}s", flush=True)


@dataclass(frozen=True)
class ProbeControl:
    """Replace only the five query responses, holding the learned prefix fixed."""

    readout: DirectionReadout
    initial: MQRJEPAGrowWorldModel | None

    @staticmethod
    @torch.no_grad()
    def substitute(trace: PrefixTrace, initial: MQRJEPAGrowWorldModel | None) -> PrefixTrace:
        if initial is None:
            # Five copies preserve the feature dimension and the ridge normalization.
            probes = trace.probes[:, :trace.z.shape[-1]].repeat(1, 5)
        else:
            z = trace.z[:, -1].repeat_interleave(5, dim=0)
            m = trace.mem.repeat_interleave(5, dim=0)
            h = trace.dyn.repeat_interleave(5, dim=0)
            actions = z.new_tensor([[0., 0.], [0., .6], [0., -.6], [.6, 0.], [-.6, 0.]]).repeat(len(trace.z), 1)
            probes = (initial.predict_next(z, m, actions, h_dyn=h)
                      - initial.predict_next(z, torch.zeros_like(m), actions, h_dyn=h)).view(len(trace.z), -1)
        return replace(trace, probes=probes)

    def score(self, trace: PrefixTrace) -> np.ndarray:
        return self.readout.score(self.substitute(trace, self.initial))

    @classmethod
    def fit(cls, policy: PushValueAgent, demos: list,
            initial: MQRJEPAGrowWorldModel | None) -> ProbeControl:
        x = np.stack([demo.prefix for demo in demos])
        if policy.cfg.neutral_body:
            x[:, :, :23] = policy.body_reference
        a = np.stack([demo.staging_actions for demo in demos])
        g = np.stack([demo.goal_obs for demo in demos])
        trace = prefix_trace(policy.model, torch.from_numpy(x), torch.from_numpy(a), torch.from_numpy(g))
        modified = cls.substitute(trace, initial)
        return cls(DirectionReadout.fit(modified, demos, "probe"), initial)


@torch.no_grad()
def control(seed: int, arm: str, model: MQRJEPAGrowWorldModel, initial: MQRJEPAGrowWorldModel,
            demos: list, data: study.stream.ContinualStreamV4, reference: list[dict]) -> tuple[list, list]:
    """Refit on identical source-only outcomes. Only the factual branch learns."""
    policy = PushValueAgent(model, demos, ValueConfig(seed=seed))
    if arm in ("probe_reset", "zero_command"):
        policy.direction = ProbeControl.fit(policy, demos, initial if arm == "probe_reset" else None)
    env = study.stream.ContinualRobotEnvWrapper()
    rows, traces = [], []
    for ep, expected in zip(data.episodes, reference, strict=True):
        h = policy.encode(ep.obs_seq, ep.hist_actions, ep.goal_obs)
        decision = policy.decide(h)
        servo = policy.servo(decision)
        result = study.execute(env, ep, servo)
        policy.finish(decision, servo, success=result.success)
        signature = sha256(result.actions.tobytes()).hexdigest()
        same = signature == expected["actions_sha256"]
        if arm == "joint":
            if not same or result.success != expected["success"] or decision.ring_version != expected["version"]:
                raise RuntimeError("Primary run mismatch")
            traces.append(result)
        rows.append(dict(index=ep.episode_idx, phase=ep.phase_name, side=decision.side, success=result.success,
                         ring_id=decision.ring_id, steps=len(result.actions), same_actions=same, wall=result.wall))
    return rows, traces


@torch.no_grad()
def predict(model: MQRJEPAGrowWorldModel, data: study.stream.ContinualStreamV4,
            runs: list[study.Rollout]) -> dict:
    """Use identical executed joint trajectories. Scale each prediction by latent persistence."""
    episodes = data.episodes
    width = max(len(ep.hist_actions) + len(r.actions) for ep, r in zip(episodes, runs, strict=True))
    obs = torch.zeros(len(runs), width + 1, 27)
    actions = torch.zeros(len(runs), width, 2)
    mask = torch.zeros(len(runs), width, dtype=torch.bool)
    for i, (ep, r) in enumerate(zip(episodes, runs)):
        start = len(ep.hist_actions)
        end = start + len(r.actions)
        obs[i, :end+1] = torch.as_tensor(np.vstack((ep.obs_seq[:-1], r.obs)))
        actions[i, :end] = torch.as_tensor(np.vstack((ep.hist_actions, r.actions)))
        mask[i, start:end] = True
    out = model.forward_sequence(obs, actions)
    z = out["z_seq"]
    scores = open_loop_errors(model, z, out["m_seq"], out["h_dyn_seq"], actions, mask, 0)
    forecasts = {}
    for horizon, (mse, n) in scores.items():
        valid = mask.unfold(1, horizon, 1).all(-1)
        if not torch.equal(n, valid.sum(1)) or not (n > 0).all():
            raise RuntimeError("Invalid origin count")
        persistence = (z[:, horizon:] - z[:, :-horizon]).square().mean(-1)
        persistence = (persistence * valid).sum(1) / n
        forecasts[str(horizon)] = dict(mse=mse.tolist(), persistence=persistence.tolist(), starts=n.tolist())
    # Equal masks and contact trajectories for representation rankings across models.
    non_noise = mask & torch.tensor([not ep.is_noise_phase for ep in episodes])[:, None]
    rank = {key: effective_rank(out[key][:, :-1][non_noise]) for key in ("h_enc_seq", "z_seq", "m_seq")}
    return dict(rank=rank, forecasts=forecasts)


def evaluate(seed: int, cache: Path, reference: dict) -> dict:
    torch.set_num_threads(1)
    training = study.source_stream(seed)
    demos = study.source_view(training)
    joint, meta = study.load_source(seed, cache, "cuda:0", demos)
    if meta["state_file_sha256"] != reference["source"]["state_file_sha256"]:
        raise RuntimeError("Unmatched source checkpoint")
    zero, other_meta = zero_loss_model(seed, cache, meta, training)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        initial = MQRJEPAGrowWorldModel(joint.cfg).eval().requires_grad_(False)
    reset = joint.clone_model()
    reset.predictor.load_state_dict(initial.predictor.state_dict())
    reset.dyn_pred_residual.load_state_dict(initial.dyn_pred_residual.state_dict())
    data = study.make_stream(seed, 8, training, "standard")
    primary = reference["arms"]["full"]["rows"]
    arms = {}
    for name, model in (("joint", joint), ("probe_reset", joint), ("zero_command", joint),
                        ("all_reset", reset), ("no_prediction_loss", zero)):
        rows, traces = control(seed, name, model, initial, demos, data, primary)
        arms[name] = rows
        if name == "joint":
            factual = traces
    physical = {key: predict(model, data, factual) for key, model in
                (("joint", joint), ("all_reset", reset), ("no_prediction_loss", zero))}
    print("[ablation]", seed, {k: sum(r["success"] for r in v) for k, v in arms.items()}, flush=True)
    return dict(seed=seed, key=meta["key"], source=other_meta, arms=arms, physical=physical)


def summarize(records: list[dict]) -> dict:
    arms = records[0]["arms"]
    phases = list(dict.fromkeys(r["phase"] for r in arms["joint"]))
    totals = {k: {p: sum(r["success"] for rec in records for r in rec["arms"][k] if r["phase"] == p)
                  for p in phases} for k in arms}
    same = {k: sum(r["same_actions"] for rec in records for r in rec["arms"][k]) for k in arms}
    tests = {}
    for cohort, subset in (("nominal_rule_family", {"A", "B", "C", "A_revisit"}),
                           ("novel_rule_family", {"D", "D_revisit", "E"})):
        rates = {name: [float(np.mean([r["success"] for r in rec["arms"][name] if r["phase"] in subset]))
                        for rec in records] for name in arms}
        for arm in list(arms)[1:]:
            tests[cohort + "_" + arm] = paired(rates["joint"], rates[arm])
    # A model's persistence baseline uses its own feature space.
    prediction = {}
    for name in records[0]["physical"]:
        losses = {}
        for h in ("1", "3", "5"):
            values = []
            for rec in records:
                valid = [r["phase"] != "N" for r in rec["arms"]["joint"]]
                forecast = rec["physical"][name]["forecasts"][h]
                num, den = (np.mean(np.asarray(forecast[k])[valid]) for k in ("mse", "persistence"))
                values.append(float(num / max(den, 1e-12)))
            losses[h] = values
            if name != "joint":
                tests[f"normalized_h{h}_{name}"] = paired(values, prediction["joint"]["ratio"][h])
        rank = {key: float(np.mean([rec["physical"][name]["rank"][key] for rec in records]))
                for key in ("z_seq", "m_seq", "h_enc_seq")}
        prediction[name] = dict(ratio=losses, rank=rank)
    for test, adj in zip(tests.values(), holm([test["p_two"] for test in tests.values()])):
        test["p_holm"] = adj
    return dict(counts=totals, same_actions=same, comparisons=tests, prediction=prediction)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--eval-cache-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (args.prepare_only and args.eval_cache_only):
        parser.error("Invalid worker count or cache options")
    plan = json.loads((args.directory / "protocol.json").read_text())
    seeds = plan["seeds"]
    study.check_seeds(seeds)
    if study._file_hashes() != plan["files"] or tuple(seeds) != study.REPLICATION:
        raise RuntimeError("Use the paired development source protocol")
    if not args.eval_cache_only:
        prepare(seeds, args.cache_dir)
    if args.prepare_only:
        return
    primary = load_run(args.directory / "replication_short.json.gz", plan, "short")
    source_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(evaluate, rec["seed"], args.cache_dir, rec) for rec in primary["records"]]
        records = [job.result() for job in jobs]
    if source_hash != sha256(Path(__file__).read_bytes()).hexdigest():
        raise RuntimeError("Ablation code changed during evaluation")
    raw = dict(seeds=seeds, script_sha256=source_hash, source_hashes=plan["files"], records=records)
    study.save_result(args.directory / "prediction_ablation.json.gz", raw)
    summary = summarize(records)
    (args.directory / "prediction_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["counts"], flush=True)


if __name__ == "__main__":
    main()
