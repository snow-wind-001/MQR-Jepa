"""Replay already committed E1 commands to collect intermediate visual targets.

No controller is queried in replay. Do not send any captured image, state,
outcome or inferred correction back to the original or official evaluations.
The first real Direct plan is known before any of these targets. Archives
retain only the visual embeddings and digests, not privileged observations.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_stream_audit import verify_dataset, verify_stream
from experiments import mqr_jepa_intact_eval as e1
from experiments.mqr_jepa_intact_world import close_world

TARGET_STEPS = (5, 15, 25)


class RecordedPolicy:
    """Replay the commanded prefix, with an explicit mask for stopped episodes."""

    def __init__(self, actions: np.ndarray, live_steps: list[int]):
        if actions.ndim != 3 or actions.shape[1] != len(live_steps):
            raise ValueError("Expected a complete [T,B,A] command tensor")
        self.live_steps = np.asarray(live_steps)
        self.step = 0
        self.actions = actions

    def set_env(self, env) -> None:
        check(env.num_envs == self.actions.shape[1], "Wrong number of environments")

    def get_action(self, info) -> np.ndarray:
        stop = np.asarray(info.get("terminated", np.zeros(len(self.live_steps)))).reshape(-1)
        check(self.step < len(self.actions) and np.array_equal(~stop.astype(bool), self.live_steps > self.step),
              "Replay live prefix diverged")
        command = self.actions[self.step].copy()
        self.step += 1
        return command


def replay_batch(context: tuple, task: str, row: dict) -> tuple[dict, dict]:
    """Return re-rendered RGB targets and separate per-primitive termination masks."""
    from omegaconf import OmegaConf

    evaluator, cfg, dataset, _, _ = context
    entry = row["rollout"]
    trace, hidden = entry["trace"], row["hidden"]
    n = len(row["starts"])
    bindings = {"task": task, "split": "dev", "n_eval": n, **entry, "actuator": hidden}
    sent = executed(bindings)
    policy = RecordedPolicy(sent, trace["live_steps"])
    nsteps = min(25, len(sent))
    envs = evaluator.swm.World(**cfg.world, image_shape=(224, 224))
    ports = []
    images, termination = {}, {}
    step = envs.envs.step
    observed = np.zeros(n, dtype=int)

    def record_step(action, mask=None):
        t = policy.step
        ids = np.flatnonzero(np.asarray(policy.live_steps) >= t)
        active = np.ones(n, dtype=bool) if mask is None else np.asarray(mask)
        check(np.array_equal(np.flatnonzero(active), ids) and np.array_equal(sent[t-1, ids], action[ids]),
              "Environment did not receive the committed command")
        result = step(action, mask=mask)
        _, _, term, trunc, info = result
        observed[ids] += 1
        check(not trunc.any(), "Early truncation")
        expected = (np.asarray(entry["episode_successes"], dtype=bool) & (policy.live_steps == t))
        check(np.array_equal(term, expected), "Termination bit differs during replay")
        if t in TARGET_STEPS:
            images[t] = (ids, info["pixels"][ids, -1].copy())
            termination[t] = term[ids].tolist()
        return result

    try:
        if hidden != "nominal":
            e1.validate_actuator("dev", task, hidden)
            for wrapper in envs.envs.envs:
                obj = wrapper.unwrapped
                port = e1.HiddenActuator(obj.step, hidden)
                obj.step = port
                ports.append(port)
        envs.set_policy(policy)
        with patch.object(envs.envs, "step", record_step):
            scores = envs.evaluate(dataset=dataset, episodes_idx=[e for e, _ in row["starts"]],
                                   start_steps=[s for _, s in row["starts"]], eval_budget=nsteps, goal_offset=25,
                                   callables=OmegaConf.to_container(cfg.eval.callables, resolve=True), video=None)
        check(np.array_equal(observed, np.minimum(25, policy.live_steps)), "Extra or missing environment transition")
        check(np.array_equal(scores["episode_successes"], np.asarray(policy.live_steps) <= 25),
              "First-plan scores changed")
        if ports:
            from analysis.mqr_jepa_intact_audit import applied
            expected = applied(bindings)
            for i, port in enumerate(ports):
                check(np.array_equal(np.asarray(port.applied), expected[:observed[i], i]),
                      "Wrong effective actuator commands")
        return images, termination
    finally:
        for port in ports:
            port.step.__self__.step = port.step
        close_world(envs)


def prepare(home: Path, task: str, seed: int, batch_size: int) -> tuple:
    """Create the original RGB transform and strictly loaded E1 encoder."""
    from hydra import compose, initialize_config_dir
    import eval as evaluator

    check(Path(evaluator.__file__).resolve() == e1.REFERENCE/"eval.py", "Unexpected evaluator")
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name=task, overrides=[f"eval.num_eval={batch_size}", f"cache_dir={home}"])
    cfg.world.max_episode_steps = 100
    policy = e1.checkpoint(home, task, seed)
    data = evaluator.get_dataset(cfg, cfg.eval.dataset_name)
    model = evaluator.swm.wm.utils.load_pretrained(policy).eval().requires_grad_(False).to("cuda")
    processor = evaluator.swm.policy.BasePolicy(transform={"pixels": evaluator.img_transform(cfg)})
    return evaluator, cfg, data, model, processor


@torch.inference_mode()
def observe(context: tuple, task: str, row: dict) -> dict:
    """No future encoder call takes place until this batch's simulation is complete."""
    from sdpa_policy import sdpa_kernel_context

    targets, endings = replay_batch(context, task, row)
    model, processor = context[-2:]
    trace = row["rollout"]["trace"]
    goals = {}
    for t, (indices, rgb) in sorted(targets.items()):
        prepared = processor._prepare_info({"pixels": rgb[:, None]})["pixels"].to("cuda")
        with sdpa_kernel_context("math"):
            latent = model.encode({"pixels": prepared})["emb"][:, -1].cpu().numpy()
        out = {"rgb_digest": digest(rgb), "live": indices.tolist(), "ends": endings[t],
               "embedding": e1.packed_array(latent)}
        if t == 25 and len(trace["solver_calls"]) == 2:
            mask = ~np.asarray(endings[t])
            live = trace["solver_calls"][1]["slots"]
            check(indices[mask].tolist() == live, "Incorrect real observation slots")
            actual = unpack(trace["identity_latents"][1], len(live))[:, 0]
            check(np.allclose(latent[mask], actual, atol=2e-5, rtol=2e-5), "Mismatch with live solver input")
            out["max_solver_delta"] = float(np.abs(latent[mask]-actual).max())
        goals[str(t)] = out
    return {"batch": row["batch"], "starts": row["starts"], "measurements": goals}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=Path, help="Directory containing the committed development stream")
    parser.add_argument("--task", choices=("tworoom", "pusht"), default="tworoom")
    parser.add_argument("--seed", type=int, choices=e1.TRAINING_SEEDS, default=3072)
    parser.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Collect the first two batches only")
    parser.add_argument("--verify", action="store_true", help="Re-render and compare every byte")
    args = parser.parse_args()
    check(not args.out.exists() or args.verify, "Preserve existing measurements")
    home = args.home.resolve()
    os.environ.update(STABLEWM_HOME=str(home), HF_HUB_OFFLINE="1", SDL_VIDEODRIVER="dummy")
    uuid = e1.bind_gpu()
    source = args.stream/f"{args.task}-s{args.seed}-identity.json"
    original = args.stream/f"{args.task}-s{args.seed}-direct.json"
    record = read(source)
    check(record["train_seed"] == args.seed and record["task"] == args.task
          and record["gpu"] == uuid and record["arm"] == "identity" and not record["smoke"],
          "Requires a matching non-smoke development identity")
    verify_dataset(record, home)
    verify_stream(record, read(original))
    runtime = {k: importlib.metadata.version(k) for k in record["versions"]}
    check(runtime == record["versions"], "Different software release from the committed stream")
    context = prepare(home, args.task, args.seed, record["batch_size"])
    paths = (Path(__file__), ROOT/"experiments/mqr_jepa_intact_world.py", ROOT/"experiments/mqr_jepa_intact_eval.py")
    hashes = {p.name: e1.sha256_file(p) for p in paths}
    rows = []
    for item in (record["rows"][:2] if args.smoke else record["rows"]):
        data = observe(context, args.task, item)
        print(args.task, args.seed, item["batch"], {k: len(v["live"]) for k, v in data["measurements"].items()},
              flush=True)
        rows.append(data)
    check(hashes == {p.name: e1.sha256_file(p) for p in paths}, "Replay sources changed")
    report = {"scope":"development_first_plan_replay", "smoke":args.smoke, "gpu":uuid,
              "task":args.task, "seed":args.seed, "script_sha256":hashes, "environment":runtime,
              "identity_sha256":e1.sha256_file(source), "direct_sha256":e1.sha256_file(original),
              "rows":rows}
    if args.verify:
        check(report == read(args.out), "Different observation replay")
    else:
        e1.write_json(args.out, report)


if __name__ == "__main__":
    main()
