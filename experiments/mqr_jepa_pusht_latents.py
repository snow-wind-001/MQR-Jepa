"""Encode historical PushT arrivals and reproduce the two original Direct plans.

Only the three already-scored development panels in pusht_arrivals are accepted.
The predictor never receives the new endpoint measurements. Contact is retained
in the measurement cache, outside the inputs to any predictor.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, executed, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_visual_plans import solve
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as images

HOME = e1.DEFAULT_HOME
CACHE = HOME/"cache/pusht-latent-arrivals"
FRAMES = images.OUT/"frames.json"
OUTPUT = images.OUT/"encoded.json"


def code() -> dict:
    return {**e1.runtime_hashes(), "replay": e1.sha256_file(Path(images.__file__)),
            "plans": e1.sha256_file(ROOT/"analysis/mqr_jepa_visual_plans.py"),
            "collector": e1.sha256_file(Path(__file__))}


def scaling(archive, metadata: dict) -> dict:
    from sklearn.preprocessing import StandardScaler

    ids = archive["episode_idx"][:].ravel()
    actions = archive["action"][:]
    result = {}
    for name, (_, _, prefix) in images.PANELS.items():
        draws = sorted({r["draw"] for r in metadata.values() if r["panel"] == name})
        groups = [read(HOME/"cache"/f"{prefix}-pusht-{draw}.json")["splits"] for draw in draws]
        train = groups[0]["train"]
        test = set().union(*(k["test"] for k in groups))
        check(len(test) == 600 and test.isdisjoint(train) and all(x["train"] == train for x in groups),
              "Mismatched scaling pool")
        x = actions[np.isin(ids, train)]
        result[name] = StandardScaler().fit(x[np.isfinite(x).all(1)])
    return result


def reached(steps: np.ndarray, slots: list[int], offset: int, index: np.ndarray,
            times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map (original slot, actual time) to each valid target, including terminal frames."""
    expected = offset + np.arange(5, 26, 5)
    mask = expected[None, :] <= steps[slots, None]
    keys = np.array(slots)[:, None]*51 + expected
    table = index.astype(np.int64)*51 + times
    check(np.all(np.diff(table) > 0), "Duplicate or unordered arrivals")
    lookup = np.searchsorted(table, keys[mask])
    check((lookup < len(table)).all() and np.array_equal(table[lookup], keys[mask]), "Unobserved frame")
    return mask, lookup


def starting_actions(row: dict, archive) -> np.ndarray:
    actions = np.zeros((row["n_eval"], 5, 2), dtype=np.float32)
    for i, (episode, step) in enumerate(row["starts"]):
        k = int(archive["ep_offset"][episode])+step
        if step:
            m = min(step, 5)
            actions[i, -m:] = np.nan_to_num(archive["action"][k-m:k])
    check(digest(actions) == row["trace"]["initial_history_sha256"], "Unmatched initial history")
    return actions


@torch.inference_mode()
def collect(key: str, meta: dict, archive, scaler, model, processor) -> tuple[dict, dict]:
    """Create one row per solve, with [B,5,D] predictions and reached observations."""
    file = images.DEV/images.PANELS[meta["panel"]][0]/f"{key}-identity.json"
    check(e1.sha256_file(file) == meta["identity"], "Unverified identity plan")
    row = read(file)
    trace = row["trace"]
    steps = np.asarray(trace["live_steps"])
    sent = executed(row)
    stats = np.stack([scaler.mean_, scaler.scale_])
    check(digest(stats) == trace["action_statistics_sha256"], "Changed action scaling")
    with np.load(images.CACHE/(key+".npz"), allow_pickle=False) as f:
        frames = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in frames.items()} == meta["arrays"], "Unverified frame")
    ids, times = frames["slot"], frames["step"]
    samples = []
    for i in range(0, len(ids), 48):
        rgb = frames["rgb"][i:i+48, None]
        x = processor._prepare_info({"pixels": rgb})["pixels"].to("cuda:0")
        samples.append(model.encode({"pixels": x})["emb"][:, -1].cpu().numpy())
    actual = np.concatenate(samples)
    check(actual.shape == (len(ids), 192) and np.isfinite(actual).all(), "Malformed image encoding")
    result, errors = [], []
    for j, call in enumerate(trace["solver_calls"]):
        slots = call["slots"]
        n = len(slots)
        check(slots == np.flatnonzero(steps > 25*j).tolist(), "Changed live order")
        path = unpack(trace["identity_latents"][j], n).astype(np.float32)
        prior = sent[20:25, slots].transpose(1, 0, 2).astype(np.float32) if j else starting_actions(row, archive)
        history = scaler.transform(prior.reshape(-1, 2)).reshape(n, 1, 10)
        check(digest(history) == call["inputs"]["action"], "Unmatched actor history")
        if j:
            mask = (times == 25) & (steps[ids] > 25)
            pixels = processor._prepare_info({"pixels": frames["rgb"][mask, None]})["pixels"]
            check(ids[mask].tolist() == slots and digest(pixels) == call["inputs"]["pixels"],
                  "Incorrect replan pixels")
            check(np.allclose(actual[mask], path[:, 0], rtol=2e-5, atol=2e-5), "Replan representation changed")
            errors.append(float(np.abs(actual[mask]-path[:, 0]).max()))
        scales = []

        def capture(_, __, output):
            scales.append(output[1].detach().cpu().numpy())

        handle = model.intent_actor.register_forward_hook(capture)
        try:
            actions, imagined = solve(model, path, history)
        finally:
            handle.remove()
        check(len(scales) == 5 and digest(actions) == call["plan_sha256"]
              and np.array_equal(imagined, path[:, 2:]), "Reconstructed Direct path changed")
        physical = inverse_transform(actions, stats)
        for pos, slot in enumerate(slots):
            stop = min(steps[slot], (j+1)*25)
            check(np.array_equal(physical[pos, :stop-j*25], sent[j*25:stop, slot]), "Unissued plan")
        valid, lookup = reached(steps, slots, j*25, ids, times)
        truth = np.zeros_like(imagined)
        truth[valid] = actual[lookup]
        contact = np.zeros_like(valid, dtype=np.int8)
        contact[valid] = frames["contact_steps"][lookup]
        result.append(dict(start=path[:, 0], goal=path[:, 1], previous=history[:, 0], path=imagined,
                           commands=actions, log_std=np.stack(scales, axis=1), observed=truth, valid=valid,
                           contact=contact, plan=np.full(n, j, dtype=np.int8), slots=np.asarray(slots),
                           sources=np.array(row["starts"])[slots], draw=np.full(n, meta["draw"])))
    fields = {k: np.concatenate([v[k] for v in result]) for k in result[0]}
    check(fields["valid"].sum() == len(ids) and not (~fields["valid"][:, :-1] & fields["valid"][:, 1:]).any()
          and all(np.isfinite(x).all() for x in fields.values()), "Unmatched arrival counts")
    return fields, dict(sha256={k: digest(x) for k, x in fields.items()}, observation_count=len(ids),
                        max_solver_error=max(errors, default=0.), replan=len(fields["start"])-len(steps),
                        scaler=stats.tolist(), checkpoint=row["checkpoint"]["sha256"])


def load(key: str, report: dict) -> dict:
    """Read only arrays with verified dtype, shape and byte order."""
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    check({k: digest(x) for k, x in data.items()} == report["sha256"], "Changed encoded sample")
    return data


def main() -> None:
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--check-one", action="store_true")
    args = parser.parse_args()
    check(not (args.verify and args.check_one), "Select one operation")
    gpu = e1.bind_gpu()
    receipt = read(FRAMES)
    check(receipt["inputs"] == images.groups() and receipt["code"] == e1.sha256_file(Path(images.__file__))
          and receipt["protocol"] == e1.sha256_file(images.PROTOCOL), "Unverified rendered inputs")
    panels = receipt["panels"]
    inputs = code()
    records = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    processor = evaluator.swm.policy.BasePolicy(transform={"pixels": transform})
    with h5py.File(HOME/"datasets/pusht_expert_train.h5") as f, sdpa_kernel_context("math"):
        scalers = scaling(f, panels)
        for w in TRAIN:
            weights = e1.checkpoint(HOME, "pusht", w)
            verified = e1.sha256_file(HOME/"checkpoints"/weights)
            model = evaluator.swm.wm.utils.load_pretrained(weights).eval().requires_grad_(False).to("cuda:0")
            for key, meta in sorted(panels.items()):
                if meta["weight"] != w:
                    continue
                fields, item = collect(key, meta, f, scalers[meta["panel"]], model, processor)
                check(item["checkpoint"] == verified, "Changed visual weights")
                records[key] = dict(**item, panel=meta["panel"], weight=w, draw=meta["draw"])
                print("Arrival", key, item["observation_count"], item["max_solver_error"], flush=True)
                if args.check_one:
                    return
                path = CACHE/(key+".npz")
                if path.exists() or args.verify:
                    load(key, item)
                else:
                    with path.open("xb") as fp:
                        np.savez_compressed(fp, **fields)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(len(records) == 54 and inputs == code() and
          sum(x["observation_count"] for x in records.values()) == receipt["images"], "Missing observations")
    images.save(OUTPUT, dict(scope=receipt["scope"], panels=records, code=inputs, gpu=gpu,
                             frames_sha256=e1.sha256_file(FRAMES)), args.verify)
    print("Verified", len(records), receipt["images"], flush=True)


if __name__ == "__main__":
    main()
