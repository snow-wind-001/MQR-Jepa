"""Commit Direct plans and paired open-loop predictions before any counterfactual simulation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_temporal_replan as prior

e1, clips, sha = prior.e1, prior.clips, prior.sha
HOME, OUT, CACHE = clips.HOME, clips.OUT.parent/"secants", clips.HOME/"cache/secants"
PARTS = (("fit", 960), ("validation", 192), ("diagnostic", 768))
BATCH, COUNT, SEED = 16, sum(n for _, n in PARTS), 97471
AMPLITUDE = .12
ARMS = ("direct", "move_plus", "move_minus", "shape_plus", "shape_minus")
POOL = dict(tworoom=8201, pusht=4096, reacher=8734, cube=9042)
CLEAR = OUT.parents[1]/"clear_v08/sources"
PUSH = "38440db43e78968fb061f547f42e153db919cecbf27d2977d2db39539ca9c028"
PATTERNS = np.asarray([[1,1,-1,-1,0], [1,-1,1,-1,0], [1,-1,-1,1,0]], dtype=np.int8)


def roots(task: str, pilot: int) -> tuple[Path, Path]:
    check(task in TASKS and type(pilot) is int and pilot >= 0, "Unknown input panel")
    cache = CACHE/(f"pilot{pilot}" if pilot else "native")/task/"inputs"
    return (cache if pilot else OUT/task/"inputs"), cache


def manifests(task: str) -> list[Path]:
    cache = HOME/"cache"
    files = [cache/f"dev-v2-{task}-400.json"]
    if task == "reacher":
        files += [cache/f"{prefix}-reacher-{draw}.json" for prefix in ("guard", "guard-v2")
                  for draw in (36103, 36209, 36313)]
        files += [cache/"reacher-views-34031.json"]
    return files


def pool(task: str, lengths: np.ndarray) -> np.ndarray:
    """Only the intersection of registered training splits can supply a starting state."""
    check(lengths.ndim == 1 and lengths.dtype == np.int64, "Malformed source index")
    allowed = set(range(len(lengths)))
    for path in manifests(task):
        manifest = read(path)
        train = manifest["splits"]["train"]
        check(len(set(train)) == len(train) and set(train) <= set(range(len(lengths)))
              and manifest["episode_lengths_sha256"] == sha256(lengths.tobytes()).hexdigest(),
              "Unrecognized training pool")
        allowed.intersection_update(train)
    old = read(CLEAR/(task+".json"))
    if task == "tworoom":
        previous = np.random.default_rng(631183).choice(sorted(allowed), size=768, replace=False)
        allowed.difference_update(previous)
    allowed.difference_update(e for v in old["manifests"].values() for e, _ in v["starts"])
    if task == "pusht":
        path = clips.OUT/"clips.json"
        check(sha(path) == PUSH, "Missing approved fit clips")
        windows = np.asarray(read(path)["windows"][:POOL[task]], dtype=np.int64)
        check(set(windows[:, 0]) <= allowed and np.all(windows[:, 1] >= 0)
              and np.all(windows[:, 1]+40 <= lengths[windows[:, 0]]), "Non-fit PushT origin")
    else:
        windows = np.asarray([[e, -1] for e in sorted(allowed) if lengths[e] > 25], dtype=np.int64)
    check(len(windows) == len(set(windows[:, 0])) == POOL[task], "Unregistered training inputs")
    return windows


def allocate(windows: np.ndarray, lengths: np.ndarray, task: str, pilot: bool) -> np.ndarray:
    """Sample distinct sources and valid t+25 goals. The pilot uses a separate tail."""
    check(windows.ndim == 2 and windows.shape[1] == 2 and len(windows) >= COUNT+BATCH
          and np.issubdtype(windows.dtype, np.integer) and np.issubdtype(lengths.dtype, np.integer)
          and lengths.ndim == 1 and len(np.unique(windows[:, 0])) == len(windows)
          and np.all((windows[:, 0] >= 0) & (windows[:, 0] < len(lengths))), "Bad fit allocation")
    rng = np.random.default_rng([SEED, list(TASKS).index(task), 0])
    ids = rng.permutation(len(windows))[:COUNT+BATCH]
    result = windows[ids].copy()
    m = lengths[result[:, 0]] - 25
    check(np.all(m > 0), "Short trajectory")
    if task != "pusht":
        check(np.all(result[:, 1] == -1), "Unexpected preselected times")
        result[:, 1] = rng.integers(0, m)
    check(np.all((0 <= result[:, 1]) & (result[:, 1] < m)), "Invalid goal timestamp")
    return result[COUNT:] if pilot else result[:COUNT]


def series(task: str, pilot: bool) -> tuple[np.ndarray, np.ndarray]:
    """Unit directions independent of the starts and three balanced temporal sequences."""
    n = COUNT+BATCH
    rng = np.random.default_rng([SEED, list(TASKS).index(task), 1])
    xyz = rng.normal(size=(n, 5 if task == "cube" else 2))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    xyz *= rng.choice([-1, 1], size=(n, 1))
    indices = np.arange(n)
    pattern = PATTERNS[((indices//(BATCH*3))*BATCH+indices % BATCH) % 3].copy()
    part = slice(COUNT, n) if pilot else slice(COUNT)
    return xyz[part].copy(), pattern[part].copy()


def requests(u: np.ndarray, axes: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    """Return [N,5 arms,5 blocks,5D] standardized requests, with a shared per-row axis."""
    n = len(u)
    check(n > 0 and axes.shape in ((n, 2), (n, 5)) and axes.dtype == np.float64
          and np.allclose(np.linalg.norm(axes, axis=1), 1., rtol=0., atol=1.e-12)
          and patterns.shape == (n, 5) and np.all((patterns[:, None] == PATTERNS).all(-1).any(1))
          and u.shape == (n, 5, axes.shape[1]*5) and u.dtype == np.float32
          and np.isfinite(u).all(), "Wrong perturbation or nominal plan")
    move = np.broadcast_to(AMPLITUDE*np.tile(axes, 5)[:, None], u.shape)
    shape = move*patterns[:, :, None]
    values = np.stack((u, u+move, u-move, u+shape, u-shape), axis=1).astype(np.float32)
    check(np.isfinite(values).all() and np.array_equal(values[:, 3, -1], u[:, -1])
          and np.array_equal(values[:, 4, -1], u[:, -1]), "Unexpected request rounding")
    return values


def batches(pilot: bool) -> list[tuple[str, int, slice]]:
    lo, result = 0, []
    for part, size in ((("pilot", BATCH),) if pilot else PARTS):
        for i in range(0, size, BATCH):
            result.append((f"{part}-{i//BATCH:03}", TRAIN[(lo+i)//BATCH % len(TRAIN)],
                           slice(lo+i, lo+i+BATCH)))
        lo += size
    return result


def stats(task: str) -> np.ndarray:
    source = read(prior.prior.files(task, 3072)[2])
    trace = source["trace"]
    scale = np.asarray(trace["primitive_mean_scale"], dtype=np.float64)
    check(source["task"] == task and source["split"] == "dev"
          and source["statistics"] == "exclude_dev_and_reserved"
          and scale.shape == (2, 5 if task == "cube" else 2) and np.isfinite(scale).all()
          and (scale[1] > 0).all() and digest(scale) == trace["action_statistics_sha256"],
          "Different development scale")
    return scale


def design(task: str, pilot: int, lengths: np.ndarray) -> dict:
    files = [Path(__file__), ROOT/"analysis/mqr_jepa_secant_inputs.py",
             ROOT/"test_mqr_jepa_secant_inputs.py", ROOT/"analysis/mqr_jepa_secant_inputs_protocol.md",
             ROOT/"analysis/mqr_jepa_temporal_replan.py", ROOT/"analysis/mqr_jepa_intact_audit.py",
             ROOT/"analysis/mqr_jepa_intact_guarded.py", ROOT/"experiments/mqr_jepa_predictor_tokens.py",
             Path(prior.__file__), Path(prior.prior.__file__), Path(prior.kernel.__file__),
             Path(prior.kernel.live.__file__), Path(prior.monitor.__file__), Path(clips.__file__),
             ROOT/"experiments/mqr_jepa_pusht_arrivals.py", prior.prior.files(task, 3072)[2],
             HOME/"meta/e1_MANIFEST.json", CLEAR/(task+".json"), *manifests(task),
             ROOT/"experiments/mqr_jepa_intact_stream.py"]
    starts = allocate(pool(task, lengths), lengths, task, bool(pilot))
    axes, patterns = series(task, bool(pilot))
    return dict(task=task, pilot=pilot, origins=starts.tolist(), pool=POOL[task], seed=SEED,
                axes=digest(axes), patterns=digest(patterns), arms=list(ARMS), amplitude=AMPLITUDE,
                weights={k:w for k,w,_ in batches(bool(pilot))}, scale=stats(task).tolist(),
                producer={str(f.relative_to(ROOT)):sha(f) for f in files}, upstream=e1.runtime_hashes(),
                device="cpu", torch=str(torch.__version__), numpy=np.__version__)


@contextmanager
def network(task: str, w: int):
    import stable_worldmodel as swm

    path = e1.checkpoint(HOME, task, w)
    model = swm.wm.utils.load_pretrained(path, cache_dir=HOME).eval().requires_grad_(False)
    check(next(model.parameters()).device.type == "cpu" and model.predictor.pos_embedding.shape[1] == 3
          and not model.predict_residual and torch.get_num_threads() == 1, "Unexpected inference mode")
    before = prior.kernel.fingerprint(model)
    yield model
    check(before == prior.kernel.fingerprint(model), "Changed frozen network")


def visible(archive, starts: list, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read only the two task images and actions strictly before the current observation."""
    previous = np.zeros((len(starts), 5, width), np.float32)
    x, goal = [], []
    for j, (e, t) in enumerate(starts):
        check(0 <= t and t+25 < int(archive["ep_len"][e]), "Goal outside its own episode")
        i = int(archive["ep_offset"][e])+t
        x.append(archive["pixels"][i])
        goal.append(archive["pixels"][i+25])
        n = min(t, 5)
        if n:
            previous[j, -n:] = np.nan_to_num(archive["action"][i-n:i], nan=0., posinf=np.inf, neginf=-np.inf)
    check(np.isfinite(previous).all(), "Nonfinite history")
    return np.stack(x), np.stack(goal), previous


@torch.inference_mode()
def forecast(model, start: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Recurse from [B,192], conditioning only on the corresponding [B,5,5D] requests."""
    z = torch.from_numpy(start)[:, None].contiguous()
    path = torch.from_numpy(blocks).contiguous()
    previous = torch.zeros_like(path[:, :1])
    for action in path.unbind(1):
        z, previous = model.rollout_one_step(z, action, previous, model.predictor.pos_embedding.size(1))
    check(torch.equal(path, previous[:, :5]) and z.shape == (len(path), 6, 192), "Misaligned context")
    return z[:, 1:].contiguous().numpy()


def propose(model, pre, archive, starts: list, scale: np.ndarray, axes: np.ndarray,
            patterns: np.ndarray) -> tuple[dict, dict]:
    x, target, past = visible(archive, starts, scale.shape[1])
    info = prior.input_batch(pre, x, target, past)
    data, logs, *_ = prior.observed(model, info, False)
    seen, u = data["seen"], data["nominal"]
    plans = requests(u, axes, patterns)
    forecasted = [forecast(model, seen[:, 0], plans[:, k]) for k in range(len(ARMS))]
    check(np.array_equal(forecasted[0], seen[:, 2:]), "Nominal rollout changed")
    arrays = dict(start=seen[:, 0], goal=seen[:, 1], history=past, axis=axes, pattern=patterns,
                  requests=plans, commands=inverse_transform(plans, scale), paths=np.stack(forecasted, 1))
    check(all(np.isfinite(v).all() for v in arrays.values()), "Nonfinite forecast")
    return dict(pixels=digest(x), target=digest(target), **logs), arrays


def load(cache: Path, key: str, submitted: dict) -> dict:
    return {k:clips.load(cache/key/(k+".npy"), v) for k,v in submitted["arrays"].items()}


def collect(args) -> None:
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    task = args.task
    folder, cache = roots(task, args.pilot)
    with h5py.File(HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True, rdcc_nbytes=64*2**20) as archive, \
            sdpa_kernel_context("math"):
        lengths = archive["ep_len"][:].ravel().astype(np.int64)
        cfg = design(task, args.pilot, lengths)
        clips.save(folder/"design.json", cfg, args.verify)
        book = dict(design=sha(folder/"design.json"), batches={})
        scale = np.asarray(cfg["scale"])
        pre = prior.processor(evaluator, scale)
        axes, patterns = series(task, bool(args.pilot))
        for w in sorted(set(cfg["weights"].values())):
            with network(task, w) as model:
                for key, weight, s in batches(bool(args.pilot)):
                    if weight != w:
                        continue
                    log, fields = propose(model, pre, archive, cfg["origins"][s], scale, axes[s], patterns[s])
                    saved = {k:clips.array(cache/key/(k+".npy"), item, args.verify) for k,item in fields.items()}
                    book["batches"][key] = dict(log=log, arrays=saved)
                    print("Submitted secant inputs", task, w, key, flush=True)
        check(cfg == design(task, args.pilot, lengths), "Sources changed during proposal")
    path = folder/"submitted.json"
    clips.save(path, book, args.verify)
    if args.verify:
        clips.save(folder/"submitted.verified.json", dict(record=sha(path)), False)
    print("Verified secant inputs", task, len(book["batches"]), flush=True)


def options(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--task", choices=list(TASKS), required=True)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--pilot", type=int, default=0)
    opts.add_argument("--verify", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    collect(options(__doc__))
