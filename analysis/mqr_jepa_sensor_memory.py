"""Reconstruct actual camera inputs, orthogonal interventions and physical first hits."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_outcomes as paired
from analysis import mqr_jepa_reacher_sensitivity as physics
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_reacher_calibration import decode
from experiments import mqr_jepa_sensor_memory as run
from experiments.mqr_jepa_pusht_arrivals import save

HOME, e1, panel, camera = run.HOME, run.e1, run.panel, run.camera
SUMMARY = run.OUT/"paired.json"


def reconstruct(reference: np.ndarray, current: np.ndarray, mode: str, fields: dict) -> tuple:
    """DCT-II on a checkerboard, followed by direct cosine synthesis at physical coordinates."""
    a = reference[:, 7::14, 7::14].astype(float)
    b = current[:, 7::14, 7::14].astype(float)
    residual = a-b
    gap = np.abs(residual).max(-1)
    even = np.add.outer(np.arange(16), np.arange(16)) % 2 == 0
    lo, hi = np.percentile(gap[:, even], [25, 75], axis=1)
    threshold = np.clip(4*hi-3*lo, 0., 32.)
    usable = gap <= threshold[:, None, None]
    train, test = usable & even, usable & ~even
    r = 1 if mode == "flat" else 4
    z = np.where(train[:, :, :, None], 2.*residual, 0.)
    coef = dctn(z, axes=(1, 2), norm="ortho")[:, :r, :r]
    refcoef = np.asarray(fields["coefficients"]).transpose(0, 2, 3, 1)
    error = float(np.max(np.abs(refcoef-coef)))
    check(error < 1.e-10 and fields["cap"] == threshold.tolist()
          and fields["fit"] == train.sum((1, 2)).tolist() and fields["test"] == test.sum((1, 2)).tolist(),
          "Changed support, clip or orthogonal basis")
    if r == 1:
        # An integer sum and power-of-two scaling preserve exact half-integer
        # values at quantization, regardless of the FFT's DC rounding.
        coef[:, 0, 0] = z.sum((1, 2))/16.
    axis = np.column_stack([np.cos(i*np.pi/224.*np.arange(224))/(np.sqrt(8.) if i else 4.)
                            for i in range(r)])
    result = current.copy()
    for i, (x, limit) in enumerate(zip(current, threshold, strict=True)):
        field = np.einsum("ui,ijc,vj->uvc", axis, coef[i], axis, optimize=True).clip(-limit, limit)
        initial = float(np.sum(residual[i, test[i]]**2))
        loss = float(np.sum((residual[i]-field[7::14, 7::14])[test[i]]**2))
        passed = bool(min(train[i].sum(), test[i].sum()) >= 96 and loss < initial*.5)
        check(initial == fields["raw"][i] and abs(loss-fields["calibrated"][i]) < 1.e-8
              and passed == fields["on"][i], "Validation mismatch")
        eligible = np.zeros(x.shape[:2], dtype=bool)
        if passed:
            colors = b[i, train[i]]
            eligible = np.logical_and.reduce([(x[:, :, j] >= colors[:, j].min()) &
                       (x[:, :, j] <= colors[:, j].max()) for j in range(3)])
            changed = x.astype(float)+(-field if mode == "negative" else field)
            result[i] = np.where(eligible[:, :, None], np.rint(changed).clip(0, 255), x)
        applied = float(np.sum((a[i]-result[i, 7::14, 7::14])[test[i]]**2))
        check(fields["eligible"][i] == int(eligible.sum())
              and fields["held_eligible"][i] == int(eligible[7::14, 7::14][test[i]].sum())
              and fields["applied"][i] == applied and fields["changed"][i] == int((result[i] != x).any(2).sum())
              and fields["max_change"][i] == int(np.abs(result[i].astype(int)-x).max()),
              "Rendered color measurement mismatch")
    return result, error


def rotations(rows: dict) -> dict:
    """Use the control without the progress layer on the same calibrated observations."""
    baseline = rows["sensor_dct"]
    t = baseline["trace"]
    slots = t["solver_calls"][1]["slots"]
    initial, now = rows["identity"]["trace"]["identity_latents"]
    first = camera.unpack(initial, baseline["n_eval"])
    current = camera.unpack(now, len(slots))
    for name in run.ARMS[2:]:
        if name in run.PATHS:
            continue
        row = rows[name]
        x, y = row["trace"]["control_latents"]
        check(x == initial and np.array_equal(camera.unpack(y, len(slots))[:, 1], current[:, 1]),
              "Initial latents or replan goal changed")
        changed = row["trace"]["camera"][1]["modified"]
        camera.progress.branches(rows["direct"], row,
                                 [s for s, modified in zip(slots, changed, strict=True) if not modified])
    second = camera.unpack(t["control_latents"][1], len(slots))
    result = {}
    for name, method in run.PATHS.items():
        entry = rows[name]
        cfg = run.ProgressConfig(method)
        paired_info = camera.raw.paired(baseline, entry)
        log = entry["trace"]["plans"][1]
        data = np.array(log["rotation_trace"])
        detail = [camera.progress.reconstruct(first[slot], second[j], data[:, :, j],
                                             dict(mode=method, max_angle=cfg.max_angle,
                                                  gain=cfg.gain, harmonic=cfg.harmonic))
                  for j, slot in enumerate(slots)]
        admitted = [v["admitted"] for v in detail]
        angles = np.asarray([v["angle"] for v in detail])
        check(log["admitted"] == log["eligible"] == admitted
              and np.max(abs(angles-log["rotation_angle"])) < 1.e-5
              and log["nonzero_updates"] == int((angles > 1.e-6).sum()), "Incorrect rotation")
        if method in ("progress_ring", "progress_swap"):
            check(log["max_path_norm2_error"] < 1.e-5, "Lost orthogonality")
        camera.progress.branches(baseline, entry, [i for i, on in zip(slots, admitted, strict=True) if not on])
        result[name] = dict(admitted=sum(admitted), counts=paired_info,
                            maximum=max(v["error"] for v in detail))
    return result


class ReplayImages:
    """Capture only explicit t=25 renders called by the independent replay."""

    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.frames = []

    def __getattr__(self, key):
        return getattr(self.wrapped, key)

    def render(self) -> np.ndarray:
        frame = self.wrapped.render()
        self.frames.append(frame.copy())
        return frame


def verify_images(rows: dict, processor, archive, renders: list[np.ndarray]) -> dict:
    ref = rows["direct"]["trace"]
    first, second = (decode(q["observed"]) for q in ref["camera"])
    slots = ref["camera"][1]["slots"]
    check(first.dtype == second.dtype == np.uint8
          and slots == np.flatnonzero(np.array(ref["live_steps"]) > 25).tolist()
          and np.array_equal(second, np.stack(renders)), "Different raw t=25 frames")
    for rgb, (ep, start) in zip(first, rows["direct"]["starts"], strict=True):
        offset = int(archive["ep_offset"][ep])+start
        check(np.array_equal(archive["pixels"][offset], rgb), "Wrong raw start image")
    tensor = processor._prepare_info({"pixels": first[:, None].copy()})["pixels"]
    check(digest(tensor) == ref["solver_calls"][0]["inputs"]["pixels"], "Wrong initial model image")
    previous = first[slots]
    known, stats = {}, {}
    for name, row in rows.items():
        view, _ = run.modes(name)
        t = row["trace"]
        x, y = t["camera"]
        expected_bytes = 0 if view == "raw" else (224*224*3 if view == "local" else 768)
        check(x["bytes"] == len(first)*expected_bytes and y["bytes"] == 0 and x["fields"] is None
              and x["raw"] == x["final"] == digest(first) and y["raw"] == digest(second)
              and x["t"] == 0 and y["t"] == 25 and not any(x["modified"])
              and y["slots"] == t["solver_calls"][1]["slots"] == slots
              and x["slots"] == t["solver_calls"][0]["slots"] == list(range(len(first)))
              and t["solver_calls"][0] == ref["solver_calls"][0], "Unpaired history")
        if view not in known:
            if view in ("raw", "local"):
                new = camera.expected_image(view, second, previous, None)[0]
                error = 0.
            else:
                new, error = reconstruct(previous, second, view, y["fields"])
            pixels = processor._prepare_info({"pixels": new[:, None]})["pixels"]
            known[view] = (digest(new), digest(pixels), y["fields"], error, (new != second).any((1, 2, 3)).tolist())
        rgb, inputs, fields, error, changed = known[view]
        check(y["final"] == rgb and fields == y["fields"] and y["modified"] == changed
              and t["solver_calls"][1]["inputs"]["pixels"] == inputs, "Different image at model input")
        stats[name] = dict(bytes=expected_bytes, modified=sum(changed), max_error=error,
                           per_replan_ms=y["elapsed_ns"]/1.e6/len(slots), store_ms=x["elapsed_ns"]/1.e6/len(first))
        if fields:
            stats[name].update({k: sum(fields[k]) for k in ("fit", "test", "raw", "calibrated", "applied", "on",
                                                            "eligible", "held_eligible", "changed")})
    check(known["negative"][2]["on"] == known["dct"][2]["on"], "Incorrect sign control gate")
    return stats


def audit(folder: Path, backend: str, sha: str, pilot: bool, verify: bool) -> None:
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    import stable_worldmodel as swm
    from sklearn.preprocessing import StandardScaler
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

    d = panel.selection(folder, sha)["design"]
    check(d == run.design(backend, pilot) and Path(evaluator.__file__).resolve() == e1.REFERENCE/"eval.py",
          "Unregistered sensor design")
    files = {run.filename(d, w, s, k) for w, s, k in product(d["weights"], d["draws"], d["arms"])}
    check(files == {p.name for p in folder.glob("*-s*-e*-*.json")}
          == {p.name for p in (folder/"requests").glob("*.json")}, "Incomplete camera data")
    digests = {k: e1.sha256_file(folder/k) for k in files}
    expected = camera.raw.source_facts(HOME, "reacher", d["split"], d["n"], d["draws"])
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    processor = swm.policy.BasePolicy(transform={"pixels": transform})
    cells = {}
    env = ReacherDMControlWrapper(task="qpos_match", seed=11)
    try:
        env.reset(seed=11)
        env.render()
        reference = read(run.native.backend.output(backend))
        check(env.action_repeat == 2 and env.env.task.qpos_threshold == .05
              and run.native.backend.graphics(env, backend) == reference["gl"]
              and run.native.backend.fingerprint(env) == reference["facts"]["model"], "Wrong physics")
        with h5py.File(HOME/"datasets/reacher.h5", "r") as f:
            u = f["action"][:]
            if pilot:
                eligible = read(HOME/"cache/dev-v2-reacher-400.json")["splits"]["train"]
                u = u[np.isin(f["ep_idx"][:], eligible)]
            scaler = StandardScaler().fit(u[np.isfinite(u).all(1)])
            for w, draw in product(d["weights"], d["draws"]):
                rows = {m: run.validate(folder, sha, d, w, draw, m) for m in d["arms"]}
                base = rows["direct"]
                check(all((base if k in base else base["trace"])[k] == v
                          for k, v in expected[draw].items()), "Mismatched upstream sample")
                capture = ReplayImages(env)
                checks = physics.replay(rows, processor, capture, f, scaler)
                visual = verify_images(rows, processor, f, capture.frames)
                gate = rotations(rows)
                cells[f"{w}_{draw}"] = dict(physics=checks, camera=visual, gates=gate)
                print("Replayed Reacher images", backend, w, draw, flush=True)
    finally:
        env.close()
    check(digests == {k: e1.sha256_file(folder/k) for k in files}, "Changed camera data")
    save(folder/"checked.json", dict(selection=sha, files=digests, cells=cells), verify)
    print("Verified sensor", backend, len(files))


def joint(a: paired.Outcomes, b: paired.Outcomes, ref: str, treatment: str) -> dict:
    """Simultaneous source draws for two gains and the paired backend interaction."""
    check(all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("start", "train", "live", "task")),
          "Different backends used different starts")
    diffs = np.column_stack([x.success[treatment].astype(int)-x.success[ref] for x in (a, b)])
    composition, draws = paired.conditional_clusters(a.start, diffs, np.random.default_rng(32761), 10000)
    gains = diffs[:, 1]-diffs[:, 0]
    effects = np.array([gains[a.train == w].sum() for w in sorted(set(a.train))])
    signs = np.array(list(product((-1, 1), repeat=3)))
    return dict(sources=composition, counts=diffs.sum(0).tolist(), double=int(gains.sum()),
                by_weight=effects.tolist(), interval=np.quantile(draws[:, 1]-draws[:, 0], [.025, .975]).tolist(),
                exact=float((np.abs(signs@effects) >= abs(effects.sum())).mean()))


def compare(keys: list[str], verify: bool) -> None:
    sources, summary, records = {}, {}, []
    for backend, key in zip(("mesa", "nvidia"), keys, strict=True):
        folder = run.location(backend, None)
        checked = read(folder/"checked.json")
        d = panel.selection(folder, key)["design"]
        files = {run.filename(d, w, s, k) for w, s, k in product(d["weights"], d["draws"], d["arms"])}
        check(checked["selection"] == key and d["code"] == run.files() and d["backend"] == backend
              and files == set(checked["files"]) == {p.name for p in folder.glob("*-s*-e*-*.json")}
              and d["split"] == "official" and len(checked["files"]) == 90
              and all(e1.sha256_file(folder/name) == sig for name, sig in checked["files"].items()),
              "Changed or partial camera test")
        sources[backend] = e1.sha256_file(folder/"checked.json")
    left, right = [run.location(k, None) for k in sources]
    for name in sorted(left.glob("*-s*-e*-direct.json")):
        physics.verify_backend(read(name), read(right/name.name))
    for backend in sources:
        folder = run.location(backend, None)
        data = paired.load_rows(folder, list(run.ARMS))
        records.append(data)
        stats = {}
        for arm in ("sensor_dct", "sensor_ring"):
            stats[arm] = paired.analyze(data, arm, [m for m in run.ARMS if m not in ("direct", arm)])
        summary[backend] = stats
    changes = {method: joint(*records, ref, method) for ref, method in
               (("direct", "sensor_dct"), ("sensor_dct", "sensor_ring"))}
    save(SUMMARY, dict(sources=sources, results=summary, interaction=changes), verify)
    print("Verified both sensor panels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("mesa", "nvidia", "both"))
    parser.add_argument("--selection", nargs="+", required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.backend == "both":
        check(len(args.selection) == 2 and not args.pilot, "Expected Mesa and NVIDIA selections")
        compare(args.selection, args.verify)
    else:
        key, = args.selection
        audit(run.location(args.backend, args.pilot), args.backend, key, bool(args.pilot), args.verify)
