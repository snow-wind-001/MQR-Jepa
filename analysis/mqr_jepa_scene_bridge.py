"""Verify causal first-window forecasts and decide which outputs may affect planning."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_scene_motion as motion
from analysis import mqr_jepa_scene_reader as reader
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_bridge as run


def gate(eligible: dict, contrasts: dict, qualified: bool) -> dict:
    """Both the ideal-start and measured-start validations must independently pass."""
    code = eligible["code"] and contrasts["code_frozen"]["mean"] < 0.
    pose = eligible["pose"] and contrasts["pose_static"]["mean"] < 0.
    return dict(reader=qualified, pose=bool(pose), code=bool(code), online=False)


def rebuild(x: dict, reader_weights: dict, response: np.ndarray) -> tuple:
    poses, valid = reader.ref.decode(np.concatenate([reader.neural(a, reader_weights)
                            for a in np.array_split(x["late"][:, 0], (len(x["late"])+15)//16)]))
    # The legacy reference expects a two-frame interleave and only selects the even rows.
    measured = dict(late_values=np.repeat(poses, 2, 0), late_valid=np.repeat(valid, 2))
    return motion.build(x, response, measured), poses, valid


def check_forecast(d: dict, outputs: dict, params: dict, kind: str, name: str, mode: str) -> float:
    p, z, _ = motion.forward(d, params, kind, mode)
    mask = d["obs"][:, None, None]
    err = 0.
    for field, expected in (("pose", np.where(mask, p, 0.)), ("codes", np.where(mask, z, d["world"]))):
        y = outputs[name+"_"+field]
        check(y.shape == expected.shape and np.isfinite(y).all(), "Invalid output")
        err = max(err, float(np.max(np.abs(y-expected)/(1.+np.abs(expected)))))
    check(err < .001, "Independent prediction mismatch")
    return err


def stats(d: dict, rows: list, groups: np.ndarray) -> tuple[dict, dict]:
    estimates = {"frozen": (np.zeros_like(d["y"])[None], d["world"][None])}
    for k in (*run.sm.VARIANTS, *run.sm.ABLATIONS):
        estimates[k] = tuple(np.stack([o[k+axis] for o in rows]) for axis in ("_pose", "_codes"))
    result, values, raw = motion.summarize(d, estimates, groups, True)
    count = len(np.unique(groups))
    draws = np.random.default_rng(492103).integers(count, size=(10000, count))
    tests = {}
    contrasts = {"code_frozen": ("code", "frozen"), "pose_static": ("pose", "frozen"),
                 "code_plain": ("code", "plain"), "pose_last": ("pose", "last"),
                 "pose_gru": ("pose", "gru"), "pose_plane": ("pose", "plane"),
                 "pose_sum": ("pose", "sum"), "pose_path": ("pose", "path")}
    for name, (metric, k) in contrasts.items():
        delta = values["ring"][metric][..., -1]-values[k][metric][..., -1]
        tests[name] = motion.paired(delta, draws)
    for key, p in motion.holm({k: r["p"] for k, r in tests.items()}).items():
        tests[key]["holm"] = p
    return dict(**result, contrasts=tests, groups=np.unique(groups).tolist()), raw


def main() -> None:
    args, gpu = run.data.video.options(), run.data.lewm.visual.setup()
    cfg, book, weights, fit = run.sources(args.pilot, gpu)
    root, cache = run.paths(args.pilot)
    s = signed(root/"submitted.json")
    check(cfg == read(root/"design.json") and s["design"] == sha(root/"design.json"), "Changed setup")
    response = motion.response(book.clips("fit", ("measured", "physical")))
    check(np.max(abs(response-fit["response"])) < 1.e-9, "Different pusher fit")
    reports, pairs, gaps = {}, {}, {}
    for part in motion.LEVELS:
        data = book.clips(part, ("late", *run.fit.FIELDS))
        d, pose, ok = rebuild(data, weights, response)
        rows = []
        for seed in cfg["seeds"]:
            label = f"{part}-{seed}"
            out = run.archive.retrieve(cache/(label+".npz"), s["outputs"][label])
            check(np.array_equal(out["valid"], ok) and np.max(abs(out["values"]-pose)) < 1.e-9,
                  "Incorrect observed content")
            gaps[label] = {}
            for kind in cfg["variants"]:
                params = run.parameters(args.pilot, fit, seed, kind)
                for mode in ("keep", *run.sm.ABLATIONS) if kind == "ring" else ("keep",):
                    name = kind if mode == "keep" else mode
                    gaps[label][name] = check_forecast(d, out, params, kind, name, mode)
            rows.append(out)
        reports[part], values = stats(d, rows, book.families(part))
        pairs[part] = run.archive.retain(cache/(part+"_scores.npz"), values, args.verify)
        print("Verified first-window forecasts", part, flush=True)
    eligible = gate(cfg["gates"], reports["diagnostic"]["contrasts"], not bool(args.pilot))
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), reports=reports,
                                    pairs=pairs, gaps=gaps, eligible=eligible), args.verify)


if __name__ == "__main__":
    main()
