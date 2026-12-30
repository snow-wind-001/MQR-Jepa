"""Test whether online adaptation of a frozen visual JEPA preserves content.

This development-only test has no interface for reading a held-out test split.
Every update consumes a completed four-episode group. Evaluation takes place in
the original frozen coordinates, with and without a matched auxiliary readout.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_real_pusht as scoring
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_real_motion as baseline
from experiments import mqr_jepa_real_pusht as real
from experiments import mqr_jepa_real_pusht_assets as assets
from mqr.jepa import visual_alignment as align

PROTOCOL = ROOT / "analysis/mqr_jepa_visual_alignment_protocol.md"
DEFAULT = real.DEFAULT_RESULTS.parent / "visual_alignment"
BATCH = real.BATCH
H = [0, 2, 4]


def matrices(learners: dict) -> dict[str, torch.Tensor]:
    return {**{k: v.matrix for k, v in learners.items()}, **learners["rotation"].controls()}


def geometry(z: np.ndarray, w: np.ndarray) -> dict:
    """Evaluate actual-content changes, not just the conditioning of W."""
    x = z.astype(float) - z.mean(0, dtype=float)
    y = x @ w
    sv = np.linalg.svd(w, compute_uv=False)
    gram = x @ x.T
    denom = np.linalg.norm(gram)
    check(denom > 1e-8, "Input collapsed before adaptation")
    return {"matrix_sha256": digest(w), "min_sv": float(sv.min()), "max_sv": float(sv.max()),
            "orthogonality_error": float(np.max(np.abs(w.T@w-np.eye(len(w))))),
            "gram_relative_error": float(np.linalg.norm(y@y.T-gram) / denom),
            "energy_ratio": float(np.sum(y*y)/np.sum(x*x)),
            "input_rank": scoring.centered_spectrum(x)["rank"],
            "output_rank": scoring.centered_spectrum(y)["rank"]}


@torch.inference_mode()
def predict(model, scale: align.FrameScale, basis: dict[str, torch.Tensor],
            past: torch.Tensor, u: torch.Tensor) -> dict[str, np.ndarray]:
    """Only the six real history frames and ten blocks of commands can enter."""
    check(past.ndim == 3 and past.shape[1] == 6 and u.shape[:2] == (len(past), 10),
          "Expected exactly six history frames")
    out = {"original": real.conditional(model, past, u)[:, H].double()}
    for name, w in basis.items():
        z = scale.encode(past, w).float()
        pred = real.conditional(model, z, u)[:, H]
        out[name] = scale.decode(pred, w)
    return {k: v.cpu().numpy() for k, v in out.items()}


def sliced_predictions(model, scale: align.FrameScale, basis: dict, past: torch.Tensor,
                       u: torch.Tensor) -> dict:
    parts = [predict(model, scale, basis, past[j:j+BATCH], u[j:j+BATCH])
             for j in range(0, len(past), BATCH)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def matched_readout(train: dict, query: dict, train_pred: dict, query_pred: dict) -> dict:
    """Same ridge axes and same support rows for all variants. No query targets."""
    def design(features: dict, pred: np.ndarray, j: int) -> np.ndarray:
        x = features["current"].astype(float)
        u = features["raw"][:, 25:25+5*(H[j]+1)].sum(1)
        return np.column_stack((x, pred[:, j]-x, u))

    return {name: np.stack([
        baseline.paired_regression(design(train, training, h), train["target"][:, h],
                                   design(query, query_pred[name], h)) for h in range(3)
    ], axis=1) for name, training in train_pred.items()}


def analyze(model, sigreg, support: dict, val: dict) -> dict:
    ids = support["starts"][:, 0]
    groups = baseline.groups(ids)
    warm = np.concatenate(groups[:4])
    ix = np.concatenate(groups[4:])
    device = next(model.parameters()).device
    z, u = (torch.as_tensor(support[k], device=device) for k in ("z", "actions"))
    scale = align.FrameScale.from_prefix(z[warm, :6])
    learners = {k: align.VisualAlignment(scale, k) for k in align.TRAINABLE}
    log, previews = [], []
    for i, rows in enumerate(groups[4:]):
        preview = sliced_predictions(model, scale, matrices(learners), z[rows, :6], u[rows])
        previews.append(preview)
        target = support["z"][rows][:, scoring.TARGET].astype(float)
        errors = {k: np.square(v-target).mean((0, 2)).tolist() for k,v in preview.items()}
        updates = {name: [align.observe_alignment(model, layer, z[rows], u[rows],
                                                   sigreg if name=="free_sigreg" else None)
                          for _ in range(4)] for name,layer in learners.items()}
        log.append({"episodes": np.unique(ids[rows]).tolist(), "windows": len(rows),
                    "committed_sha256": {k:digest(v) for k,v in preview.items()},
                    "pre_update_mse": errors, "updates": updates,
                    "after_sha256": {k:digest(v.cpu().numpy()) for k,v in matrices(learners).items()}})
        print("completed group", i+1, "/ 16", flush=True)
    check(len(log) == 16 and all(v.updates == 64 for v in learners.values()), "Update count")
    for learner in learners.values():
        learner.freeze()
    basis = matrices(learners)
    fit = {k:np.concatenate([p[k] for p in previews]) for k in previews[0]}
    query = sliced_predictions(model, scale, basis, torch.as_tensor(val["z"][:, :6], device=device),
                               torch.as_tensor(val["actions"], device=device))
    check(np.array_equal(query["original"], val["context"][:, H]), "Frozen history replay changed")
    check(np.allclose(fit["original"], support["context"][ix][:, H], rtol=1e-4, atol=5e-5),
          "Prequential frozen groups differ from cached forecasts")
    raw = dict(current=support["z"][ix, 5], raw=support["raw"][ix],
               target=support["z"][ix][:, scoring.TARGET].astype(float))
    readout = matched_readout(raw, dict(current=val["z"][:, 5], raw=val["raw"]), fit, query)
    history = val["z"][:, 5].astype(float)
    metrics = {k:geometry(history, v.cpu().numpy()) for k,v in basis.items()}
    for key in ("rotation", "reversed", "summed", "normalized"):
        check(metrics[key]["orthogonality_error"] < 1e-11 and metrics[key]["gram_relative_error"] < 1e-11,
              "Orthogonal calibration lost frame geometry")
    check(metrics["bounded"]["min_sv"] >= .8-1e-10 and metrics["bounded"]["max_sv"] <= 1.25+1e-10,
          "Spectral bound violated")
    test = {**query, **{"readout_"+k:v for k,v in readout.items()}}
    test["hold"] = np.broadcast_to(history[:, None], test["original"].shape)
    test["support_mean"] = np.broadcast_to(raw["current"].mean(0, dtype=float), test["original"].shape)
    check(np.array_equal(np.unique(val["starts"][:, 0]), np.arange(80, 104)), "Wrong evaluation episodes")
    table = scoring.score(support, val, test)
    err = {}
    actual = val["z"][:, scoring.TARGET].astype(float)
    for k,w in basis.items():
        m = w.cpu().numpy()
        residual = (query[k]-actual) @ m / float(scale.scale)
        err[k] = scoring.by_episode(np.square(residual).mean(-1), val["starts"][:, 0]).mean(0).tolist()
    return {"batches":log, "geometry":metrics, "reencoded_residual_mse":err, "scores":table,
            "scale":float(scale.scale), "center_sha256":digest(scale.center.cpu().numpy()),
            "rotation_bytes":int(learners["rotation"].matrix.numel()*8),
            "fitting_episodes": np.unique(ids[ix]).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--views", choices=scoring.VIEWS, nargs="+", default=list(scoring.VIEWS))
    parser.add_argument("--seeds", type=int, choices=TRAIN, nargs="+", default=list(TRAIN))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    gpu = e1.bind_gpu()
    torch.cuda.set_per_process_memory_fraction(.09)
    import eval as upstream
    import stable_worldmodel as swm
    from module import SIGReg
    from sdpa_policy import sdpa_kernel_context

    check(Path(upstream.__file__).resolve() == e1.REFERENCE/"eval.py", "Wrong evaluator")
    src = [Path(__file__), Path(align.__file__), Path(scoring.__file__), Path(baseline.__file__), PROTOCOL]
    hashes = {str(p.relative_to(ROOT)):e1.sha256_file(p) for p in src}
    home, cache = args.home, args.home/"cache/real-pusht"
    originals = {part:real.inputs(home/"real-pusht", part) for part in ("support", "validation")}
    train, query = originals.values()
    check(not np.intersect1d(train["frames"], query["frames"]).size
          and np.array_equal(train["statistics"], query["statistics"]), "Partition overlap or scaling drift")
    for seed in args.seeds:
        path = e1.checkpoint(home, "pusht", seed)
        model = swm.wm.utils.load_pretrained(path).requires_grad_(False).eval().to("cuda")
        initial = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        for view in args.views:
            torch.manual_seed(40510 + seed)
            sigreg = SIGReg().to("cuda")
            parts = [scoring.load_checked(home,cache,p,view,seed,gpu,data) for p,data in originals.items()]
            print("Starting", view, seed, flush=True)
            with sdpa_kernel_context("math"):
                report = analyze(model, sigreg, *parts)
            check(all(torch.equal(initial[k], v.cpu()) for k,v in model.state_dict().items()),
                  "Frozen weights or statistics changed")
            meta = {p:read(cache/f"{p}-{view}-s{seed}.json") for p in originals}
            report.update(train_seed=seed, view=view, snapshot=meta, sources=hashes, device=gpu,
                          torch=str(torch.__version__), scope="real_recordings_development_only")
            dest = args.out/f"{view}-s{seed}.json"
            if args.verify or dest.exists():
                check(read(dest) == report, "Replay differs")
            else:
                e1.write_json(dest, report)
            print(dest, "verified" if args.verify else "ready", flush=True)


if __name__ == "__main__":
    main()
