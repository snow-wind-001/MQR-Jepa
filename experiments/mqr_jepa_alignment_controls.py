"""Match the visual alignment stream with a fixed reconstruction target."""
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
from experiments import mqr_jepa_visual_alignment as initial
from experiments import mqr_jepa_real_pusht as real
from mqr.jepa import alignment_objective as objective
from mqr.jepa import visual_alignment as align

PROTOCOL = ROOT / "analysis/mqr_jepa_visual_objective_protocol.md"


def analyze(model, sigreg, support: dict, val: dict, first: dict) -> dict:
    ids = support["starts"][:, 0]
    chunks = initial.baseline.groups(ids)
    observed = np.concatenate(chunks[4:])
    device = next(model.parameters()).device
    z, u = (torch.as_tensor(support[k], device=device) for k in ("z", "actions"))
    scale = align.FrameScale.from_prefix(z[np.concatenate(chunks[:4]), :6])
    check(float(scale.scale) == first["scale"] and digest(scale.center.cpu().numpy()) == first["center_sha256"],
          "Feature normalization changed")
    learners = {name: align.VisualAlignment(scale, kind, step=step)
                for name,(kind,step) in objective.CONTROL_SPECS.items()}

    def weights():
        return {key:layer.matrix for key,layer in learners.items()}

    logs, fits = [], []
    for i, rows in enumerate(chunks[4:]):
        preview = initial.sliced_predictions(model, scale, weights(), z[rows, :6], u[rows])
        check(digest(preview["original"]) == first["batches"][i]["committed_sha256"]["original"],
              "Pre-update frozen forecast changed")
        fits.append(preview)
        errors = {k:np.square(v-support["z"][rows][:, scoring.TARGET]).mean((0,2)).tolist()
                  for k,v in preview.items()}
        updates = {name:[objective.observe_control(model, layer, name, z[rows], u[rows],
                                                    sigreg if name=="moving_sigreg02" else None)
                         for _ in range(4)] for name,layer in learners.items()}
        extrema = {k:torch.linalg.svdvals(w)[[0, -1]].tolist() for k,w in weights().items()}
        logs.append({"episodes":np.unique(ids[rows]).tolist(), "windows":len(rows),
                     "committed_sha256":{k:digest(v) for k,v in preview.items()},
                     "pre_update_mse":errors, "updates":updates, "max_min_sv_after":extrema,
                     "after_sha256":{k:digest(v.cpu().numpy()) for k,v in weights().items()}})
        print("group", i+1, "of 16", flush=True)
    for layer in learners.values():
        layer.freeze()
        check(layer.updates == 64, "Update count")
    predictions = initial.sliced_predictions(model, scale, weights(),
                                             torch.as_tensor(val["z"][:, :6], device=device),
                                             torch.as_tensor(val["actions"], device=device))
    check(np.array_equal(predictions["original"], val["context"][:, initial.H]),
          "Frozen validation forecast changed")
    train = dict(current=support["z"][observed, 5], raw=support["raw"][observed],
                 target=support["z"][observed][:, scoring.TARGET].astype(float))
    query = dict(current=val["z"][:, 5], raw=val["raw"])
    readout = initial.matched_readout(train, query, {k:np.concatenate([r[k] for r in fits]) for k in fits[0]},
                                      predictions)
    all_preds = {**predictions, **{"readout_"+k:v for k,v in readout.items()}}
    scores = scoring.score(support, val, all_preds)
    for key in ("original", "readout_original", "actual"):
        check(scores["methods"][key] == first["scores"]["methods"][key], "Reference mismatch")
    geometry = {k:initial.geometry(query["current"], w.cpu().numpy()) for k,w in weights().items()}
    check(geometry["fixed_rotation"]["gram_relative_error"] < 1e-11, "Lost isometry")
    check(geometry["fixed_bounded"]["min_sv"] >= .8-1e-10
          and geometry["fixed_bounded"]["max_sv"] <= 1.25+1e-10, "Lost spectral bound")
    return {"scores":scores, "geometry":geometry, "batches":logs}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--initial", type=Path, default=initial.DEFAULT)
    p.add_argument("--out", type=Path, default=initial.DEFAULT.parent/"alignment_controls")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    gpu = e1.bind_gpu()
    torch.cuda.set_per_process_memory_fraction(.09)
    import eval as upstream
    import stable_worldmodel as swm
    from module import SIGReg
    from sdpa_policy import sdpa_kernel_context

    check(Path(upstream.__file__).resolve() == e1.REFERENCE/"eval.py", "Different upstream model")
    src = [Path(__file__), Path(objective.__file__), PROTOCOL]
    hashes = {str(p.relative_to(ROOT)):e1.sha256_file(p) for p in src}
    home, cache = args.home, args.home/"cache/real-pusht"
    originals = {s:real.inputs(home/"real-pusht", s) for s in ("support","validation")}
    for seed in TRAIN:
        path = e1.checkpoint(home, "pusht", seed)
        net = swm.wm.utils.load_pretrained(path).requires_grad_(False).eval().to("cuda")
        snapshot = {k:v.cpu().clone() for k,v in net.state_dict().items()}
        for view in scoring.VIEWS:
            print("Starting", view, seed, flush=True)
            reference = args.initial/f"{view}-s{seed}.json"
            prior = read(reference)
            check(all(e1.sha256_file(ROOT/k)==value for k,value in prior["sources"].items()),
                  "Initial study modified")
            check(prior["snapshot"] == {s:read(cache/f"{s}-{view}-s{seed}.json") for s in originals},
                  "Referenced different cache")
            torch.manual_seed(40510 + seed)
            inputs = [scoring.load_checked(home,cache,p,view,seed,gpu,data) for p,data in originals.items()]
            with sdpa_kernel_context("math"):
                report = analyze(net, SIGReg().to("cuda"), *inputs, prior)
            check(all(torch.equal(snapshot[k],v.cpu()) for k,v in net.state_dict().items()), "Weight drift")
            report.update(train_seed=seed, view=view, reference_sha256=e1.sha256_file(reference),
                          scope="real_recordings_development_only", sources=hashes, physical_gpu=gpu)
            dest = args.out/reference.name
            if args.verify or dest.exists():
                check(read(dest) == report, "Control replay changed")
            else:
                e1.write_json(dest, report)
            print(dest, "verified" if args.verify else "ready", flush=True)


if __name__ == "__main__":
    main()
