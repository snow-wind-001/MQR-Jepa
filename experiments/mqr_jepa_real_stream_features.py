"""Re-encode historical errors and conditional forecasts with prefix-only scaling."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_real_pusht as evidence
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_real_pusht as data
from experiments.mqr_jepa_intact_history import forecast

PROTOCOL = ROOT/"analysis/mqr_jepa_real_stream_protocol.md"
CACHE = "cache/real-stream"


def prefix_stats(starts: np.ndarray, rows: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, int]:
    """Unique recorded times in the warm episodes, before scored deployment."""
    keep = starts[:,0] < 8
    check(np.array_equal(np.unique(starts[keep,0]), np.arange(8)), "Initial warm episodes missing")
    check(rows.shape==(len(starts),11) and raw.shape==(len(starts),50,2)
          and np.all(np.diff(rows,axis=1)==5), "Unexpected frame layout")
    index = (rows[keep, :1]+np.arange(50)).ravel()
    times, j, inverse = np.unique(index, return_index=True, return_inverse=True)
    actions = raw[keep].reshape(-1,2)
    observed = actions[j]
    check(np.array_equal(actions, observed[inverse]) and np.isfinite(observed).all(),
          "Commands inconsistent at shared timestamps")
    stats = np.stack([observed.mean(0), observed.std(0)])
    check(np.all(stats[1]>0), "Degenerate command scaler")
    return stats, len(times)


def collect(home: Path, verify: bool) -> None:
    gpu = e1.bind_gpu()
    torch.cuda.set_per_process_memory_fraction(.08)
    import eval as upstream
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    check(Path(upstream.__file__).resolve()==e1.REFERENCE/"eval.py", "Unexpected JEPA implementation")
    raw_cache, bank = home/"cache/real-pusht", home/CACHE
    originals = {s:data.inputs(home/"real-pusht",s) for s in ("support","validation")}
    common = {k:np.concatenate([x[k] for x in originals.values()]) for k in ("frames","starts","raw")}
    stats,n = prefix_stats(common["starts"],common["frames"],common["raw"])
    commands = ((common["raw"]-stats[0])/stats[1]).reshape(-1,10,10).astype(np.float32)
    hashes = {p.name:e1.sha256_file(p) for p in (Path(__file__), PROTOCOL, Path(evidence.__file__))}
    for seed in TRAIN:
        policy = e1.checkpoint(home,"pusht",seed)
        model = swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to("cuda")
        for view in evidence.VIEWS:
            parts = [evidence.load_checked(home,raw_cache,p,view,seed,gpu,r) for p,r in originals.items()]
            z = np.concatenate([p["z"] for p in parts])
            source = {p:e1.sha256_file(raw_cache/f"{p}-{view}-s{seed}.json") for p in originals}
            check(len(z)==len(commands)==705, "Wrong stream size")
            output = {k:[] for k in ("one_step","context")}
            with torch.inference_mode(), sdpa_kernel_context("math"):
                for j in range(0,len(z),data.BATCH):
                    sl = slice(j,j+data.BATCH)
                    past = torch.as_tensor(z[sl,:6],device="cuda")
                    u = torch.as_tensor(commands[sl],device="cuda")
                    pred = forecast(model,past,u)
                    for name,target in output.items():
                        target.append(pred[name].cpu().numpy())
                    if j==0:
                        check(torch.equal(data.conditional(model,past,u),pred["context"]), "Rollout mismatch")
                        other = u.clone()
                        other[:, 6:] *= -1.
                        changed = forecast(model,past,other)
                        check(torch.equal(pred["one_step"],changed["one_step"])
                              and torch.equal(pred["context"][:,0],changed["context"][:,0]),
                              "Future commands influenced a prefix")
            arrays = {k:np.concatenate(v) for k,v in output.items()}
            arrays.update(starts=common["starts"],frames=common["frames"],z=z,statistics=stats)
            meta = {"device":gpu,"train_seed":seed,"view":view,"input_receipts":source,
                    "warm_command_times":n,"commands":digest(commands),"sources":hashes,
                    "task":"development conditional prediction only"}
            data.save_or_verify(bank/f"{view}-s{seed}.npz", arrays, meta, verify)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home",type=Path,default=e1.DEFAULT_HOME)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    collect(args.home,args.verify)


if __name__=="__main__":
    main()
