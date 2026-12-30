"""Prequential address learning driven only by the selected neural option.

The high-level inputs are existing causal innovations and encoder features,
not the former analytical controller's successes. Different physical arms
commit their own choices. The analysis separately fixes choices to isolate
low-level execution from a change in the training feedback stream.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check
from experiments import mqr_jepa_innovation_stability as stable
from experiments import mqr_jepa_neural_options as options
from mqr.jepa.innovation_memory import InnovationBasis
from mqr.jepa.innovation_reference import ConfirmedMemory, ResidualReference

base = stable.base
DEST = options.low.OUT/"learning"
PRIMARY = "jepa"
ARMS = ("confirmed","confirmed_distilled","confirmed_raw","preallocated","one_slot","two_slots",
        "clear_128","shared","sum","fifo","short_fifo","success_only","all_failures")


def sources(seed: int, mode: str) -> dict:
    return {**stable.code(),**options.sources(seed),
            str(Path(__file__).relative_to(ROOT)):sha256(Path(__file__).read_bytes()).hexdigest(),
            str(Path(options.__file__).relative_to(ROOT)):sha256(Path(options.__file__).read_bytes()).hexdigest(),
            "physical":sha256(options.paths(seed,mode)[1].read_bytes()).hexdigest(),
            "calibration":sha256((stable.DEST/f"innovation-{seed}.json").read_bytes()).hexdigest()}


def path(seed: int, mode: str) -> Path:
    check(seed in options.SEEDS and mode in options.low.policy.MODES,"Unexpected draw")
    return DEST/f"{seed}-{mode}.json"


def policy_input(arrays: dict, blocks: dict, calibration: dict, method: str, idle: float) -> dict:
    """Recreate frozen source calibration. Never import old online parameters."""
    ref = ResidualReference(**{k:np.asarray(v) for k,v in calibration["reference"].items()})
    fit = InnovationBasis.fit(stable.corrected(ref,arrays,base.SOURCE,method),idle)
    stored = calibration["basis"][method]
    check(fit.matrix.tolist()==stored["matrix"] and fit.center.tolist()==stored["center"],
          "Different source transform")
    return {k:[fit.encode(x) for x in stable.corrected(ref,arrays,k,method)]
            for k in blocks if k!=base.SOURCE}


def feedback(arrays: dict, outcomes: dict, blocks: dict, rule: str) -> dict:
    """Keep pair indices for post-commit scoring only. Remove every old outcome."""
    if rule not in ("standard","success_only","all_failures"):
        raise ValueError("Unknown feedback rule")
    result = {}
    for name,meta in blocks.items():
        if name==base.SOURCE:
            continue
        ok = outcomes[name+".success"]
        reached = outcomes[name+".delivered"]
        if meta["split"]=="train" and rule!="standard":
            reached = np.full_like(reached,rule=="all_failures",dtype=bool)
        result[name+".pairs"] = arrays[name+".pairs"]
        result[name+".outcomes"] = np.stack((ok,reached),axis=2)
    return result


def execute(seed: int, mode: str, verify: bool, provisional: bool) -> dict:
    snapshot = sources(seed,mode)
    tape,meta = base.tape.load(base.tape.TAPES,seed,require_reference=not provisional)
    calibration = json.loads((stable.DEST/f"innovation-{seed}.json").read_text())
    check(calibration["seed"]==seed and calibration["sources"]==stable.code() and
          calibration["tape_sha256"]==sha256(base.tape.paths(base.tape.TAPES,seed)[1].read_bytes()).hexdigest(),
          "Wrong calibration")
    # Select explicitly. Neither the public pulse nor previous signs or results reach this interface.
    visible = {k:v for k,v in tape.items() if k.rsplit(".",1)[1] in ("encoder","innovation","offsets")}
    calibration = {k:calibration[k] for k in ("reference","basis")}
    physical,receipt = options.load(seed,mode)
    blocks = meta["blocks"]
    check(all(receipt["blocks"][k]["summary"]["episodes"]==v["n"] for k,v in blocks.items() if k!=base.SOURCE),
          "Different physical observations")
    result = {}
    for method in (("tracking","distilled","raw") if mode==PRIMARY else ("tracking",)):
        sequences = policy_input(visible,blocks,calibration,method,meta["idle"])
        if mode!=PRIMARY:
            keys = ("confirmed",)
        elif method=="tracking":
            keys = tuple(k for k in ARMS if k not in ("confirmed_distilled","confirmed_raw"))
        else:
            keys = ("confirmed_"+method,)
        for k in keys:
            rule = k if k in ("success_only","all_failures") else "standard"
            targets = feedback(tape,physical,blocks,rule)
            arm = base.execute(targets,sequences,blocks,stable.CONTROLS.get(k,{}),seed,factory=ConfirmedMemory)
            result[k] = arm
            print(seed,mode,k,"pair",arm["T1"]["tests"]["t1_paired_eval"]["both"],
                  "L96",arm["T2"]["tests"]["t2_eval_L96"]["hits"],
                  "S4",arm["T3"]["tests"]["S4_eval"]["hits"],
                  "S2",arm["T3"]["before_feedback"]["S2_revisit"]["hits"],flush=True)
    check(snapshot==sources(seed,mode),"Sources changed")
    output = dict(scope="development_only_neural_action_stream",seed=seed,mode=mode,
                  sources=snapshot,arms=result,model=receipt["model"])
    options.low.write(path(seed,mode),output,verify)
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",required=True,choices=options.SEEDS)
    p.add_argument("--modes",nargs="+",choices=options.low.policy.MODES,default=list(options.low.policy.MODES))
    p.add_argument("--verify",action="store_true")
    p.add_argument("--provisional",action="store_true",help="Allow missing P0 checksum until original run finishes")
    args = p.parse_args()
    for seed in args.seeds:
        for mode in args.modes:
            execute(seed,mode,args.verify,args.provisional)


if __name__=="__main__":
    main()
