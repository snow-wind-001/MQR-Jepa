"""Execute the two neural options at each reconstructed development decision.

These are private physical counterfactuals for scoring multiple high-level
policies. The neural actor cannot see either option's outcome before acting.
An online learner is later given only its committed branch's feedback.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import mqr_jepa_neural_rollout as low
from analysis.mqr_jepa_intact_audit import check

SEEDS = low.starts.p0.DEV_SEEDS
CACHE = low.CACHE/"outcomes"
OUT = low.OUT/"options"


def paths(seed: int, mode: str) -> tuple[Path,Path]:
    check(seed in SEEDS and mode in low.policy.MODES,"Unknown executors")
    tag = f"{seed}-{mode}"
    return CACHE/(tag+".npz"),OUT/(tag+".json")


def sources(seed: int) -> dict:
    probe = low.OUT/f"probe-{seed}.json"
    return {**low.sources(),str(Path(__file__).relative_to(ROOT)):sha256(Path(__file__).read_bytes()).hexdigest(),
            "starts":sha256(low.starts.paths(seed)[1].read_bytes()).hexdigest(),
            "probe":sha256(probe.read_bytes()).hexdigest()}


def load(seed: int, mode: str) -> tuple:
    data,manifest = paths(seed,mode)
    info = json.loads(manifest.read_text())
    check(info["seed"]==seed and info["mode"]==mode and info["sources"]==sources(seed),
          "Stale outcome records")
    with np.load(data,allow_pickle=False) as handle:
        result = {k:handle[k] for k in handle}
    check(info["sha256"]=={k:low.starts.tape.array_digest(v) for k,v in result.items()},
          "Outcome arrays changed")
    return result,info


def frozen(seed: int, mode: str):
    typ = "bc" if mode=="bc" else "jepa"
    info = json.loads((low.OUT/f"probe-{seed}.json").read_text())
    check(info["sources"]==low.sources() and info["seed"]==seed,"Changed training conditions")
    with np.load(low.CACHE/f"probe-{seed}-{typ}.npz",allow_pickle=False) as handle:
        state = {k:torch.from_numpy(handle[k]) for k in handle}
    model = low.policy.NeuralPush(state["mean"],state["scale"])
    model.load_state_dict(state)
    model.requires_grad_(False).eval()
    check(info["model"][typ]["trained"]==model.fingerprint(),"Wrong source policy")
    return model


def describe(physical: dict, b: dict) -> dict:
    selected = np.array([-1,1])
    truth = np.sign(b["true_goal_xy"][:,1])
    correct = truth[:,None]==selected[None]
    hit,wall,ok,delivery,n = [physical[k] for k in ("contact","wall","success","delivered","duration")]
    check(np.all((n>=1)&(n<=low.STEPS)) and not np.any(ok & wall) and
          not np.any(delivery & (~hit|wall)) and np.all(ok|wall|(n==low.STEPS)) and
          not np.any(delivery & correct & ~ok),"Invalid physical trace")
    return dict(episodes=len(hit),steps=int(n.sum()),correct_success=int(ok[correct].sum()),
                wrong_success=int(ok[~correct].sum()), contacts=int(hit.sum()),walls=int(wall.sum()),
                wrong_delivery=int(delivery[~correct].sum()),correct_failure=int((correct&~ok).sum()),
                correct_false_negative=int((correct&~ok&delivery).sum()))


def run(seed: int, mode: str, verify: bool) -> None:
    dest,manifest = paths(seed,mode)
    if not verify and (dest.exists() or manifest.exists()):
        raise FileExistsError("Do not overwrite earlier action records")
    snapshot = sources(seed)
    arrays,starts = low.starts.load(seed)
    model = frozen(seed,mode)
    key = model.fingerprint()
    blocks,payload = {},{}
    envs = [low.starts.environment() for _ in range(low.BATCH)]
    for name,meta in starts["blocks"].items():
        if name in (low.PROBE,"ambient_full_circle"):
            continue
        block = low.subset(arrays,name)
        paired = meta["split"]=="eval"
        result = low.rollout(envs,model,mode,block,starts["fields"],paired=paired)
        summary = describe(result,block)
        stats = dict(paired=paired,common_steps=0,summary=summary)
        if paired:
            stats.update(common_steps=low.check_common(result["body"],result["duration"]),
                         body_sha256=low.starts.tape.array_digest(result.pop("body")))
        payload.update({name+"."+k:v for k,v in result.items()})
        blocks[name] = stats
        print(seed,mode,name,summary["episodes"],summary["correct_success"],summary["wrong_success"],
              summary["correct_false_negative"],flush=True)
    totals = Counter()
    for info in blocks.values():
        totals.update(info["summary"])
    check(sources(seed)==snapshot and key==model.fingerprint() and len(blocks)==20,
          "Changed sources or missing execution")
    info = dict(scope="development_neural_options",seed=seed,mode=mode,model=key,sources=snapshot,
                blocks=blocks,totals=dict(totals),sha256={k:low.starts.tape.array_digest(v) for k,v in payload.items()})
    if verify:
        check(load(seed,mode)[1]==info,"Unreproducible neural actions")
    else:
        CACHE.mkdir(parents=True,exist_ok=True)
        with dest.open("xb") as f:
            np.savez(f,**payload)
        low.write(manifest,info,False)
        load(seed,mode)
    print("VERIFIED",seed,mode,dict(totals),flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",required=True,choices=SEEDS)
    p.add_argument("--modes",nargs="+",choices=low.policy.MODES,default=list(low.policy.MODES))
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    for s in args.seeds:
        for m in args.modes:
            run(s,m,args.verify)


if __name__=="__main__":
    main()
