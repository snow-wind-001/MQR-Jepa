"""Replay the recorded and two alternative switching schedules under a frozen rule."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_real_stream as original
from experiments import mqr_jepa_real_stream_scaled as previous
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json
from mqr.jepa import visual_reuse as reuse
from mqr.jepa import visual_slots as slots

PROTOCOL = ROOT/"analysis/mqr_jepa_real_stream_reuse.md"
OUT = original.OUT.parent/"real_stream_reuse"
SCHEDULES = (0,81611,81613)


def lengths(code: int) -> tuple[int,...]:
    if code == 0:
        return original.LENGTHS
    if code not in SCHEDULES:
        raise ValueError("Unknown schedule")
    base = np.asarray([12]+[8]*7)
    return tuple(map(int,base+np.random.default_rng(code).multinomial(36,np.ones(8)/8)))


def evaluate(streams: dict, start: int, sequence: tuple[int,...], prior: list[dict] | None) -> list[dict]:
    bank = slots.VisualBank
    def build(dim: int, style: str = "joint", **kwargs):
        if kwargs.get("limit") == 1:
            return bank(dim, style, **kwargs)
        if style == "absolute":
            return previous.routing.ScaledBank(dim, "max", **kwargs)
        if style == "nearest":
            return reuse.ReuseBank(dim,"max",hysteresis=1.,**kwargs)
        return reuse.ReuseBank(dim, "max" if style=="joint" else style, **kwargs)

    order = ("joint","nearest","absolute","image","error")
    switch = tuple(map(int,np.cumsum(sequence)[:-1]))
    with patch.object(slots,"VisualBank",build), patch.object(slots,"ORDER",order), \
            patch.multiple(original,LENGTHS=sequence,SWITCH=switch,REVISIT=switch[1:]):
        result = original.collect(streams,start)
    if prior is not None:
        for old,new in zip(prior,result):
            check(old["scores"]["selected"]==new["scores"]["absolute"] and
                  old["routers"]["joint"]==new["routers"]["absolute"], "Prior route or predictions changed")
            check(all(old["scores"][k]==new["scores"][k] for k in ("pooled","oracle","original","clear")),
                  "Controls changed")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home",type=Path,default=DEFAULT_HOME)
    p.add_argument("--prior",type=Path,default=previous.OUT)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    hashes = {str(p.relative_to(ROOT)):sha256_file(p) for p in (Path(__file__),Path(reuse.__file__),PROTOCOL)}
    for seed in TRAIN:
        streams, inputs = original.load_cache(args.home,seed)
        for start in (0,1):
            ref = args.prior/f"first{start}-s{seed}.json"
            prior = read(ref)
            check(prior["inputs"]==inputs and all(sha256_file(ROOT/k)==h for k,h in prior["sources"].items()),
                  "Input or earlier implementation changed")
            for code in SCHEDULES:
                path = args.out/f"schedule-{code}"/ref.name
                sequence = lengths(code)
                rows = evaluate(streams,start,sequence,prior["per_episode"] if not code else None)
                item = {**prior, "sources":{**prior["sources"],**hashes}, "prior_sha256":sha256_file(ref),
                        "schedule":code,"lengths":list(sequence),"per_episode":rows}
                if args.verify or path.exists():
                    check(read(path)==item,"Replay diverged")
                else:
                    write_json(path,item)
                print(path.parent.name,path.name,"verified" if args.verify else "ready",flush=True)


if __name__ == "__main__":
    main()
