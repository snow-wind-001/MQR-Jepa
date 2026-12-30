"""Change only novelty scoring in the archived real-recording stream."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_real_stream as protocol
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json
from mqr.jepa import visual_routing as routing
from mqr.jepa import visual_slots as slots

PROTOCOL = ROOT/"analysis/mqr_jepa_real_stream_scaling.md"
OUT = protocol.OUT.parent/"real_stream_scaled"


def collect(stream: dict, start: int, original: list[dict]) -> list[dict]:
    """Reuse the original timing, pre-allocation control and target barrier."""
    prior = slots.VisualBank

    def build(dim: int, style: str = "joint", **kwargs):
        if kwargs.get("limit") == 1:
            return prior(dim, style, **kwargs)
        return routing.ScaledBank(dim, "max" if style=="joint" else style, **kwargs)

    order = ("joint", "image", "error", "average", "concatenated")
    with patch.object(slots,"VisualBank",build), patch.object(slots,"ORDER",order):
        revised = protocol.collect(stream,start)
    check(len(original)==len(revised)==104,"Review whole streams")
    for old,new in zip(original,revised):
        check(all(old[k]==new[k] for k in ("episode","camera_for_scoring","windows","first_only_replay")),
              "Replay input sequence changed")
        check(all(old["scores"][k]==new["scores"][k] for k in ("pooled","oracle","original","clear")),
              "An invariant control changed")
    return revised


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=DEFAULT_HOME)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--prior",type=Path,default=protocol.OUT)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    sources = {str(p.relative_to(ROOT)):sha256_file(p) for p in (Path(__file__), Path(routing.__file__), PROTOCOL)}
    for seed in TRAIN:
        streams, inputs = protocol.load_cache(args.home,seed)
        for start in (0,1):
            old = args.prior/f"first{start}-s{seed}.json"
            initial = read(old)
            check(initial["inputs"]==inputs and all(sha256_file(ROOT/p)==h for p,h in initial["sources"].items()),
                  "Initial run changed")
            rows = collect(streams,start,initial["per_episode"])
            result = {**initial, "prior_sha256":sha256_file(old), "sources":{**initial["sources"],**sources},
                      "per_episode":rows}
            target = args.out/old.name
            if target.exists() or args.verify:
                check(read(target)==result, "Different scaled run")
            else:
                write_json(target,result)
            print(target.name, "verified" if args.verify else "ready",flush=True)


if __name__=="__main__":
    main()
