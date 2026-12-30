"""Post hoc diagnosis of already audited CLEAR Reacher records, without refitting a policy."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_goal_residual as goal
from analysis.mqr_jepa_intact_audit import EVAL, TRAIN, check, executed, paired, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_progress import plane, turn
from experiments.mqr_jepa_intact_eval import sha256_file
from experiments.mqr_jepa_pusht_arrivals import save

BASE = ROOT/"analysis/results/mqr_jepa_v4/route_a/clear_v08/reacher"
OUTPUT = BASE/"mechanism.json"


def distance(ep: dict, protocol: str) -> np.ndarray:
    """Express post-command observed errors in units of the corresponding success tolerance."""
    obs = np.array(ep["after"])
    target = np.array(ep["target"])
    if protocol == "strict":
        return np.linalg.norm(obs[:, 2:]-target[2:], axis=1)/.01
    x = obs[:, :2]-target
    x[:, 0] = (x[:, 0]+np.pi) % (2.*np.pi)-np.pi
    return np.abs(x).max(axis=1)/.05


def details(rows: list[dict], level: str) -> list[dict]:
    direct, identity, active = rows
    paired(direct, identity)
    paired(direct, active)
    a, b = executed(direct), executed(active)
    slots = np.flatnonzero(np.array(direct["trace"]["live_steps"]) > 25).tolist()
    if not slots:
        return []
    z0, z1 = identity["trace"]["identity_latents"]
    x = unpack(z0, 100)[slots]
    now = unpack(z1, len(slots))
    out = []
    plan = active["trace"]["plans"][1]
    for j, slot in enumerate(slots):
        records = [r["physical"][slot] for r in (direct, active)]
        check(all(ep["slot"] == slot for ep in records) and records[0]["target"] == records[1]["target"] and
              records[0]["after"][:25] == records[1]["after"][:25], "Different physical prefix")
        ref, new = [distance(ep, level) for ep in records]
        d, m = [int(r["episode_successes"][slot]) for r in (direct, active)]
        for score, errors in ((d,ref), (m,new)):
            hits = ((errors[:-1] <= 1.) & (errors[1:] <= 1.)) if level == "strict" else errors < 1.
            check(score == int(hits.any()) and (not score or hits[-1]) and not hits[:-1].any(),
                  "Unexplained stopping time")
        geom, adjusted = goal.geometry(x[j], now[j,0], now[j,1])
        ang, u, v = plane(x[j], now[j,0], active["adapter"])
        rem = now[j,1]-now[j,0]
        check(geom["gate"] == plan["admitted"][j] and
              np.allclose(adjusted, plan["rotation_trace"][0][1][j], atol=1.e-5, rtol=2.e-5),
              "Reconstructed intent does not match the action log")
        if not geom["gate"]:
            ang = 0.
        check(abs(ang-plan["rotation_angle"][j]) < 1.e-5 and
              np.allclose(turn(rem, -ang, u, v), adjusted, rtol=1.e-4, atol=1.e-5), "Rotation gate drift")
        k = min(len(ref),len(new))
        left, right = a[25:k,slot], b[25:k,slot]
        cmd = float(np.linalg.norm(left-right))
        rel = cmd/max(float(np.linalg.norm(left)), 1.e-12)
        check(geom["gate"] or (cmd == 0. and d == m and np.array_equal(ref,new)), "Inactive drift")
        out.append(dict(seed=direct["train_seed"], draw=direct["eval_seed"], slot=slot,
                        start=direct["starts"][slot], direct=d, ring=m, delta=m-d, gate=geom["gate"],
                        cap=bool(abs(ang-.525)<1.e-6), angle=float(ang),
                        relative_turn=geom["intent_change"]/max(geom["remaining"],1.e-12),
                        movement=geom["remaining"]/max(geom["initial"], 1.e-12),
                        cosine=geom["cosine"], miss_ratio=geom["mismatch_ratio"],
                        goal_only=geom["goal_error"]["relative"], command_change=cmd,
                        command_ratio=rel, common=k-25, distance25=float(ref[24]),
                        distance26_direct=float(ref[25]), distance26_ring=float(new[25]),
                        best_direct=float(ref[25:].min()), best_ring=float(new[25:].min()),
                        worse26=bool(new[25]>ref[25]), direct_hit=int(len(ref)) if d else None,
                        ring_hit=int(len(new)) if m else None))
    return out


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return dict(n=0)
    def med(field):
        vec = [r[field] for r in rows if r[field] is not None]
        return float(np.median(vec)) if vec else None
    return dict(n=len(rows), sources=len({r["start"][0] for r in rows}),
                changes=sum(r["command_change"] > 0. for r in rows),
                worse26=sum(r["worse26"] for r in rows), cap=sum(r["cap"] for r in rows),
                rescued=sum(r["delta"] > 0 for r in rows), harmed=sum(r["delta"] < 0 for r in rows),
                direct=sum(r["direct"] for r in rows), ring=sum(r["ring"] for r in rows),
                median={k:med(k) for k in ("angle","relative_turn","movement","cosine","miss_ratio","goal_only",
                        "command_ratio","common","distance25","distance26_direct","distance26_ring",
                        "best_direct","best_ring","direct_hit","ring_hit")})


def analyze(level: str) -> dict:
    parent = BASE/level/"summary.json"
    receipt = read(parent)
    result = []
    check(receipt["task"] == "reacher" and receipt["protocol"] == level, "Missing CLEAR group")
    for w,d in product(TRAIN,EVAL):
        files = []
        for name in ("direct","identity","progress_ring"):
            path = parent.parent/f"s{w}-e{d}-{name}.json"
            check(sha256_file(path) == receipt["inputs"][path.name], "Changed episode")
            files.append(read(path))
        result.extend(details(files, level))
    eligible = [r for r in result if r["gate"]]
    groups = dict(all=result, inactive=[r for r in result if not r["gate"]], active=eligible,
                  harmful=[r for r in eligible if r["delta"] < 0], rescued=[r for r in eligible if r["delta"] > 0],
                  clipped=[r for r in eligible if r["cap"]], free=[r for r in eligible if not r["cap"]])
    summary = {k:summarize(v) for k,v in groups.items()}
    counts = receipt["full"]["comparisons"]["direct"]["overall"]
    check(len(result) == counts["replanned"] and all(counts[m] == summary["all"][m] for m in ("rescued","harmed")),
          "Incompatible successes")
    return dict(parent=sha256_file(parent), groups=summary, records=result)


def run(verify: bool) -> None:
    result = {level:analyze(level) for level in ("strict","moderate")}
    deps = (Path(__file__), Path(goal.__file__), ROOT/"analysis/mqr_jepa_intact_progress.py")
    save(OUTPUT, dict(results=result, code={p.name:sha256_file(p) for p in deps}), verify)
    print("Verified paired CLEAR mechanisms", [len(r["records"]) for r in result.values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
