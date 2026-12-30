"""Pair three PushT development screens by source trajectory and actual commands.

Only reads completed development records. A proposal which never reached an
active simulator step does not count as a control change. Never pool arms
or count multiple fitted policies on the same source as new trajectories.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_appearance as app, mqr_jepa_intact_recovery as rec
from analysis import mqr_jepa_intact_timing as timing
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from experiments import mqr_jepa_intact_eval as e1

PANELS = (("dev3",(32171,),(3072,)), ("check3",(32223,),e1.TRAINING_SEEDS),
          ("check4",(32261,32263,32267),e1.TRAINING_SEEDS))


def fresh(starts: list[list[int]], seen: set[int]) -> list[int]:
    """Accept each trajectory at most once in the ordered sequence of draws."""
    eligible = [i for i,(ep,t) in enumerate(starts) if ep not in seen]
    ids = {ep for ep,t in starts}
    check(len(ids) == len(starts), "Duplicate trajectory inside a draw")
    seen.update(ids)
    return eligible


def consumed(base: np.ndarray, proposal: np.ndarray, active: bool, before: int, after: int) -> bool:
    """Check commands on the common t>25 prefix, before either simulator has stopped."""
    check(25 < min(before,after) <= max(before,after) <= 50, "No common replan prefix")
    n = min(before,after)-25
    check(len(base)>=n and len(proposal)>=n, "Truncated trajectory")
    return bool(active and not np.array_equal(base[:n],proposal[:n].astype(base.dtype)))


def regenerate(key: str, base: dict, anchor: dict, data: dict, logged: dict):
    """Regenerate every intervention from the stored inputs and verify its digest."""
    regular = timing.exact_blocks(base, anchor, data)
    recovery = logged["recovery"][key]
    appearance = logged["appearance"][key]
    tail = logged["timing"][key]
    for i,x in data.items():
        sensor = appearance["slots"][str(i)]
        extra = tail["slots"][str(i)]
        check(extra == dict(sensor,local_fraction=extra["local_fraction"]) and
              tail["nominal_plans"][str(i)] == digest(regular[i].b), "Changed measurement or prefix")
    for stage, modes, levels, stored in (("recovery",rec.MODES,(.5,1.),recovery),
                 ("appearance",app.MODES,(.5,1.),appearance["arms"]),
                 ("timing",timing.MODES,timing.PREFIXES,tail["arms"])):
        required = {f"{m}_{g}" for m in modes for g in levels if not (m.startswith("local") and g==10)}
        check(required == set(stored), "Omitted ablation")
        for name,row in stored.items():
            mode,number = name.rsplit("_",1)
            check(set(row["rows"]) == {str(i) for i in data}, "Incomplete live slots")
            result = {}
            for i,x in data.items():
                if stage == "recovery":
                    y,log = rec.recover(x,mode,float(number))
                elif stage == "appearance":
                    y,log = app.control(x,appearance["slots"][str(i)],mode,float(number))
                else:
                    y,log = timing.corrected(regular[i],tail["slots"][str(i)],int(number),mode)
                    length = int(number)
                    check(np.array_equal(y[:length],regular[i].b[:length]),"Earlier intervention")
                entry = row["rows"][str(i)]
                check(entry == dict(log, success=entry["success"],steps=entry["steps"],command_digest=digest(y)),
                      "Logged decision disagrees with regenerated input")
                result[i] = y.astype(np.float32) if log["active"] else regular[i].b.astype(np.float32)
            yield stage+"/"+name, result, row


def count(base: dict, mode: str, commands: dict, facts: dict, sent: np.ndarray, ids: list[int]) -> Counter:
    positives = base["episode_successes"]
    duration = base["trace"]["live_steps"]
    original = sum(positives[i] for i in ids)
    totals = Counter(n=len(ids), direct=original, adapted=original, active=0, replanned=0, changed=0,
                     stopped_before_intervention=0, exposed_successes=0, changed_successes=0,
                     rescued=0,harmed=0,changed_stops=0)
    rescues, harms = [], []
    for i in ids:
        if duration[i] <= 25:
            continue
        if mode == "frame_ring":
            entry = dict(active=True,steps=facts["trace"]["live_steps"][i],
                         success=facts["episode_successes"][i])
        else:
            entry = facts["rows"][str(i)]
        active, stop, hit = entry["active"], entry["steps"], entry["success"]
        check(25 < stop <= 50 and (hit or stop == 50), "Invalid stop")
        changed = consumed(sent[25:,i],commands[i],active,duration[i],stop)
        if not changed:
            check(hit == positives[i] and stop == duration[i], "Outcome differs before intervention")
        early = active and duration[i] <= 25+entry.get("prefix",0)
        check(not (early and changed), "Changed before retained prefix")
        totals.update(dict(active=int(active), replanned=1, changed=int(changed),
                           stopped_before_intervention=int(early),
                           exposed_successes=int(active and positives[i]),changed_successes=int(changed and positives[i]),
                           changed_stops=int(duration[i]!=stop)))
        if hit and not positives[i]:
            rescues.append(i)
        if not hit and positives[i]:
            harms.append(i)
    totals.update(rescued=len(rescues), harmed=len(harms), adapted=len(rescues)-len(harms))
    if len(ids)==base["n_eval"] and mode!="frame_ring":
        check(facts["rescued"] == rescues and facts["harmed"] == harms and
              all(totals[k] == facts[k] for k in ("n","active","exposed_successes","direct","adapted")),
              "Inconsistent reported rescue, harm or denominator")
    return totals


def contrast(a: tuple, b: tuple, ids: list[int]) -> Counter:
    """Compare two proposals through their own mutually observed prefix."""
    x,lx = a
    y,ly = b
    out = Counter(replanned=0, different_gate=0, different_commands=0, different_result=0)
    for i in ids:
        if i not in x:
            continue
        u,v = lx["rows"][str(i)],ly["rows"][str(i)]
        change = consumed(x[i],y[i],True,u["steps"],v["steps"])
        check(change or (u["success"],u["steps"]) == (v["success"],v["steps"]), "Unexplained mismatch")
        out.update(dict(replanned=1,different_gate=int(u["active"]!=v["active"]),
                        different_commands=int(change), different_result=int(u["success"]!=v["success"])))
    return out


def comparisons():
    for stage, controls in [("recovery",("swap","sum","last","no_write","measured_only","damp")),
                             ("appearance",("swap","sum","last","image","observed","no_gate")),
                             ("timing",("swap","sum","last","both","total","endpoint","observed","image"))]:
        for size in (timing.PREFIXES if stage == "timing" else (.5,1.)):
            for m in controls:
                yield f"{stage}/ring_{size}",f"{stage}/{m}_{size}"


def report(root: Path, home: Path) -> dict:
    seen = set()
    panels = {}
    for name,draws,weights in PANELS:
        folder = root/f"pusht-{name}-nominal"
        logged, inputs = {}, {}
        expected = {f"dev-pusht-s{s}-e{d}" for d in draws for s in weights}
        for label in ("recovery","appearance","timing"):
            path = folder/f"{label}_screen.json"
            value = read(path)
            check(set(value["draws"])==expected and value["summary_sha256"]==e1.sha256_file(folder/"summary.json"),
                  "Unexpected draw panel")
            for k,v in value["sources"].items():
                src = ROOT/("experiments" if k == "mqr_jepa_intact_reset.py" else "analysis")/k
                check(e1.sha256_file(src)==v,"Screen changed after evaluation")
            if label=="timing":
                check(value["appearance"] == inputs["appearance"],"Different visual estimate")
            logged[label] = value["draws"]
            inputs[label] = e1.sha256_file(path)
        runs = {k:(b,a,d) for k,b,a,d in rec.draws(folder,home)}
        check(set(runs) == expected, "Incomplete benchmark")
        result = {s:{k:defaultdict(Counter) for k in ("arms","contrasts")} for s in ("full","fresh")}
        selection = {}
        cells = {}
        for d in draws:
            ref = runs[f"dev-pusht-s{weights[0]}-e{d}"][0]["starts"]
            keep = fresh(ref,seen)
            selection[str(d)] = {"slots":keep, "starts":[ref[i] for i in keep]}
            for w in weights:
                key = f"dev-pusht-s{w}-e{d}"
                base,anchor,data = runs[key]
                check(base["starts"] == ref and base["n_eval"] == 100, "Changed starts across weights")
                sent = executed(base)
                acts = executed(anchor)
                controls = {m:(commands,facts) for m,commands,facts in regenerate(key,base,anchor,data,logged)}
                controls["frame_ring"] = ({i:acts[25:,i] for i in data},anchor)
                channels = logged["appearance"][key]["slots"]
                cells[key] = {}
                for s,ids in [("full",list(range(100))),("fresh",keep)]:
                    sums = {}
                    for m,(commands,facts) in controls.items():
                        cnt = count(base,m,commands,facts,sent,ids)
                        sums[m] = dict(cnt)
                        result[s]["arms"][m].update(cnt)
                    for x,y in comparisons():
                        result[s]["contrasts"][x+" vs "+y].update(contrast(controls[x],controls[y],ids))
                    cells[key][s] = {"counts":sums,"channel":dict(Counter(str(channels[str(i)]["channel"])
                                                                   for i in ids if i in data))}
        panels[name] = dict(summary=result, new_sources=selection, cells=cells, inputs=inputs)
        for k in ("full","fresh"):
            c = result[k]["arms"]
            print(name,k,c["frame_ring"]["n"],c["frame_ring"]["direct"],"active slots",c["frame_ring"]["replanned"],
                  {x:(y["adapted"],y["rescued"],y["harmed"]) for x,y in c.items() if x in
                   ["frame_ring","recovery/ring_0.5","appearance/image_1.0","timing/ring_5","timing/image_5"]})
    return {"scope":"reused_development_not_official","panels":panels,"source":e1.sha256_file(Path(__file__)),
            "distinct_source_trajectories":len(seen)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--home",type=Path,default=e1.DEFAULT_HOME)
    p.add_argument("--verify",action="store_true")
    a = p.parse_args()
    output = a.root/"pusht_screen.json"
    result = report(a.root,a.home)
    if a.verify or output.exists():
        check(read(output)==result, "Development aggregate changed")
    else:
        e1.write_json(output,result)


if __name__ == "__main__":
    main()
