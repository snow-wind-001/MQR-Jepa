"""Check the transfer of command-conditioned prediction into requested and executed actions."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_rgb_bn_control as shared
from analysis import mqr_jepa_rgb_reference as null
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_protected_control as run

old, motion, replay = shared.earlier, shared.motion, shared.replay
SPECS, PRIMARY = run.SPECS, run.PRIMARY
MECHANISMS = (("bounded","bounded_hold"), (PRIMARY+"_off",PRIMARY+"_hold"),
              ("fixed_ring","fixed"), ("bounded","fixed"))


def shadow(model, net, start: torch.Tensor, goal: torch.Tensor, previous: torch.Tensor,
           reference, memory: bool) -> dict:
    """Re-evaluate alternatives on the *same* input batch. These commands are never issued."""
    held = []
    prior = previous
    for t in range(5):
        intent = model.goal_intent(start,goal,5-t)
        prior = model.intent_actor.action_mean(start,intent,model.action_encoder(prior[:,None])[:,-1])
        held.append(prior)
    methods = {"hold":(1,start[:,None].expand_as(reference.prediction),torch.stack(held,1))}
    if memory:
        for mode,blocks in (("current",1),("off",1),("reset",2),("swap",3)):
            plan = net.plan(model,start,goal,previous,method=mode)
            methods[mode] = (blocks,plan.prediction,plan.actions)
    answer = {}
    for mode,(blocks,latent,u) in methods.items():
        effect = (latent!=reference.prediction).any(-1).cpu().numpy()
        change = (u!=reference.actions).any(-1).cpu().numpy()
        check(not effect[:,:blocks-1].any() and not change[:,:blocks].any() and
              not (change[:,1:] & ~np.maximum.accumulate(effect[:,:-1],axis=1)).any(),
              "Unexplained actor change in a fixed observation")
        answer[mode] = dict(rows=len(start),latents=effect.sum(0).tolist(),actions=change.sum(0).tolist(),
                            changed=int(change.any(1).sum()),prediction=digest(latent.cpu().numpy()),
                            requested=digest(u.cpu().numpy()))
    return answer


class Capture:
    """Record the independent policy's latent trajectory, before any physical outcomes are read."""

    def __init__(self,net,values: list,hold: bool,attempts: list | None=None):
        self.net, self.values, self.hold = net, values, hold
        self.attempts = attempts
        self.kind = net.kind

    def state_dict(self):
        return self.net.state_dict()

    def plan(self, model, start, goal, previous, method):
        value = self.net.plan(model,start,goal,previous,method=method)
        if self.hold:
            check(method=="off" and torch.equal(value.prediction,start[:,None].expand_as(value.prediction)),
                  "The holding intervention moved a latent")
        self.values.append(value.prediction.cpu().numpy().copy())
        if self.attempts is not None:
            check(method=="keep" and not self.hold,"Only shadow unmodified plans")
            self.attempts.append(shadow(model,self.net,start,goal,previous,value,self.kind=="ring"))
        return value


def networks(w: int, books: tuple, keys: list, logs: dict, attempts: dict) -> Iterator[tuple]:
    check(not logs,"Stale replayed predictions")
    for name,model,net in run.networks(w,books):
        tape = []
        audit = attempts.setdefault(name,[]) if name in (PRIMARY,"bounded") else None
        yield name,model,Capture(net,tape,name in run.HOLDS,audit)
        check(len(tape)>=len(keys),"Missing plan observations")
        logs[name] = tape


def align_shadow(attempts: dict, traces: dict) -> dict:
    check(set(attempts)=={PRIMARY,"bounded"},"Missing shadows")
    result = {}
    for name,tape in attempts.items():
        trace = traces[name]
        rows = result[name] = {}
        for part in ("first","second"):
            n = len(trace[part])
            if not n:
                continue
            check(tape and all(v["rows"]==n for v in tape[0].values()) and
                  set(tape[0])==({"hold",*run.rgb.MEMORY} if name==PRIMARY else {"hold"}),
                  "Incomplete shadow plan")
            rows[part] = tape.pop(0)
    return result


def align(tapes: dict, traces: dict) -> dict:
    """One call for each first plan, and a second call only for the surviving slots."""
    result = {}
    check(set(tapes)==set(traces)==set(SPECS),"Missing latent or command records")
    for name,data in traces.items():
        tape = tapes[name]
        check(tape and tape[0].shape==(*data["first"].shape[:2],192),"Missing first rollout")
        initial = tape.pop(0)
        late = None
        if len(data["slots"]):
            check(tape and tape[0].shape==(*data["second"].shape[:2],192),"Invalid replan size")
            late = tape.pop(0)
        result[name] = (initial,late)
    return result


def causal(traces: dict, entries: dict, plans: dict) -> dict:
    check(set(traces)==set(entries)==set(plans)==set(SPECS),"Missing policy or deployment")
    result = {}
    for name,spec in SPECS.items():
        if name==spec.trained:
            continue
        base = spec.trained
        a,b = traces[name],traces[base]
        steps = {"swap":3,"reset":2,"current":1,"off":1}[spec.intervention]
        check(np.array_equal(a["prefix"][:2+5*steps],b["prefix"][:2+5*steps]),
              "Physical trajectory changed too early")
        left,right = [entries[k]["receipt"]["calls"] for k in (name,base)]
        split = {}
        for j,key in enumerate(("first","second")):
            if j and not (len(left)==len(right)==2 and np.array_equal(a["slots"],b["slots"])
                          and left[1]["inputs"]==right[1]["inputs"]):
                continue
            x,y = plans[name][j],plans[base][j]
            check(x is not None and y is not None and x.shape==y.shape and
                  np.array_equal(x[:,:steps-1],y[:,:steps-1]) and
                  np.array_equal(a[key][:,:steps],b[key][:,:steps]),"Prediction or actor changed before use")
            prediction = (x!=y).any(-1)
            action = (a[key]!=b[key]).any(-1)
            check(not (action[:,1:] & ~np.maximum.accumulate(prediction[:,:-1],axis=1)).any(),
                  "Actor changed without an earlier latent difference")
            split[key] = dict(n=len(x),predictions=prediction.sum(0).tolist(),requests=action.sum(0).tolist())
        result[name] = split
    return result


def rows(weight: int, draw: int, starts: list, traces: dict, errors: dict) -> list:
    check(set(traces)==set(errors)==set(SPECS),"Incomplete executed panel")
    records = [dict(weight=weight,draw=draw,slot=i,source=e,start=t,arms={},pairs={})
               for i,(e,t) in enumerate(starts)]
    for name,x in traces.items():
        for i,row in enumerate(records):
            n = int(x["stops"][i])
            y = int(x["success"][i])
            check(1<=n<=50 and y in (0,1) and (y or n==50) and not x["sent"][i,n:].any(),
                  "Unissued commands or invalid stop")
            row["arms"][name] = dict(stop=n,success=y,issued=digest(x["sent"][i,:n]),
                                    final_error=errors[name][i].tolist())
    pairs = [(PRIMARY,k) for k in SPECS if k!=PRIMARY]+list(MECHANISMS)
    for a,b in pairs:
        first,peak,_ = replay.difference(traces[a],traces[b])
        for i,row in enumerate(records):
            row["pairs"][a+"_minus_"+b] = [int(first[i]),float(peak[i])]
    return records


def cost(name: str, count: int, replans: int) -> dict:
    spec = SPECS[name]
    if spec.trained in run.study.BASES:
        return old.budget(name,count,replans)
    recipe = run.fit.RECIPES[spec.trained]
    kind = recipe.memory
    if spec.intervention!="keep" and kind!="frozen":
        kind = "ring_"+spec.intervention
    row = motion.budget(kind,count,replans)
    row.update(encoder_bytes=(192*2+16*8)*8+6*4,cosine_mac_per_image=3*(8*16*16+8*16*8),
               image_parameters=0 if recipe.image=="fixed" else 4*192,
               trainable_image_parameters=dict(fixed=0,diagonal=384).get(recipe.image,768))
    return row


def score(records: list) -> dict:
    ordered = sorted(records,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    ids = [(r["draw"],r["slot"],r["source"],r["start"]) for r in ordered]
    check(len(ordered)==1800 and ids==ids[:600]*3 and len({v[2] for v in ids})==600 and
          [r["weight"] for r in ordered]==[w for w in TRAIN for _ in range(600)] and
          all(set(r["arms"])==set(SPECS) for r in ordered),"Mismatched evaluation sources")

    def field(name,key):
        return np.array([r["arms"][name][key] for r in ordered]).reshape(3,-1)

    y = {name:field(name,"success") for name in SPECS}
    counts,pairs = {},{}
    for name,v in y.items():
        t = field(name,"stop")
        n = int((t>25).sum())
        counts[name] = dict(success=int(v.sum()),weights=v.sum(1).tolist(),steps=int(t.sum()),replan=n,
                            early=int((t<=25).sum()),cost=cost(name,len(ordered),n),
                            final_error=np.mean([r["arms"][name]["final_error"] for r in ordered],axis=0).tolist())
    for a,b in [(PRIMARY,k) for k in SPECS if k!=PRIMARY]+list(MECHANISMS):
        label = a+"_minus_"+b
        t,size = np.asarray([r["pairs"][label] for r in ordered]).T.reshape(2,3,-1)
        check(np.array_equal(t>0,field(a,"issued")!=field(b,"issued")),"Different physical action signatures")
        pairs[label] = old.compare(y[a]-y[b],t.astype(int),size)
    d = y[PRIMARY]-y["bounded"]-y["fixed_ring"]+y["fixed"]
    return dict(counts=counts,pairs=pairs,difference_of_ring_effects=dict(
        net=int(d.sum()),weights=d.sum(1).tolist(),paired=replay.contrast(d)))


def null_tests(records: dict, table: dict) -> dict:
    source = run.rgb.verified(run.NULLS)
    check(source["code"]==run.sha(Path(null.__file__)) and
          source["source"]==run.sha(run.old.OUT/"outcomes.json"),"Wrong inertia source")
    groups = {k:[] for k in records}
    for key,items in source["cells"].items():
        check(table[key]["weight"]==0,"Repeated inertia policy")
        groups[table[key]["panel"]].extend(items)
    result = null.report(groups,records)
    for panel,controls in result.items():
        for name,row in controls.items():
            prior = source["panels"][panel][name]
            check(row["success"]==prior["success"] and all(row["paired"][k]==prior["paired"][k]
                  for k in run.study.BASES),"Mismatched previous nonvisual comparisons")
            for comparison in row["paired"].values():
                comparison["weight_p"] = null.flips(comparison["weights"])["p"]
    return result


@torch.inference_mode()
def audit(args) -> None:
    gpu = run.fit.old.bind()
    spec,table,history,books,stats = run.inputs(gpu)
    cache,out = run.folders(args.pilot)
    original = run.old.folders(False)[0]
    get = read if args.pilot else run.rgb.verified
    receipt = get(out/"receipts.json")
    check(receipt["design"]==run.sha(out/"design.json") and read(out/"design.json")==spec,
          "Changed protected controls")
    groups = run.old.groups(table,args.pilot)
    tapes,contributions,attempts,shadows = {},{},{},{}

    def consume(key,cell,draw,traces,errors):
        run.matched(cell,history[key])
        for name in run.study.BASES:
            run.storage.retrieve(original/key/(name+".npz"),history[key]["arms"][name]["arrays"])
        observed = align(tapes,traces)
        contributions[key] = causal(traces,cell["arms"],observed)
        shadows[key] = align_shadow(attempts,traces)
        if key==groups[cell["weight"]][-1]:
            check(not any(tapes.values()) and not any(attempts.values()),"Extra planning call")
            tapes.clear()
            attempts.clear()
        return rows(cell["weight"],draw,cell["origins"],traces,errors)

    records,checks = shared.reconstruct(args,cache,receipt,table,stats,SPECS,
        lambda w:networks(w,books,groups[w],tapes,attempts),consume,"protected control")
    check(receipt==get(out/"receipts.json") and (spec,table,history,books)==run.inputs(gpu)[:4]
          and not tapes,"Changed observations or training weights")
    if not args.pilot:
        scores = {panel:score(group) for panel,group in records.items()}
        nonvisual = null_tests(records,table)
        tests = {panel+"/"+name:(nonvisual[panel]["last"]["paired"][PRIMARY]["p"] if name=="last"
                                 else value["pairs"][PRIMARY+"_minus_"+name]["signs"]["p"])
                 for panel,value in scores.items() for name in run.MAIN}
        check(len(tests)==14,"Incomplete comparisons")
        result = dict(receipt=run.sha(out/"receipts.json"),records=records,summary=scores,
                      null=nonvisual,holm=motion.paired.holm(tests),checks=checks,contributions=contributions,
                      shadow=shadows)
        run.rgb.seal(out/"outcomes.json",result,args.verify)
    print("Verified protected control replays",len(checks),len(SPECS),flush=True)


if __name__=="__main__":
    audit(run.sample.launch(__doc__))
