"""Recompute prequential fits, action decisions and joint admission on held-fixed physical histories."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, TASKS, check, digest, read
from experiments import mqr_jepa_frame_growth as trial

run, sha, ref, sim = trial.run, trial.sha, trial.previous, trial.sim
NAMES = ("direct","local","single",*trial.memory.KINDS,*trial.SHADOW)


def unit_vectors(d: int) -> np.ndarray:
    """Explicit three initial columns in R^16."""
    return np.array([[1.,0.]*8,[0.,1.]*8,[1.,0.,-1.,0.]*4])[:d]/np.sqrt(8.)


def columns(w: dict, x: np.ndarray, action: np.ndarray, depth: int, mode: str) -> tuple[np.ndarray,float]:
    """Form all 16 columns of each rotation product as an independent reference."""
    def layer(name,u):
        return u@w[name+".weight"].T+w.get(name+".bias",0.)
    n,a = action.shape[:2]
    if n==0:
        return np.empty((0,a,depth,16)),0.
    v = ((x-w["mean"])/w["scale"]).clip(-5.,5.)
    raw = np.tanh(layer("event",v)[:,None]+(1.+np.tanh(layer("interaction",v))[:,None])*
                  layer("alternative",action))
    if mode=="recent":
        return raw[:,:,::-1][:,:,:depth]/4.,0.
    if mode=="swap":
        raw = raw[:,:,[0,2,1,3,4]]
    if mode=="sum":
        raw = np.sum(raw,axis=2,keepdims=True)
    product = np.broadcast_to(np.eye(16),(n*a,16,16)).copy()
    for item in raw.reshape(n*a,-1,16).transpose(1,0,2):
        for offset,angle in enumerate(np.split(.65*item,2,axis=1)):
            left = np.arange(offset,16,2)
            right = (left+1)%16
            matrix = np.zeros_like(product)
            matrix[:,left,left] = matrix[:,right,right] = np.cos(angle)
            matrix[:,left,right] = -np.sin(angle)
            matrix[:,right,left] = np.sin(angle)
            product = matrix@product
    initial = unit_vectors(depth)
    final = np.matmul(product,initial.T)
    error = np.max(np.abs(final.transpose(0,2,1)@final-np.eye(depth)))
    return (final.transpose(0,2,1)-initial).reshape(n,a,depth,16),float(error)


def fit(past: list, x: np.ndarray, target: int) -> np.ndarray:
    """Re-fit by augmented QR/SVD on visible rows instead of updating normal equations."""
    if not past:
        return np.zeros((*x.shape[:-1],target))
    matrices,labels = zip(*past,strict=True)
    a = np.concatenate((*matrices,2.*np.eye(16)))
    b = np.concatenate((*labels,np.zeros((16,target))))
    return x@np.linalg.lstsq(a,b,rcond=None)[0]


def condition(past: list) -> float:
    """Spectral condition number of the regularized Gram matrix after the latest update."""
    gram = 4.*np.eye(16)
    for x,_ in past:
        gram += x.T@x
    return float(np.linalg.cond(gram))


def evidence(innovation: np.ndarray, new: dict, live: np.ndarray) -> np.ndarray:
    z = new["start"][live,5].astype(float)
    goal = new["target"][live,5].astype(float)
    path = np.concatenate((z[:,None],new["paths"][live,5]),1)
    vectors = np.concatenate(((goal-z)[:,None],np.diff(path,axis=1)),1)
    r = np.mean(innovation**2,axis=1,keepdims=True)
    p = np.mean(vectors*innovation[:,None],axis=2)/np.sqrt((r+.01)*(np.mean(vectors**2,axis=2)+.01))
    return np.concatenate((p,np.log1p(r)),axis=1)


def probabilities(weights: list, x: tuple, measured: np.ndarray) -> np.ndarray:
    return np.stack([ref.infer("ring",w,x[2],x[3],(x[4],measured))["probability"] for w in weights])


class History:
    """Audit-only full history of the examples accessible to the selected learner."""
    def __init__(self,name: str):
        self.depth = dict(one=1,two=2,grow=1,reserve=1).get(name,3)
        self.capacity = 3 if name=="reserve" else self.depth
        self.name = name
        self.age = 0
        self.prior = 0
        self.ready = False
        self.comparisons = []
        self.z = [[],[],[]]
        self.v = [[],[],[]]
        self.state = None

    def check_rule(self, log: dict) -> None:
        cfg = log["rule"]
        check((cfg["mode"],cfg["depth"],cfg["allocated"],cfg["batches"],cfg["total"],
               cfg["trained"],cfg["windows"],cfg["rows"])==
              (self.name,self.depth,self.capacity,self.age,self.prior,self.ready,len(self.comparisons),
               sum(k[0] for k in self.comparisons)), "Wrong admission history")
        for j,name in enumerate(("visual","brier"),1):
            check(abs(cfg[name]-sum(k[j] for k in self.comparisons))<1.e-8,"Wrong evidence sums")
        check(log["bytes"]==self.capacity*8*(16*16*2+16*(192+1)) and
              (self.state is None or self.state==log["state"]), "Unreported state or within-batch update")
        self.state = log["next"]

    def advance(self, rows: int, visual: np.ndarray, y: np.ndarray) -> str:
        collecting = self.age<2 or self.prior<8
        self.age += 1
        self.prior += rows
        if self.depth==3 or self.name not in ("grow","reserve"):
            return "fixed"
        if collecting:
            if self.age>=2 and self.prior>=8:
                self.capacity = max(self.capacity,2)
                return "propose"
            return "collect"
        if not rows:
            return "absent"
        if not self.ready:
            self.ready = True
            return "train"
        j = self.depth
        self.comparisons.append((rows,visual[j-1]-visual[j],y[j-1]-y[j]))
        total = np.sum(self.comparisons,axis=0)
        if len(self.comparisons)<4 or total[0]<8:
            return "evaluate"
        self.comparisons.clear()
        if total[1]>0. and total[2]>0.:
            self.depth += 1
            self.capacity = 3
            self.ready = False
            return "admit"
        return "retain"

    def record(self, key: str, folder: Path, log: dict, x: tuple, w: list, new: dict, target: np.ndarray,
               prior: np.ndarray, outcomes: np.ndarray, fallback: bool) -> tuple[dict,dict]:
        self.check_rule(log)
        size,j = self.capacity,self.depth-1
        live = x[6]
        h,error1 = columns(w[0],x[0],np.zeros_like(x[1][:,:1]),size,self.name)
        h = h[:,0]
        forecast = np.cumsum(np.stack([fit(self.z[b],h[:,b],192) for b in range(size)],1),1)
        saved = run.fit.retrieve(folder/key/(self.name+"-first.npz"),log["first"])
        error_first = max(ref.gap(h,saved["support"],1.e-10,"Wrong initial history"),
                          ref.gap(forecast,saved["estimate"],1.e-9,"Wrong innovation forecast"))
        q,error2 = columns(w[0],x[2],x[3],size,self.name)
        correction = np.cumsum(np.stack([fit(self.v[b],q[:,:,b],1)[...,0] for b in range(size)],2),2)
        prospective = np.stack([probabilities(w,x,evidence(target-forecast[live,b],new,live))
                                for b in range(size)])
        scores = (prospective+correction.transpose(2,0,1)[:,None]).clip(0.,1.)
        def decision(p):
            return np.zeros(len(q),np.int64) if fallback else ref.decision(p)[0]
        actions = {self.name:decision(scores[j])}
        logged = run.fit.retrieve(folder/key/(self.name+"-second.npz"),log["second"])
        values = dict(query=q,prospective=prospective,correction=correction,scores=scores)
        if self.name=="grow":
            actions.update(mask=decision(scores[0]),previous=decision(scores[max(j-1,0)]),
                           no_image=decision((prior+correction[:,:,j]).clip(0.,1.)),
                           no_value=decision(prospective[j]),single=decision(prior))
            values["prior"] = prior
        error_late = max(ref.gap(v,logged[k],1.e-9,"Wrong online correction "+k) for k,v in values.items())
        for name,idx in actions.items():
            check(np.array_equal(logged["action" if name==self.name else name],idx),"Wrong prospective action")
        # Only after independently reproducing every current choice, read its label.
        a = actions[self.name]
        rows = np.arange(len(q))
        reward = outcomes[rows,a]
        check(digest(reward)==log["label"],"Feedback from an unselected hypothesis")
        visual = ((forecast[live]-target[:,None])**2).mean(-1).sum(0)
        selected = scores.mean(1)[:,rows,a]
        brier = ((selected-reward)**2).sum(1)
        for b in range(size):
            if not len(reward):
                break
            z = target.copy() if not b else target-forecast[live,b-1]
            y = reward-prospective[b].mean(0)[rows,a]
            if b:
                y -= correction[rows,a,b-1]
            self.z[b].append((h[live,b],z))
            self.v[b].append((q[rows,a,b],y[:,None]))
        event = self.advance(len(q),visual,brier)
        actual = log["event"]
        check((event,j+1,self.depth,self.capacity,len(q),self.capacity*8*3600)==
              tuple(actual[k] for k in ("event","depth","next_depth","allocated","used","bytes_after")),
              "Unexpected or premature growth")
        ref.gap(np.asarray(actual["visual"]),visual,1.e-8,"Different empirical forecast error")
        ref.gap(np.asarray(actual["brier"]),brier,1.e-8,"Different online value error")
        # [N,J,16+192], [L,5,J,16+1+3+3], int64 action and Boolean live mask.
        pending = 8*size*(208*len(live)+115*len(q))+8*len(q)+len(live)
        check(log["pending_bytes"]==pending,"Unreported allocation in a pending decision")
        # Shadow comparison uses exactly the same selected command as the primary.
        def loss(prediction):
            return float(np.sum((prediction.mean(0)[rows,a]-reward)**2))
        return actions,dict(depth=j+1,allocated=size,bytes=log["bytes"],event=event,n=len(q),
                            bytes_after=actual["bytes_after"],pending_bytes=pending,
                            vision_condition=max(condition(v) for v in self.z[:size]),
                            value_condition=max(condition(v) for v in self.v[:size]),
                            visual=float(visual[j]),brier=float(brier[j]),
                            mask_visual=float(visual[0]),mask_brier=loss(scores[0]),
                            previous_visual=float(visual[max(j-1,0)]),previous_brier=loss(scores[max(j-1,0)]),
                            single_visual=float(np.sum(np.mean(target**2,axis=1))),single_brier=loss(prior),
                            no_image_brier=loss((prior+correction[:,:,j]).clip(0.,1.)),
                            no_value_brier=loss(prospective[j]),
                            orthogonality=max(error1,error2),support_error=error_first,query_error=error_late)


def summaries(data: dict, detail: list) -> dict:
    y = data["success"]
    primary = NAMES.index("grow")
    live = data["live"]
    controls = {}
    for k,name in enumerate(NAMES):
        saved = y[:,primary]&~y[:,k]
        lost = ~y[:,primary]&y[:,k]
        changed = data["sent"][:,k]
        choice = live & (data["actions"][:,primary]!=data["actions"][:,k])
        check(np.all(~(saved|lost)|changed) and np.all(~changed|choice) and
              np.all(~data["effective"][:,k]|changed),"Unissued intervention")
        by_depth = {}
        for d in (1,2,3):
            ix = (data["depth"]==d)&live
            by_depth[str(d)] = dict(live=int(ix.sum()),saved=int((saved&ix).sum()),
                                    lost=int((lost&ix).sum()),sent=int((changed&ix).sum()))
        controls[name] = dict(success=int(y[:,k].sum()),saved=int(saved.sum()),lost=int(lost.sum()),
                              sent=int(changed.sum()),effective=int(data["effective"][:,k].sum()),
                              changed=int(choice.sum()),
                              by_depth=by_depth)
    updates = {}
    for name in trial.memory.KINDS:
        series = [s[name] for s in detail]
        values = dict(steps=len(series),counts=[int(t["n"]) for t in series],
                      allocated=[s["allocated"] for s in series],depth=[s["depth"] for s in series],
                      events=[s["event"] for s in series],
                      mean_bytes=float(np.mean([t["bytes"] for t in series])),
                      max_bytes=max(max(t["bytes"],t["bytes_after"]) for t in series),
                      peak_pending_bytes=max(t["pending_bytes"] for t in series))
        for stat in ("visual","brier","mask_visual","mask_brier","previous_visual","previous_brier",
                     "single_visual","single_brier","no_image_brier","no_value_brier"):
            values[stat] = float(sum(t[stat] for t in series)/live.sum()) if live.any() else None
        for stat in ("orthogonality","support_error","query_error","vision_condition","value_condition"):
            values[stat] = max(t[stat] for t in series)
        updates[name] = values
    return dict(n=len(y),live=int(live.sum()),controls=controls,updates=updates)


def combine(rows: list) -> dict:
    return {k:np.concatenate([a[k] for a in rows]) for k in rows[0]}


def binding(args) -> tuple:
    root,cache = trial.roots(args)
    record = read(root/"submitted.json")
    config = read(root/"design.json")
    check(record["design"]==sha(root/"design.json") and config==trial.design(args,config["gpu"])
          and (args.pilot or read(root/"submitted.verified.json")==dict(record=sha(root/"submitted.json"))),
          "Unverified online policy")
    return root,cache,record


def check_all(args) -> None:
    root,cache,submission = binding(args)
    _,trained,report,book,data = trial.parents(args)
    weights = []
    for seed in run.SEEDS:
        row = report["models"]["ring"][str(seed)]
        step = row["selected"]
        source = trained/"ring"/str(seed)/(step+".npz")
        weights.append({k:v.astype(float) for k,v in
                        run.fit.retrieve(source,row["candidates"][step]["weights"]).items()})
    static = run.fit.retrieve(trained/"ring.npz",book["methods"]["ring"])
    stream_rows, stream_logs, reports = [],[],{}
    for w in TRAIN:
        keys = trial.paths(data,args.pilot,w)
        if not keys:
            continue
        check(len(keys)==(1 if args.pilot else 16) and list(sorted(keys))==keys and
              set(keys)==set(submission["logs"][str(w)]),"Missing or unordered stream entries")
        trackers = {name:History(name) for name in trial.memory.KINDS}
        blocks,timeline = [],[]
        for key in keys:
            log = submission["logs"][str(w)][key]
            old,new,scale,*_ = run.material(data,key)
            x = ref.descriptors(old,new,scale)
            live = x[-1]
            innovation = new["start"][live,5].astype(float)-old["paths"][live,0,-1]
            prior = probabilities(weights,x,x[5])
            outcome = run.plan.get(data.cache/(key+".npz"),data.physical["batches"][key]["arrays"],
                                   ("sent","effective","success","active","stop"))
            check(np.array_equal(outcome["active"][:,0],live) and np.all(outcome["success"][~live,5:]),
                  "Bad common support")
            methods,details = {},{}
            for name,tracker in trackers.items():
                actions,stats = tracker.record(key,cache,log[name],x,weights,new,innovation,prior,
                                               outcome["success"][live,5:],report["fallback"])
                methods.update(actions)
                details[name] = stats
            pos = int(key.rsplit("-",1)[1])*16
            anchors = slice(pos,pos+16)
            check(np.array_equal(static["action"][anchors][live],methods["single"]),
                  "Changed single-episode reference")
            arms = np.full((len(live),len(NAMES)),5,dtype=int)
            arms[:,0] = 0
            for name,a in methods.items():
                arms[live,NAMES.index(name)] += a
            baseline = arms[:,NAMES.index("grow")]
            start = pos if args.pilot else pos+1152
            batch = dict(actions=arms,success=np.take_along_axis(outcome["success"],arms,axis=1),
                         sent=ref.changed(outcome,arms,"sent",baseline),
                         effective=ref.changed(outcome,arms,"effective",baseline),live=live,
                         depth=np.full(len(live),details["grow"]["depth"]),weight=np.full(len(live),w),
                         source=np.asarray(data.cfg["origins"][start:start+16]))
            blocks.append(batch)
            timeline.append(details)
            print("Rebuilt frame choices",args.task,w,key,flush=True)
        reports[str(w)] = summaries(combine(blocks),timeline)
        stream_rows.extend(blocks)
        stream_logs.extend(timeline)
    data = combine(stream_rows)
    check(len(set(data["source"][:,0]))==len(data["live"])==(16 if args.pilot else 768)
          and sha(root/"design.json")==submission["design"] and binding(args)[2]==submission,
          "Incomplete or changed stream")
    result = dict(submitted=sha(root/"submitted.json"),weights=reports,names=list(NAMES),
                  stats=summaries(data,stream_logs),arrays=run.fit.retain(cache/"rows.npz",data,args.verify),
                  timeline=stream_logs)
    sim.write(root/"audit.json",result,args.verify)
    print("Verified sequential frame audit",args.task,len(data["live"]),flush=True)


def aggregate(verify: bool) -> None:
    reports,receipts,rows,events = {},{},[],[]
    for task in TASKS:
        root,cache,_ = binding(argparse.Namespace(task=task,pilot=0,nvidia=False))
        receipts[task] = sha(root/"audit.json")
        report = read(root/"audit.json")
        check(report["submitted"]==sha(root/"submitted.json") and report["names"]==list(NAMES)
              and read(root/"audit.verified.json")==dict(record=receipts[task]),"Single audit")
        data = run.fit.retrieve(cache/"rows.npz",report["arrays"])
        reports[task] = summaries(data,report["timeline"])
        check(report["stats"]==reports[task] and len(data["live"])==768,"Incorrect stream tabulation")
        rows.append(data)
        events.extend(report["timeline"])
    sim.write(run.src.OUT/"frame_growth.json",dict(receipts=receipts,tasks=reports,
              overall=summaries(combine(rows),events)),verify)
    print("Verified all prequential frame streams",flush=True)


if __name__=="__main__":
    args = run.direction.options(__doc__,True)
    if args.task=="all":
        aggregate(args.verify)
    else:
        check_all(args)
