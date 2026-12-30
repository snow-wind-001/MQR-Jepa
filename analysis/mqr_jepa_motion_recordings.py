"""Reconstruct each simulated motion write on UR5 data and score held episodes, not windows."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_recording as previous
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_motion_recordings as run

prior,fit,sha = run.prior,run.fit,run.sha
checker = run.simulated.checked
OUT = run.OUT/"scores.json"
ORDERS = dict(none=[],all=[0,1,2,3,4],swap=[0,2,1,3,4],recent=[3,4],repeat=[4]*5)
TASKS = ("policy","f5","f15","f25")


def chronological(parts: dict, rows: dict) -> tuple:
    """Rebuild common starts, input windows and submitted arms in order for the 56 episodes."""
    splits = ("validation","test")
    ids,z,raw = (np.concatenate([parts[k][name] for k in splits]) for name in ("starts","z","raw"))
    check(len(ids)==351 and np.array_equal(np.unique(ids[:,0]),np.arange(80,136))
          and np.array_equal(np.lexsort((ids[:,1],ids[:,0])),np.arange(len(ids)))
          and len(np.unique(ids,axis=0))==len(ids),"Incorrect held window list")
    predictions = {k:np.concatenate([rows[s][k] for s in splits]).astype(float) for k in run.PREDICTIONS}
    tracks = {k:[] for k in run.POLICY}
    for group,(lo,hi) in prior.signed.REGIMES.items():
        split = "validation" if lo==80 else "test"
        section = parts[split]
        mask = (ids[:,0]>=lo)&(ids[:,0]<hi)
        check(np.array_equal(section["statistics"],parts["support"]["statistics"]),"Changed support scale")
        for key in tracks:
            u = rows[split][group+"__"+key]
            check(len(u)==mask.sum() and u.shape[1:]==(5,10),"Mismatched plan rows")
            tracks[key].append(inverse_transform(u,section["statistics"]).astype(float))
    commands = {k:np.concatenate(v).reshape(len(z),50) for k,v in tracks.items()}
    check(np.array_equal(commands["ring_off"],commands["frozen"]) and
          all(np.array_equal(v[:,:10],commands["frozen"][:,:10]) for v in commands.values()),
          "Earlier action change")
    return ids[:,0],z.astype(float),raw[:,25:].reshape(len(z),50),predictions,commands


def history_terms(model, z: torch.Tensor, u: torch.Tensor, path: torch.Tensor, commands: torch.Tensor,
                  context: int) -> tuple:
    """Recover the released command-aligned AR window on each already submitted prediction."""
    current = torch.cat((z[:,-context:],path[:,:-1]),1)
    all_u = torch.cat((u[:,u.size(1)+1-context:],commands),1)
    nominal = checker.nominal(model,current,all_u)
    return tuple(checker.array(a[:,-commands.size(1):]) for a in (current,all_u,nominal))


def verify_memory(model, z: torch.Tensor, u: torch.Tensor, observed: torch.Tensor, path: torch.Tensor,
                  commands: torch.Tensor, record: tuple, recipe: tuple) -> float:
    name,rule = recipe
    kind,params = record
    check(kind==("frozen" if name=="frozen" else run.simulated.train.RECIPES[name][0]),
          "Wrong architecture")
    terms = history_terms(model,z,u,path,commands,rule.context)
    order = ORDERS[rule.past]
    if order:
        prefix = (z[:,:-1],u,observed)
        terms = tuple(np.concatenate((checker.array(a)[:,order],b),1) for a,b in zip(prefix,terms,strict=True))
    rebuilt,_ = checker.ref.rebuild(*terms,params,kind,rule.intervention)
    return checker.ref.deviation(checker.array(path),rebuilt[:,-commands.size(1):],2.e-5,"recorded motion")


def verify_actor(model, z: torch.Tensor, prior_action: torch.Tensor, goal: torch.Tensor,
                 plan: torch.Tensor, actions: torch.Tensor) -> None:
    for j in range(5):
        intent = model.goal_intent(z,goal,5-j)
        command = model.intent_actor.action_mean(z,intent,model.action_encoder(prior_action)[:,-1])
        check(torch.equal(command,actions[:,j]),"Actor did not use its own forecast")
        z,prior_action = plan[:,j],command[:,None]


def verify_submission(model, states: dict, data: dict, values: dict, archive: dict) -> dict:
    n = len(data["z"])
    z,actions = data["z"],data["actions"]
    avg,std = data["statistics"]
    normalized = ((data["raw"]-avg)/std).reshape(n,10,10).astype(np.float32)
    check(np.array_equal(normalized,actions) and np.array_equal(values["past"],data["one_step"])
          and np.array_equal(values["frozen"],data["cold"]) and
          np.array_equal(values["context_frozen"],data["context"]),"Archive or action scale differs")
    ids = prior.negative_indices(data["starts"])
    commanded = dict(actual=normalized[:,5:],wrong=normalized[ids,5:],
                     zero=((np.zeros_like(data["raw"][:,25:])-avg)/std).reshape(n,5,10).astype(np.float32))
    check((data["starts"][ids,0]!=data["starts"][:,0]).all(),"Invalid other episode")
    stats = {}
    def log(name,value):
        stats[name] = max(stats.get(name,0.),value)
    for s in run.chunks(n):
        prefix,u = run.tensor(z[s,:6]),run.tensor(actions[s,:5])
        old = checker.nominal(model,prefix[:,:-1],u)
        check(torch.equal(old,run.tensor(values["past"][s])),"Different observed past")
        for k in run.PREDICTIONS:
            key,condition = run.STIMULI.get(k,(k,"actual"))
            recipe = run.PREDICT[key]
            err = verify_memory(model,prefix,u,old,run.tensor(values[k][s]),
                                run.tensor(commanded[condition][s]),states[recipe[0]],recipe)
            log(k,err)
    expected = {"past",*run.PREDICTIONS}
    for group,mask in run.groups(data).items():
        if group!="support":
            ref = archive["proposals"][group]
            check(digest(values[group+"__frozen"])==ref["nominal"] and digest(data["starts"][mask])==ref["ids"],
                  "Archived controller changed")
        for s in run.chunks(int(mask.sum())):
            prefix,u = run.tensor(z[mask,:6][s]),run.tensor(actions[mask,:5][s])
            old = checker.nominal(model,prefix[:,:-1],u)
            goal = run.tensor(z[mask,10][s])
            for k,recipe in run.POLICY.items():
                p,a = group+"__path_"+k,group+"__"+k
                expected.update((p,a))
                path,proposed = run.tensor(values[p][s]),run.tensor(values[a][s])
                verify_actor(model,prefix[:,-1],u[:,-1:],goal,path,proposed)
                gap = verify_memory(model,prefix,u,old,path,proposed,states[recipe[0]],recipe)
                log("policy_"+k,gap)
    check(set(values)==expected,"Unverified saved predictions")
    return stats


def within_split(a: np.ndarray, target: np.ndarray, now: np.ndarray, ids: np.ndarray) -> dict:
    """Keep the stream quartets but break the 120–123 quartet at the archived split."""
    groups = 2*(ids//4)+(ids>=122)
    output = np.empty((len(ids),2))
    for k in np.unique(groups):
        mask = groups==k
        pair,hit = previous.correspondence(a[mask],target[mask],now[mask],ids[mask])
        output[mask] = np.stack([pair,hit],axis=1)
    values = prior.prior.by_episode(output,ids)
    return dict(pair_within=values[:,0].tolist(),retrieve_within=values[:,1].tolist())


def metrics(parts: dict, submissions: dict) -> dict:
    ids,z,truth,predictions,plans = chronological(parts,submissions)
    mean = parts["support"]["z"][:,6:].astype(float).mean(0)
    predictions.update(hold=np.broadcast_to(z[:,5:6],z[:,6:].shape),mean=np.broadcast_to(mean,z[:,6:].shape))
    plans["zero"] = np.zeros_like(truth)
    tasks = {}
    for task in TASKS:
        if task=="policy":
            data,target = plans,truth
        else:
            j = int(task[1:])//5-1
            data,target = {k:v[:,j] for k,v in predictions.items()},z[:,6+j]
        summaries,spectra = {},{}
        for k,y in data.items():
            item = previous.metrics(y,target,z,ids,task)
            item.update(within_split(y,target,z[:,5],ids))
            if task!="policy":
                residual = within_split(y-z[:,5],target-z[:,5],z[:,5],ids)
                item.update({name+"_change":value for name,value in residual.items()})
            if task=="policy":
                missed = np.square(y[:,10:]-target[:,10:]).mean(1)
                changed = np.any(y!=data["frozen"],1)
                item["tail"] = prior.prior.by_episode(missed,ids).tolist()
                item["changed"] = prior.prior.by_episode(changed,ids).tolist()
            summaries[k] = item
            spectra[k] = {name:previous.spread(y,target,z,lo,hi,ids,task)
                          for name,(lo,hi) in previous.GROUPS.items()}
        tasks[task] = dict(rows=summaries,spectra=spectra)
    return dict(counts=np.unique(ids,return_counts=True)[1].tolist(),episodes=np.unique(ids).tolist(),tasks=tasks)


def paired(delta: np.ndarray) -> dict:
    check(delta.shape in ((56,),(14,)) and np.isfinite(delta).all(),"Wrong recording denominator")
    sample = np.random.default_rng(88571).integers(len(delta),size=(10000,len(delta)))
    info = dict(gain=float(delta.mean()),wins=int((delta>0.).sum()),losses=int((delta<0.).sum()),
                interval=np.quantile(delta[sample].mean(1),[.025,.975]).tolist())
    if len(delta)==14:
        pattern = 2*((np.arange(2**14)[:,None]>>np.arange(14))&1)-1
        info["p"] = float((abs(pattern@delta)>=abs(delta.sum())-1.e-12).mean())
    return info


def pool(records: list, task: str) -> dict:
    check(len(records) in (3,6) and all(p["counts"]==records[0]["counts"] and
          p["episodes"]==list(range(80,136)) for p in records),"Mismatched cameras or recordings")
    panels = [p["tasks"][task] for p in records]
    rows = {k:{m:np.mean([p["rows"][k][m] for p in panels],0) for m in scores}
            for k,scores in panels[0]["rows"].items()}
    results = {}
    for name,(lo,hi) in previous.GROUPS.items():
        mask = slice(lo-80,hi-80)
        scores = {}
        for k,values in rows.items():
            row = {m:float(v[mask].mean()) for m,v in values.items()}
            for m in panels[0]["spectra"][k][name]:
                row[m] = float(np.mean([p["spectra"][k][name][m] for p in panels]))
            scores[k] = row
        null = scores["zero" if task=="policy" else "hold"]
        for row in scores.values():
            for m in (("mse","total_mse","tail") if task=="policy" else ("mse",)):
                row["relative_"+m] = row[m]/null[m]
        results[name] = scores
    contrasts = {}
    for main in ("ring","warm"):
        pairs = {}
        for k,values in rows.items():
            diff = values["mse"]-rows[main]["mse"]
            pairs[k] = dict(stream=paired(diff),original=paired(diff[-14:]))
        contrasts[main] = pairs
    return dict(groups=results,advantage=contrasts)


@torch.inference_mode()
def evaluate(args) -> None:
    gpu = prior.e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context

    manifest = run.simulated.trained(gpu)
    upstream,_,_ = run.simulated.old.training()
    original = read(prior.signed.OUTPUT)
    spec = run.design(gpu)
    root = run.CACHE/"pilot" if args.pilot else run.OUT
    before = sha(root/"submitted.json")
    submitted = read(root/"submitted.json")
    views = run.VIEWS[:1] if args.pilot else run.VIEWS
    weights = TRAIN[:1] if args.pilot else TRAIN
    splits = ("validation",) if args.pilot else run.SPLITS
    check(read(root/"design.json")==spec and submitted["design"]==sha(root/"design.json")
          and set(submitted["panels"])=={f"{v}-s{w}" for w in weights for v in views},
          "Changed recordings experiment")
    inputs = prior.signed.reference_data()
    checks,records = {},{}
    with sdpa_kernel_context("math"):
        for w in weights:
            model = fit.checkpoint(w,upstream["weights"][str(w)])
            frozen = fit.hashes(model)
            states = dict(frozen=("frozen",{}))
            for name,(kind,_) in run.simulated.train.RECIPES.items():
                states[name] = kind,run.simulated.train.parameters(w,name,manifest)[1]
            for camera in views:
                parts = prior.load(gpu,camera,w,inputs)
                label = f"{camera}-s{w}"
                inventory = submitted["panels"][label]
                check(set(inventory)==set(splits),"Missing split")
                logs = checks[label] = {}
                values = {}
                for split in splits:
                    row = inventory[split]
                    check(sha(prior.real.DEFAULT_DIR/f"{split}-{label}.json")==row["source"],"Data changed")
                    folder = root if args.pilot else run.CACHE
                    x = values[split] = fit.retrieve(folder/f"{split}-{label}.npz",row["arrays"])
                    logs[split] = verify_submission(model,states,parts[split],x,original["cells"][label])
                    check(frozen==fit.hashes(model),"Unexpected update")
                    print("Rebuilt motion recordings",label,split,flush=True)
                if not args.pilot:
                    records[label] = metrics(parts,values)
                del values
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(spec==run.design(gpu) and before==sha(root/"submitted.json"),"Changed inputs during audit")
    if not args.pilot:
        summary = {}
        for name in ("both",*views):
            panels = [p for k,p in records.items() if name=="both" or k.startswith(name+"-")]
            summary[name] = {task:pool(panels,task) for task in TASKS}
        prior.signed.frames.save(OUT,dict(submitted=before,checks=checks,cells=records,summary=summary),
                                 args.verify)
    print("Verified motion recording audit",len(checks),flush=True)


if __name__=="__main__":
    evaluate(run.options(__doc__))
