"""Reconstruct the real PushT pair experiment with the upstream rollout and direct costs."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import sha,signed
from experiments import mqr_jepa_video_pairs as run

video,vm,pair = run.video,run.vm,run.pair


def layout(table: dict, cfg: dict) -> tuple:
    first = 4 if cfg["pilot"] else 80
    ix = table["starts"]
    seen, batch = [],[]
    for i in range(first,ix[-1,0]+1,4):
        indices = [np.flatnonzero(ix[:,0]==j) for j in range(i,i+4)]
        for group in zip(*indices):
            check(len(set(ix[list(group),1]))==1, "Different starts")
            seen.append(group)
            batch.append((i-first)//4)
    rows = np.array(seen)
    order = np.array(cfg["order"])
    check(np.array_equal(rows,cfg["rows"]) and batch==cfg["batch"] and
          len(np.unique(rows))==rows.size,"Crossed window reuse")
    left,right = zip(*[(h,g[j]) for g,perm in zip(rows,order,strict=True) for h in g for j in perm])
    return rows,order,np.asarray(batch),np.asarray(left),np.asarray(right)


def reconstruct(frozen, table: dict, camera: dict, left, right, cut: int):
    """No hidden frames in the recomputed inputs. Each proposed sequence gets a new rollout."""
    u,z = table["actions"],camera["z"]
    past = torch.from_numpy(z[left,3:6]).cuda()
    action = torch.from_numpy(np.concatenate((u[left,3:5],u[right,5:]),1)).cuda()
    raw = []
    for j in range(0,len(left),128):
        x = past[j:j+128]
        info = dict(pixels=x.new_zeros((len(x),1,3,1)),emb=x[:,None])
        raw.append(frozen.rollout(info,action[j:j+128,None])["predicted_emb"][:,0,3:])
    w = torch.cat(raw)
    prior = torch.from_numpy(camera["prior"]).cuda()
    actual = vm.context(torch.from_numpy(z[:cut,:6].copy()).cuda(),torch.from_numpy(u[:cut,:5]).cuda(),
                        prior[:cut],torch.from_numpy(u[:cut,5:]).cuda(),torch.from_numpy(camera["rollout"][:cut]).cuda())
    stats = vm.fit_scale(actual,torch.from_numpy(z[:cut,6:]-z[:cut,5:6]).cuda())
    query = vm.context(torch.from_numpy(z[left,:6]).cuda(),torch.from_numpy(u[left,:5]).cuda(),
                       prior[left],torch.from_numpy(u[right,5:]).cuda(),w)
    return vm.prepare(query,stats), stats, (w[:,::2]-past[:,2:3]).cpu().numpy()


def linear_controls(a: dict, target: np.ndarray, u: np.ndarray, cut: int,
                    left: np.ndarray, right: np.ndarray) -> None:
    gap = u[left, 4, 8:].astype(float) - u[right, 5, :2].astype(float)
    weight = 1. + 1./(1. + (gap**2).sum(1,keepdims=True))
    for i,t in enumerate((1,3,5)):
        commands = u[:,5:5+t].astype(float).reshape(len(u),t,5,2)
        families = dict(total=commands.sum(2).sum(1),blocks=commands.sum(2).reshape(len(u),-1),
                        full=commands.reshape(len(u),-1))
        for k,features in families.items():
            y = target[:cut,i]
            support = features[:cut]
            z = (features-support.mean(0))/np.maximum(support.std(0),1.e-10)
            x = np.vstack((z[:cut],np.sqrt(.01*cut)*np.eye(z.shape[1])))
            rhs = np.vstack((y-y.mean(0),np.zeros((z.shape[1],y.shape[1]))))
            beta = np.linalg.lstsq(x,rhs,rcond=None)[0]
            predicted = z[right]@beta+y.mean(0)
            check(np.allclose(predicted,a[k][:,i],atol=1.e-8,rtol=0.),"Action-only refit")
            check(np.allclose(predicted*weight,a["smooth_"+k][:,i],atol=1.e-8,rtol=0.),
                  "One-step command gain refit")
            if k=="total":
                check(np.allclose(a["directions"][i],beta,atol=1.e-8,rtol=0.),"Wrong projection basis")


def verify_current(folder: Path, item: dict, q, scale, ids, pilot: int, layout: np.ndarray,
                   mode: str) -> np.ndarray:
    plan = video.schedule(ids,item["seed"],pilot)
    current = item["short"][mode]
    logs = run.archive.retrieve(folder/"trace.npz",current["updates"])
    check(len(logs)==len(plan) and current["indices"]==[digest(t) for t in plan], "Wrong updates")
    check(all(logs[str(k)].shape==(len(s),2) and np.isfinite(logs[str(k)]).all()
              for k,s in enumerate(plan)), "Truncated training")
    preds = []
    net = vm.Predictor("ring").eval().requires_grad_(False).cuda()
    for j,s in enumerate(current["receipts"]):
        group = np.flatnonzero(ids//4==(1 if pilot else 20)+j)
        check(group[0]==s["first"] and group[-1]+1==s["stop"]
              and plan[j].max()<group[0],"Unreleased labels used")
        path = folder/str(j)
        values = run.archive.retrieve(path/"before.npz",s["weights"])
        net.load_state_dict({k:torch.from_numpy(v) for k,v in values.items()})
        idx = torch.from_numpy(np.flatnonzero(layout==j)).cuda()
        obs = q.subset(idx)
        blinded = vm.Context(obs.current,torch.zeros_like(obs.events),torch.zeros_like(obs.world),obs.controls)
        if mode == "previous":
            blinded.events[:, 4, 8:10] = obs.events[:, 4, 8:10]
        output = run.old.replay_model(net,blinded)[:,::2]*scale.target
        pre = run.archive.retrieve(path/"prior.npz",s["predicted"])["values"]
        check(np.array_equal(output.cpu().numpy(),pre),"Latest-image control mismatch")
        preds.append(pre)
    return np.concatenate(preds)


def verify_predictions(src: tuple, q, scale, packet: dict, step: np.ndarray, groups: list, view: str,
                       seed: int) -> None:
    for j,group in enumerate(groups):
        ids = np.flatnonzero(step==j)
        x = q.subset(torch.from_numpy(ids).cuda())
        for name in video.MODES:
            arm = name if name in vm.ARMS else "ring"
            mode = name if name in vm.INTERVENTIONS else "keep"
            net,s = run.restore(src,f"{seed}-{arm}",view,0 if name=="fixed" else j)
            check((s["first"],s["stop"])==(groups[0] if name=="fixed" else group),
                  "Incorrect prediction snapshot")
            y = run.old.replay_model(net,x,mode)[:,::2]*scale.target
            check(np.array_equal(y.cpu().numpy(),packet[name][ids]),"Mismatch between prediction and snapshot")


def independent(p: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Evaluate four squared errors under each fixed history before differencing."""
    result = []
    for i,j in combinations(range(4),2):
        left,right = (labels[:,k,None] for k in (i,j))
        a,b = p[:,:,i],p[:,:,j]
        v = (((a-right)**2+(b-left)**2)-((a-left)**2+(b-right)**2)).sum(-1)
        other = sorted({0,1,2,3}-{i,j})
        result.append(np.stack((v[:,[i,j]].mean(1),v[:,other].mean(1),
                                 2*((labels[:,i]-labels[:,j])**2).sum(1)),1))
    return np.stack(result,1)


def measure(packet: dict, targets: np.ndarray, rows: np.ndarray, perm: np.ndarray, groups: np.ndarray) -> dict:
    table = {}
    for t,h in enumerate((5,15,25)):
        target = targets[rows,t]
        r = np.linalg.qr(packet["directions"][t].T)[0]
        for remove in (False,True):
            def project(x):
                return x-(x@r)@r.T if remove else x
            truth = project(target)
            stats = {}
            for name in run.MODES:
                mixed = packet[name][:,t].reshape(len(rows),4,4,-1)
                forecast = project(pair.restore_order(mixed,perm).astype(float))
                direct = independent(forecast,truth)
                check(np.allclose(direct,pair.contrasts(forecast,truth),rtol=1.e-9,atol=1.e-9),
                      "Four-term difference inconsistent")
                if name in ("total","blocks","full","hold"):
                    check(abs(direct[:,:,0]-direct[:,:,1]).max()<1.e-9,"Spurious history dependence")
                stats[name] = pair.score(forecast,truth,groups)
            table[str(h)+("_residual" if remove else "")] = stats
    return table


def reduce_scores(records: dict, seed_ids: list) -> dict:
    combined = {}
    for key in ("5","15","25","5_residual","15_residual","25_residual"):
        data = {}
        for camera,rows in records.items():
            data[camera] = {k:{metric:np.mean([rows[str(i)][key][k][metric] for i in seed_ids],axis=0)
                                for metric in rows["0"][key][k]} for k in run.MODES}
        avg = {k:{m:np.mean([x[k][m] for x in data.values()],axis=0) for m in data["image"][k]}
               for k in run.MODES}
        n = len(avg["ring"]["match"])
        draws = np.random.default_rng(991332).integers(n,size=(10000,n))
        out = {}
        for k,values in avg.items():
            out[k] = dict(mean={m:float(v.mean()) for m,v in values.items()},
                          cameras={c:{m:float(v.mean()) for m,v in x[k].items()} for c,x in data.items()},
                          vs_ring={})
            for m,v in values.items():
                d = avg["ring"][m]-v
                out[k]["vs_ring"][m] = dict(delta=float(d.mean()),batches=d.tolist(),
                  interval=np.quantile(d[draws].mean(1),[.025,.975]).tolist())
        combined[key] = out
    return combined


@torch.inference_mode()
def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args,gpu = video.options(),video.source.visual.setup()
    root,cache = run.paths(args.pilot)
    cfg,table,views,src = run.source(args.pilot,gpu)
    report = signed(root/"submitted.json")
    check(read(root/"design.json")==cfg and report["design"]==sha(root/"design.json"),
          "Changed recording source")
    rows,order,batch,left,right = layout(table,cfg)
    ids = table["starts"][:,0]
    groups = video.batches(ids,args.pilot)
    cut = groups[0][0]
    stream = batch.repeat(16)
    frozen = load_pretrained(str(video.source.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
    tables = {}
    for name,data in views.items():
        spec,location = report["panels"][name], cache/name
        common = run.archive.retrieve(location/"prior.npz",spec["common"])
        q,scale,raw = reconstruct(frozen,table,data,left,right,cut)
        check(np.array_equal(common["lewm"],raw),"Wrong inputs to released rollout")
        z = data["z"].astype(float)
        target = z[:,6::2]-z[:,5:6]
        # Training forms differences at the stored feature precision, then fits in float64.
        support_target = (data["z"][:,6::2]-data["z"][:,5:6]).astype(float)
        linear_controls(common,support_target,table["actions"],cut,left,right)
        common["hold"] = np.zeros_like(raw)
        tables[name] = {}
        for seed in cfg["seeds"]:
            key = str(seed)
            folder,file = location/key, root/name/(key+".json")
            item = signed(file)
            check(item["seed"]==seed and item["view"]==name and item["design"]==report["design"]
                  and spec["seeds"][key]==sha(file),"Invalid weight lineage")
            packet = run.archive.retrieve(folder/"cross.npz",item["models"])
            verify_predictions(src,q,scale,packet,stream,groups,name,seed)
            for mode in run.SHORT:
                packet[mode] = verify_current(folder/mode,item,q,scale,ids,args.pilot,stream,mode)
            tables[name][key] = measure(dict(**common,**packet),target,rows,order,batch)
            print("Reconstructed real visual matching",name,key,flush=True)
    run.seal(root/"rows.json",dict(submitted=sha(root/"submitted.json"),scores=tables),args.verify)
    run.seal(root/"audit.json",dict(submitted=sha(root/"submitted.json"),rows=sha(root/"rows.json"),
             batches=len(groups),quartets=len(rows),scores=reduce_scores(tables,cfg["seeds"])),args.verify)


if __name__=="__main__":
    main()
