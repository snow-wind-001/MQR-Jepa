"""Re-run the frozen network, original simulator and a separate per-slot inverse solver."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_arrival_live as audit
from analysis import mqr_jepa_local_inverse as reference
from analysis import mqr_jepa_signed_live as statistics
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_local_live as run
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc


def geometry(parts: tuple, stats: np.ndarray) -> tuple:
    start, _, imagined, nominal = parts
    increments = np.diff(np.concatenate((start[:,None],imagined),1).astype(float),axis=1)
    commands = inverse_transform(nominal,stats).astype(float).reshape(-1,5,5,2).sum(2)
    scale = np.sqrt(np.square(stats[1]).mean())
    return increments,commands,reference.options(increments,commands,scale)


def projected(data: tuple, policy, selected) -> tuple:
    x,u,all_p = data
    p = all_p[policy.basis][selected]
    a = u[selected]
    return p@x[selected],p@(a[:,::-1] if policy.mode=="local_unpaired" else a),np.rint(
        np.trace(p,axis1=1,axis2=2)).astype(int)


def first_solve(row: dict, path: tuple, data: tuple) -> dict:
    cfg = run.live.CONTROLS[row["mode"]]
    log = row["trace"]["plans"][0]
    z = path[0]
    count = projected(data,cfg,slice(None))[2] if cfg.keep_first else np.array([],dtype=int)
    size = int(count.sum())*(z.shape[1]+2)*8+len(count)*(16+int(cfg.feedback)*(z.shape[1]+2)*8)
    check(log["rows"]==count.tolist() and size==log["extra_bytes"],"Packed first plan accounting")
    return dict(rows=int(count.sum()),slots=len(z),bytes=size,first_ms=log["compute_ms"])


def second_solve(row: dict, first: tuple, second: tuple, data: list[tuple], stats: np.ndarray) -> dict:
    mode = row["mode"]
    cfg = run.live.CONTROLS[mode]
    trace = row["trace"]
    log,call = trace["plans"][1],trace["solver_calls"][1]
    idx = call["slots"]
    z,g,_,cmd = second
    base = inverse_transform(cmd,stats)
    start = first[0][idx]
    k = np.zeros(len(z),dtype=int)
    n = k.copy()
    total = base.astype(float).sum(1)
    if mode=="local_dampen":
        requested = -.5*total
    else:
        x,a,n = projected(data[1],cfg,slice(None))
        energy = [data[1][0]]
        if cfg.keep_first:
            u,v,k = projected(data[0],cfg,idx)
            x,a = np.concatenate((u,x),1),np.concatenate((v,a),1)
            energy.insert(0,data[0][0][idx])
        if cfg.feedback:
            ztrue = z.astype(float)-start
            ytrue = inverse_transform(first[-1][idx],stats).astype(float).sum(1)
            x = np.concatenate((x,ztrue[:,None]),1)
            a = np.concatenate((a,ytrue[:,None]),1)
        ridge = .01*np.maximum(np.square(np.concatenate(energy,1)).sum(2).mean(1),1.e-12)
        requested = reference.predict(x,a,g.astype(float)-z,ridge)-total
        if mode=="local_opposite":
            requested = -requested
    delta = float(np.abs(requested-np.asarray(log["requested"])).max())
    check(log["earlier"]==k.tolist() and log["current"]==n.tolist()
          and delta<1.e-6 and log["nonzero_updates"]==int((np.linalg.norm(requested,axis=1)>0.).sum()),
          "Inconsistent slot readout "+mode)
    scale = float(np.sqrt(np.square(stats[1]).mean()))
    size = np.linalg.norm(requested,axis=1,keepdims=True)
    target = base.astype(float)
    target[:,10:] += (requested/np.maximum(15.,size/scale))[:,None]
    packed,updated = audit.unpack_array(log["nominal"]),audit.unpack_array(log["adjusted"])
    check(np.array_equal(packed,cmd) and np.array_equal(updated[:,:2],cmd[:,:2])
          and digest(updated)==call["plan_sha256"] and list(map(digest,updated))==call["per_slot_sha256"],
          "Plan block changed")
    applied = inverse_transform(updated,stats)
    diff = applied.astype(float)-base
    error = float(np.abs(applied-target).max())
    check(np.array_equal(base[:,:10],applied[:,:10]) and error<1.e-5 and
          np.linalg.norm(diff,axis=2).max()<scale+1.e-6,"Invalid bounded command")
    actual = executed(row)
    energy = 0.
    for i,s in enumerate(idx):
        length = trace["live_steps"][s]-25
        check(np.array_equal(actual[25:25+length,s],applied[i,:length]),"Unsent correction")
        energy += float(np.square(diff[i,:length]).sum())
    return dict(second_ms=log["compute_ms"],replanned=len(idx),clipped=int((size>scale*15).sum()),
                request_error=delta,command_error=error,sent_energy=energy,second_rows=int(n.sum()))


def reconstruct(model, rows: dict, archive, scaler, processor, pool) -> tuple[dict,list]:
    images,paths,starts,goals = audit.reconstruct(rows,archive,pool)
    direct = rows["direct"]
    stats = np.stack((scaler.mean_,scaler.scale_))
    check(digest(stats)==direct["trace"]["action_statistics_sha256"],"Changed scale")
    initial = enc.starting_actions(direct,archive)
    old = executed(direct)
    evidence,history,details = [],[],{}
    for j,call in enumerate(direct["trace"]["solver_calls"]):
        slots = call["slots"]
        previous = initial if j==0 else old[20:25,slots].transpose(1,0,2).copy()
        actions = scaler.transform(previous.reshape(-1,2)).reshape(len(slots),10)
        x = starts if j==0 else np.stack(images["direct"])
        if j:
            check(all(np.array_equal(np.stack(v),x) for v in images.values()),"Changed replan frame")
        inputs = audit.probe(model,processor,x,goals[slots],actions,call)
        cmd,path,_ = audit.solve(model,inputs,None,None,None,{},j)
        z,g = (v.cpu().numpy() for v in inputs[:2])
        full = np.concatenate((z[:,None],g[:,None],path),axis=1)
        saved = audit.unpack_array(rows["identity"]["trace"]["identity_latents"][j])
        check(np.array_equal(full,saved) and digest(cmd)==call["plan_sha256"]
              and list(map(digest,cmd))==call["per_slot_sha256"],"Changed Direct plan or embeddings")
        raw = inverse_transform(cmd,stats)
        for k,i in enumerate(slots):
            stop = min(25,direct["trace"]["live_steps"][i]-j*25)
            check(np.array_equal(raw[k,:stop],old[25*j:25*j+stop,i]),"Changed baseline execution")
        evidence.append((z,g,path,cmd))
        history.append(geometry(evidence[-1],stats))
        for mode,cfg in run.live.CONTROLS.items():
            row = rows[mode]
            log = row["trace"]["plans"][j]
            check(log["visual_sha256"]==digest(full),"Changed projected state input")
            if j==0:
                details[mode] = first_solve(row,evidence[0],history[0])
            else:
                details[mode].update(second_solve(row,*evidence,history,stats))
    pairs = [dict(slot=i,source=e,start=t,draw=direct["eval_seed"],weight=direct["train_seed"],arms={})
             for i,(e,t) in enumerate(direct["starts"])]
    for mode,row in rows.items():
        issued = executed(row)
        for i,item in enumerate(pairs):
            end = row["trace"]["live_steps"][i]
            common = min(end,direct["trace"]["live_steps"][i])
            delta = issued[:common,i].astype(float)-old[:common,i]
            diff = np.flatnonzero((delta!=0.).any(1))
            check(not len(diff) or diff[0]>=35,"Premature change")
            item["arms"][mode] = dict(success=int(row["episode_successes"][i]),stop=end,
                 executed=digest(issued[:end,i]),first_change=int(diff[0])+1 if len(diff) else None,
                 common_norm=float(np.linalg.norm(delta)))
    return dict(paths=paths,solves=len(evidence),methods=details),pairs


@torch.inference_mode()
def report(folder: Path, group: str, selection: str, workers: int) -> dict:
    gpu = e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context
    from sklearn.preprocessing import StandardScaler

    d,manifests = run.setup(group)
    lock = run.panel.selection(folder,selection)
    check(d==lock["design"],"Changed design")
    expected = {run.filename(d,*args) for args in product(d["weights"],d["draws"],d["arms"])}
    mask = d["split"]+"-*.json"
    check(expected=={f.name for f in folder.glob(mask)}=={f.name for f in (folder/"requests").glob("*.json")}
          and all(read(folder/"requests"/f)["requested_ns"]>lock["created_ns"] for f in expected),
          "Invalid coverage or trial timing")
    files = {k:e1.sha256_file(folder/k) for k in sorted(expected)}
    processor = evaluator.swm.policy.BasePolicy(transform={
        "pixels":evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))})
    cells,records = {},[]
    with h5py.File(run.HOME/"datasets/pusht_expert_train.h5","r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        if group=="published":
            u = archive["action"][:]
            scaler = StandardScaler().fit(u[np.isfinite(u).all(1)])
        else:
            scaler = audit.scaler_from_manifest(archive,manifests)
        for w in d["weights"]:
            name = e1.checkpoint(run.HOME,"pusht",w)
            sha = e1.sha256_file(run.HOME/"checkpoints"/name)
            model = evaluator.swm.wm.utils.load_pretrained(name).requires_grad_(False).eval().to("cuda:0")
            for draw in d["draws"]:
                rows = {k:run.validate(folder,selection,d,w,draw,k) for k in d["arms"]}
                check(all(r["checkpoint"]["sha256"]==sha for r in rows.values()),"Unverified checkpoint")
                cells[f"{w}_{draw}"],batch = reconstruct(model,rows,archive,scaler,processor,pool)
                records.extend(batch)
                print("Rebuilt local",group,w,draw,flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(files=={k:e1.sha256_file(folder/k) for k in sorted(expected)},"Drifted records")
    # Reuse the same source-cluster estimator. Only the tail-length lookup changes.
    with patch.object(statistics.run.live,"CONTROLS",run.live.CONTROLS):
        summaries = {m:statistics.aggregate(records,d,m) for m in
                     ("direct",d["primary"],d["mechanism"],"local_second","local_full")}
    return dict(inputs=files,scope=group,selection=selection,gpu=gpu,records=records,cells=cells,
                summary=summaries,code=e1.sha256_file(Path(__file__)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=run.GROUPS)
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--selection",required=True)
    parser.add_argument("--workers",type=int,default=4,choices=range(1,11))
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    dest = run.directory(args.group,args.pilot)
    result = report(dest,args.group,args.selection,args.workers)
    frames.save(dest/"summary.json",result,args.verify)
    print("Checked local",args.group,len(result["records"]))
