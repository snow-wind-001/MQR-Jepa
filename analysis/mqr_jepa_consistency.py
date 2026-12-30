"""Recompute E1 suffix corrections, physical stops, paired gates and conditional contrasts."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_outcomes as inference
from analysis import mqr_jepa_temporal_planes as geometry
from analysis.mqr_jepa_arrival_live import unpack_array
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed, paired, read
from analysis.mqr_jepa_intact_conditioning import initial_blocks
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_local_inverse import predict
from experiments import mqr_jepa_consistency as run

PRIMARY, ALWAYS = run.PRIMARY, "consistency_always"
FIT_TO_CHECK = ("always","swap","sum","endpoint","matched","action","full")


def projections(x: np.ndarray, u: np.ndarray, scale: float) -> dict:
    """Build five-by-five time projectors with trigonometry and SVD instead of eigenvectors."""
    m = u.shape[2]
    joint = np.concatenate((x/np.sqrt(x.shape[2]), u/(5.*np.sqrt(m)*scale)),axis=2)
    n = len(x)
    ids = np.arange(n)
    def empty():
        return np.zeros((n,5,5),float)
    out = {"full":np.broadcast_to(np.eye(5),(n,5,5))}
    energy = np.square(u).sum((1,2))
    for mode in ("adaptive","swap","sum","endpoint"):
        p = geometry.extend(empty(),geometry.first(joint,mode))
        stack = [p]
        for _ in range(m):
            rem = u-p@u
            i = np.linalg.norm(rem,axis=1).argmax(1)
            v = rem[ids,:,i]/np.maximum(np.sqrt(energy[:,None]),1.e-30)
            p = geometry.extend(p,v)
            stack.append(p)
        if mode=="adaptive":
            match = sum(((np.square(q@u).sum((1,2)) < .95*(1.-1.e-12)*energy).astype(int))
                        for q in stack[:-1])
        out[mode] = np.stack(stack)[match,ids]
    p = empty()
    stack = []
    U,s,_ = np.linalg.svd(u,full_matrices=False)
    for i in range(m+1):
        axis = np.linalg.svd(x-p@x,full_matrices=False)[0][:,:,0]
        if i < m:
            axis = np.where(s[:,i:i+1] > 1.e-8*np.sqrt(energy[:,None]),U[:,:,i],axis)
        p = geometry.extend(p,axis)
        stack.append(p)
    out.update(action=stack[m-1],action_matched=np.stack(stack)[match,ids])
    return out


def physics(row: dict, archive, offsets: np.ndarray, reference: dict) -> dict:
    """Use the pinned SWM criteria, including non-periodic Reacher joint differences."""
    tr = row["physical"]
    task = row["task"]
    check(len(tr)==row["n_eval"],"Missing physical trajectory")
    gap, unequal, integration_changes = 0.,0,0
    x,y = executed(row),executed(reference)
    for slot, item in enumerate(tr):
        t = row["trace"]["live_steps"][slot]
        z = np.asarray(item["after"])
        goal = np.asarray(item["target"])
        e,k = row["starts"][slot]
        i = int(offsets[e])+k
        j = i+25
        check(item["slot"]==slot and len(z)==t and np.isfinite(z).all(),"Bad slot or trajectory")
        if task=="tworoom":
            target = archive["proprio"][j]
            check(np.allclose(item["initial"],archive["proprio"][i],atol=1.e-5,rtol=0.),"Wrong initial point")
            hits = np.linalg.norm(z.astype("f")-goal.astype("f"),axis=1)<16.
        elif task=="reacher":
            target = archive["qpos"][j]
            hits = (np.abs(z[:,:2]-goal)<.05).all(1)
            check(len(item["internal"])==t,"Missing Reacher command")
            for pos,sub in enumerate(item["internal"]):
                check(1<=len(sub)<=2 and np.array_equal(sub[-1]["q"],z[pos]), "Missing internal step")
                valid = np.array([np.all(np.abs(np.array(s["q"])-goal)<.05) for s in sub])
                check(not valid[:-1].any() and (len(sub)==2 or hits[pos]) and
                      all(not hit or s["last"] for s,hit in zip(sub,valid,strict=True)), "First internal hit lost")
        elif task=="pusht":
            target = archive["state"][j,:5]
            angle = np.abs(z[:,4]-goal[4])
            hits = (np.linalg.norm(z[:,:4]-goal[:4],axis=1)<20.) & (np.minimum(angle,2*np.pi-angle)<np.pi/9)
        else:
            check(task=="cube" and np.array_equal(item["initial"],np.r_[archive["qpos"][i],archive["qvel"][i]]),
                  "Wrong initial 3D state")
            check(len(bytes.fromhex(item["integration"]))==32,"Invalid initial state digest")
            integration_changes += int(item["integration"]!=reference["physical"][slot]["integration"])
            target = np.r_[archive["privileged_block_0_pos"][j],archive["privileged_block_0_quat"][j]]
            hits = np.linalg.norm(z[:,:3]-goal[:3],axis=1)<=.04
        check(np.allclose(target,goal,atol=5.e-5,rtol=0.) and
              run.stopping.first_hit(hits,1)==(t if row["episode_successes"][slot] else None),
              f"Original stopping rule mismatch in {task} slot {slot}")
        anchor = reference["physical"][slot]
        check(anchor["target"]==item["target"],"Goal drift")
        common = min(t,len(anchor["after"]))
        changed = np.flatnonzero((x[:common,slot]!=y[:common,slot]).any(1))
        end = int(changed[0]) if len(changed) else common
        check(end>=min(t,35),"Premature physical change")
        diff = float(np.abs(z[:end]-np.asarray(anchor["after"][:end])).max())
        gap = max(gap,diff)
        unequal += int(diff>0.)
    check(gap<=(1.e-8 if task=="cube" else 0.), f"Unpaired physical states {task} {gap}")
    return dict(transitions=sum(row["trace"]["live_steps"]),common_max_gap=gap,
                nonidentical_prefixes=unequal,initial_integration_changes=integration_changes)


def nominal(rows: dict) -> tuple:
    """Read only the complete identity record and hash-checked nominal Direct plans."""
    base, identity = rows["direct"], rows["identity"]
    run.panel.validate_pair(base, identity)
    stats = np.asarray(rows[PRIMARY]["trace"]["primitive_mean_scale"])
    scale = float(np.sqrt(np.mean(stats[1,:3]**2)))
    parts = []
    sent = executed(base)
    for i, call in enumerate(base["trace"]["solver_calls"]):
        seen = unpack_array(identity["trace"]["identity_latents"][i])
        cmd = initial_blocks(identity) if not i else unpack_array(rows[PRIMARY]["trace"]["plans"][i]["nominal"])
        check(digest(cmd)==call["plan_sha256"] and list(map(digest,cmd))==call["per_slot_sha256"],
              "Wrong original plan")
        physical = inverse_transform(cmd,stats)
        for j,slot in enumerate(call["slots"]):
            length = min(25,base["trace"]["live_steps"][slot]-25*i)
            check(np.array_equal(sent[25*i:25*i+length,slot],physical[j,:length]),"Unpaired reference commands")
        delta = np.diff(np.concatenate((seen[:,:1],seen[:,2:]),1).astype(float),axis=1)
        actions = physical[:,:,:3].astype(float).reshape(len(seen),5,5,-1).sum(2)
        parts.append(dict(z=seen[:,0].astype(float), g=seen[:,1].astype(float), end=seen[:,-1].astype(float),
                          nominal=cmd, physical=physical, x=delta, u=actions, slots=call["slots"],
                          p=projections(delta,actions,scale)))
    return stats, scale, parts


def project(block: dict, mode: str, log: dict) -> tuple:
    p = block["p"][mode]
    k = np.rint(np.trace(p,axis1=1,axis2=2)).astype(int)
    x, a = p@block["x"], p@block["u"]
    energy = np.square(block["u"]).sum((1,2))
    ratio = np.divide(np.square(a).sum((1,2)), energy, out=np.ones_like(energy), where=energy>0.)
    check(log["rows"]==k.tolist() and np.allclose(ratio,log["retained"],atol=1.e-8,rtol=0.),"Rank or energy drift")
    return x,a,k,dict(rows=int(k.sum()),plans=len(k),below_target=int((ratio<.95-1.e-12).sum()),
                      retained_sum=float(ratio.sum()))


def check_gate(predicted: np.ndarray, sent: np.ndarray, scale: float) -> tuple:
    signal = np.square(sent).sum(1)
    residual = np.square(predicted-sent).sum(1)
    return (signal>1.e-12*scale**2)&(residual<signal),signal,residual


def method_audit(row: dict, stats: np.ndarray, scale: float, parts: list) -> tuple:
    policy = run.method.POLICIES[row["mode"]]
    hist = row["trace"]["plans"]
    t, m = parts[0]["z"].shape[1],min(3,stats.shape[1])
    summary = dict(compute_ms=[r["compute_ms"] for r in hist],wall_ms=[r["wall_ms"] for r in hist],
                   shared_trace_bytes=hist[0]["forecast_bytes"],first_bytes=hist[0]["extra_bytes"])
    size = 0
    if policy.keep:
        u,b,k,summary["first"] = project(parts[0],policy.basis,hist[0])
        size = int(k.sum())*(t+m)*8+len(k)*(16+t*4+m*8)
    check(size==summary["first_bytes"],"Bad packed byte count")
    if len(parts)==1:
        return summary,{}
    log, call = hist[1], row["trace"]["solver_calls"][1]
    second = parts[1]
    idx = second["slots"]
    base = second["physical"]
    physical = base[:,:,:m].astype(float)
    total = physical.sum(1)
    gates = {}
    if policy.basis=="none":
        request = -.5*total
    else:
        x,a,_,summary["second"] = project(second,policy.basis,log)
        increments = second["x"]
        if policy.keep:
            x = np.concatenate((u[idx],x),1)
            a = np.concatenate((b[idx],a),1)
            increments = np.concatenate((parts[0]["x"][idx],increments),1)
            check(k[idx].tolist()==log["previous"],"Wrong live memory index")
        lam = .01*np.maximum(np.square(increments).sum(2).mean(1),1.e-12)
        request = predict(x,a,second["g"]-second["z"],lam)-total
        if policy.keep:
            z0 = parts[0]["z"][idx]
            sent = parts[0]["u"][idx].sum(1)
            estimate = predict(x,a,second["z"]-z0,lam)
            predicted = predict(x,a,parts[0]["end"][idx]-z0,lam)
            gate,signal,error = check_gate(estimate,sent,scale)
            check(np.allclose(log["estimate"],estimate,rtol=0,atol=1.e-6) and gate.tolist()==log["passed"],
                  "Incorrect gate or measured history")
            gates = dict(gate=gate, imagined=check_gate(predicted,sent,scale)[0],
                         signal=signal/scale**2,margin=(signal-error)/np.maximum(signal,1.e-12*scale**2))
    diff = float(np.max(np.abs(request-np.array(log["requested"]))))
    check(diff < 1.e-6,"Inconsistent request")
    if policy.guarded:
        request[~gates["gate"]] = 0.
    amplitude = np.linalg.norm(request,axis=1)
    target = physical.copy()
    target[:,10:] += (request/np.maximum(15.,amplitude[:,None]/scale))[:,None]
    raw,updated = unpack_array(log["nominal"]),unpack_array(log["adjusted"])
    check(np.array_equal(raw,second["nominal"]) and digest(updated)==call["plan_sha256"]
          and list(map(digest,updated))==call["per_slot_sha256"]
          and int((raw!=updated).any((1,2)).sum())==log["nonzero_updates"],"Changed nominal or released blocks")
    actual = inverse_transform(updated,stats)
    discrepancy = float(np.max(np.abs(actual[:,:,:m]-target)))
    check(discrepancy<1.e-5 and updated[:,:2].tobytes()==raw[:,:2].tobytes()
          and updated.reshape(base.shape)[:,:,m:].tobytes()==raw.reshape(base.shape)[:,:,m:].tobytes()
          and np.linalg.norm(actual[:,:,:m]-physical,axis=2).max()<=scale+1.e-5,"Command drift")
    if policy.guarded:
        off = ~gates["gate"]
        check(raw[off].tobytes()==updated[off].tobytes(),"Rejected slot rounded through a decoder")
    sent = executed(row)
    for i,s in enumerate(idx):
        stop = row["trace"]["live_steps"][s]
        check(np.array_equal(actual[i,:stop-25],sent[25:stop,s]),"Physical command not sent")
    summary.update(clipped=int((amplitude>15.*scale).sum()),request_error=diff,command_error=discrepancy)
    return summary,gates

def cell(rows: dict, archive, offsets: np.ndarray) -> tuple:
    stats,scale,parts = nominal(rows)
    direct = rows["direct"]
    n = direct["n_eval"]
    slots = parts[1]["slots"] if len(parts)>1 else []
    details, masks, stops, bytes_by_slot = {}, {}, {}, {}
    y = {}
    for mode, row in rows.items():
        y[mode] = np.array(row["episode_successes"],dtype=int)
        stops[mode] = np.array(row["trace"]["live_steps"])
        actions = executed(row)
        bytes_by_slot[mode] = [actions[:t,i].tobytes() for i,t in enumerate(stops[mode])]
        if mode in run.SHARED:
            continue
        report, gates = method_audit(row,stats,scale,parts)
        report.update(physical=physics(row,archive,offsets,direct),paired=paired(direct,row))
        details[mode] = report
        if run.method.POLICIES[mode].keep:
            masks[mode] = {}
            for field in ("gate","imagined","signal","margin"):
                col = np.zeros(n,dtype=bool if field in ("gate","imagined") else float)
                if slots:
                    col[slots] = gates[field]
                masks[mode][field] = col
    check(all(np.array_equal(masks[PRIMARY][k],masks[ALWAYS][k]) for k in masks[PRIMARY]),
          "Different consistency evidence")
    mask = masks[PRIMARY]["gate"]
    real = stops["direct"]>35
    replanned = stops["direct"]>25
    for i, passed in enumerate(mask):
        arm = ALWAYS if passed else "direct"
        check((y[PRIMARY][i],stops[PRIMARY][i],bytes_by_slot[PRIMARY][i])==
              (y[arm][i],stops[arm][i],bytes_by_slot[arm][i]), "Offline gating decomposition failed")
    if slots:
        issued = unpack_array(rows[PRIMARY]["trace"]["plans"][1]["adjusted"])
        common = unpack_array(rows[ALWAYS]["trace"]["plans"][1]["adjusted"])
        check(issued[mask[slots]].tobytes()==common[mask[slots]].tobytes(),"Accepted proposals differ")
    outcome = {k:v for k,v in y.items() if k!="identity"}
    for mode in run.ARMS:
        if mode in (PRIMARY,ALWAYS):
            continue
        tag = mode.removeprefix("consistency_")
        outcome["shared_gate_"+tag] = np.where(mask,y[mode],y["direct"])
        if mode in masks:
            outcome["own_gate_"+tag] = np.where(masks[mode]["gate"],y[mode],y["direct"])
    outcome["imagined_gate"] = np.where(masks[PRIMARY]["imagined"],y[ALWAYS],y["direct"])
    cost = y[ALWAYS]-y["direct"]
    def matched(pool):
        return float(cost[pool].sum())*int(mask[pool].sum())/max(1,int(pool.sum()))
    counts = dict(replanned=int(replanned.sum()),reached36=int(real.sum()),accepted=int(mask.sum()),
                  accepted36=int(mask[real].sum()),prevented=int(((cost<0)&~mask).sum()),
                  missed=int(((cost>0)&~mask).sum()),random25=matched(replanned),random35=matched(real),
                  net=int((y[PRIMARY]-y["direct"]).sum()))
    check(counts["net"]==int(cost.sum())+counts["prevented"]-counts["missed"], "Gate attribution mismatch")
    records = []
    for i,(origin,step) in enumerate(direct["starts"]):
        records.append(dict(episode=origin,step=step,slot=i,train=direct["train_seed"],draw=direct["eval_seed"],
                           task=direct["task"],stops={m:int(s[i]) for m,s in stops.items()},
                           outcomes={m:int(s[i]) for m,s in outcome.items()},
                           gates={m:{k:v[i].item() for k,v in p.items()} for m,p in masks.items()}
                           if replanned[i] else {}))
    return dict(methods=details,counts=counts,reference=physics(direct,archive,offsets,direct)),records


def aggregate(rows: list) -> dict:
    modes = sorted(rows[0]["outcomes"])
    data = inference.Outcomes(np.array([r["task"] for r in rows]), np.array([r["train"] for r in rows]),
                      np.array([[r["episode"],r["step"]] for r in rows]),
                      np.array([r["stops"]["direct"]>25 for r in rows]),
                      {m:np.array([r["outcomes"][m] for r in rows]) for m in modes})
    return inference.analyze(data,PRIMARY,[m for m in modes if m not in ("direct",PRIMARY)])


def report(folder: Path, sha: str, pilot: bool, task: str) -> dict:
    import h5py
    import hdf5plugin  # noqa: F401

    d = run.setup(pilot)
    lock = run.panel.selection(folder,sha)
    check(task in d["tasks"] and lock["design"]==d,"Changed configuration")
    names = {run.name(d,task,*key) for key in product(d["weights"],d["draws"],d["arms"])}
    pattern = d["split"]+"-"+task+"-*.json"
    check(names=={p.name for p in folder.glob(pattern)}=={p.name for p in (folder/"requests").glob(pattern)}
          and all(read(folder/"requests"/p)["requested_ns"]>lock["created_ns"] for p in names),
          "Incomplete panel or invalid registration")
    base = folder if pilot else run.REFERENCE
    files = {folder/name for name in names} | {base/run.name(d,task,*key)
            for key in product(d["weights"],d["draws"],run.SHARED)}
    def hashes():
        return {f.parent.name+"/"+f.name:run.e1.sha256_file(f) for f in sorted(files)}
    start = hashes()
    data, all_rows = {},[]
    with h5py.File(run.HOME/"datasets"/(TASKS[task]+".h5"),"r") as archive:
        offsets = archive["ep_offset"][:].ravel()
        for w,draw in product(d["weights"],d["draws"]):
            rows = {m:run.validate(folder,d,sha,task,w,draw,m) for m in d["arms"]}
            if not pilot:
                rows["identity"] = run.shared(folder,d,task,w,draw,"identity")
            check(all(r["checkpoint"]["sha256"]==run.e1.sha256_file(run.HOME/"checkpoints"/run.e1.checkpoint(
                  run.HOME,task,w)) for r in rows.values()), "Unexpected frozen checkpoint")
            data[f"{w}_{draw}"],batch = cell(rows,archive,offsets)
            all_rows.extend(batch)
            print("Checked consistency cell",task,w,draw,flush=True)
    check(start==hashes() and run.versions()==d["code"], "Source drift while auditing")
    return dict(selection=sha,files=start,task=task,cells=data,rows=all_rows,statistics=aggregate(all_rows))


def whole(sha: str) -> dict:
    d = run.setup(False)
    lock = run.panel.selection(run.OUT,sha)
    check(d==lock["design"],"Invalid source at aggregate")
    rows, inputs = [],{}
    for task in d["tasks"]:
        path = run.OUT/f"summary_{task}.json"
        record = read(path)
        check(record==report(run.OUT,sha,False,task),"Task summary changed")
        inputs[task] = run.e1.sha256_file(path)
        rows.extend(record["rows"])
    check(len(rows)==3600,"Incomplete task panel")
    return dict(selection=sha,inputs=inputs,statistics=aggregate(rows))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=(*run.e1.TASKS,"all"),required=True)
    parser.add_argument("--selection",required=True)
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    folder = args.pilot.resolve() if args.pilot else run.OUT
    check(not args.pilot or (args.task=="pusht" and run.HOME/"cache" in folder.parents),"Invalid pilot")
    data = whole(args.selection) if args.task=="all" else report(folder,args.selection,bool(args.pilot),args.task)
    output = folder/f"summary_{args.task}.json"
    if args.verify or output.exists():
        check(read(output)==data,"Reconstruction changed")
    else:
        run.panel.create(output,data)
    print("Verified consistency",args.task,len(data.get("rows",[])),flush=True)
