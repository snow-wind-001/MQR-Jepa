"""Paired source and training-weight effects, keeping repeated origins together within task."""
from __future__ import annotations

from itertools import product

import numpy as np

from analysis.mqr_jepa_intact_audit import check

SEED = 64213
RESAMPLES = 10000


def flips(counts: np.ndarray) -> float:
    """Exact two-sided paired sign flips over independent *trained weights* only."""
    values = np.asarray(counts)
    check(values.ndim == 1 and len(values) in (1,2,3) and np.issubdtype(values.dtype, np.integer),
          "Use small vectors of integer net differences")
    sums = np.asarray(list(product((-1,1), repeat=len(values))))@values
    return float((np.abs(sums) >= abs(values.sum())).mean())


def bootstrap(x: np.ndarray, sources: np.ndarray, rng: np.random.Generator, draws: int) -> np.ndarray:
    """[W, starts, arms] -> [draws, arms]. Resample episodes, preserving their full multiplicity."""
    check(x.ndim==3 and sources.shape==(x.shape[1],) and min(x.shape)>0 and draws>0,
          "Missing task or source")
    _, groups, size = np.unique(sources,return_inverse=True,return_counts=True)
    values = np.zeros((len(size),x.shape[-1]), np.float64)
    np.add.at(values,groups,x.mean(0))
    idx = rng.integers(len(size),size=(draws,len(size)))
    # Integer multiplicities avoid materializing a draws × rows × arms result.
    copies = np.zeros_like(idx,dtype=np.float64)
    np.add.at(copies,(np.arange(draws)[:,None],idx),1.)
    return (copies@values)/(copies@size)[:,None]


def contrasts(arms: list) -> dict:
    output = {f"ring_minus_{other}":{"ring":1,other:-1} for other in arms if other!="ring"}
    for proposed,other in (("adjoint","direct"),("first_ring","first_adjoint"),
                           ("ring_adjoint","adjoint"),("ring_feedback","ring_adjoint"),
                           ("ring_off","ring_adjoint"),("local_ring","direct"),
                           ("local_direct","direct"),("local_adjoint","local_direct"),
                           ("local_ring","local_direct"),("local_ring","local_adjoint"),
                           ("local_ring","local_ring_off"),("local_ring","local_swap"),
                           ("local_ring","ring")):
        if proposed in arms and other in arms:
            output[f"{proposed}_minus_{other}"]={proposed:1,other:-1}
    experiment = dict(ring=1,ring_off=-1,ring_feedback=-1,ring_adjoint=1)
    if set(experiment).issubset(arms):
        output["feedback_interaction"]=experiment
    if {"local_ring","local_direct"}.issubset(arms):
        output["camera_interaction"]=dict(local_ring=1,local_direct=-1,ring=-1,direct=1)
    return output


def summarize(counts: np.ndarray, trial: np.ndarray, labels: list, mask: np.ndarray) -> dict:
    check(counts.ndim==3 and counts.shape[-1]==len(labels) and trial.shape[1]==len(labels)
          and mask.shape==counts.shape[:2], "Misaligned table")
    answer = {}
    for name,terms in contrasts(labels).items():
        weight = np.array([terms.get(k,0) for k in labels],dtype=np.int64)
        difference = counts@weight
        delta = difference.sum(1)
        ci = np.quantile(trial@weight,[.025,.975])
        answer[name] = dict(net=int(delta.sum()), per_weight=delta.tolist(), p=flips(delta),
                            difference=float(difference.mean()), interval=ci.tolist())
        if len(terms)==2:
            answer[name].update(rescued=int((difference>0).sum()), lost=int((difference<0).sum()),
                                among_direct_success=int(difference[mask].sum()),
                                among_direct_fail=int(difference[~mask].sum()))
    return answer


def table(cells: dict, tasks: list, weights: list, draws: list, arms: list,
          resamples: int = RESAMPLES) -> dict:
    """Each cell contributes all starts, irrespective of sensor, early success or eligibility."""
    rng = np.random.default_rng(SEED)
    results = dict(weights=weights, draws=draws, resamples=resamples, seed=SEED, tasks={})
    all_counts, distributions = [], []
    expected = {f"{task}-s{w}-e{e}" for task,w,e in product(tasks,weights,draws)}
    check(set(cells)==expected and len(set(arms))==len(arms) and {"direct","ring"}.issubset(arms),
          "Unexpected panel or controls")
    for task in tasks:
        batches = [[cells[f"{task}-s{w}-e{e}"] for e in draws] for w in weights]
        for ws in batches:
            for base, cell in zip(batches[0],ws,strict=True):
                check(base["starts"]==cell["starts"] and set(cell["summary"])==set(arms),
                      "Paired weights had different starts or methods")
        starts = np.concatenate([x["starts"] for x in batches[0]],0)
        def stack(field):
            return np.stack([np.concatenate([
                np.stack([c["summary"][k][field] for k in arms],1) for c in ws],0) for ws in batches])
        hits = stack("hits").astype(np.int64)
        stops = stack("stops")
        check(starts.shape==(hits.shape[1],2) and hits.shape==stops.shape and np.isin(hits,[0,1]).all()
              and ((stops>=1)&(stops<=50)&((hits==1)|(stops==50))).all(),"Invalid durations")
        layout = {}
        for j,k in enumerate(arms):
            trace = [c["summary"][k] for ws in batches for c in ws]
            check(sum(x["count"] for x in trace)==hits[:,:,j].sum(),"Hit tally changed")
            layout[k] = dict(count=int(hits[:,:,j].sum()), per_weight=hits[:,:,j].sum(1).tolist(),
                             prefix=int((stops[:,:,j]<=25).sum()), steps=int(stops[:,:,j].sum()),
                             issued_change=sum(x["vs_direct"]["issued"] for x in trace),
                             ring_changed=sum(x["ring_minus"]["issued"] for x in trace),
                             above=sum(x["ring_minus"]["above"] for x in trace))
        sample = bootstrap(hits,starts[:,0],rng,resamples)
        results["tasks"][task] = dict(size=int(hits.shape[0]*hits.shape[1]),
            unique_sources=len(np.unique(starts[:,0])),unique_origins=len(np.unique(starts,axis=0)),
            arms=layout, contrasts=summarize(hits,sample,arms,hits[:,:,arms.index("direct")].astype(bool)))
        all_counts.append(hits)
        distributions.append(sample)
    check(len({x.shape for x in all_counts})==1, "Task weights must be equal")
    counts = np.concatenate(all_counts,1)
    results["total"] = int(counts.shape[0]*counts.shape[1])
    results["counts"] = dict(zip(arms,counts.sum((0,1)).tolist()))
    results["macro"] = summarize(counts,np.mean(distributions,axis=0),arms,counts[:,:,arms.index("direct")].astype(bool))
    return results
