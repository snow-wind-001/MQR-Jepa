"""Restore original P0 development decision states for a new neural controller.

Reconstruct the RNG stream without fitting a model or executing either
option. Content must match the recorded JEPA observation tape by block.
The goal and physical calibration fields are for the simulator only.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import mqr_jepa_innovation_tape as tape
from mqr.jepa import route_a_p0_memory as p0

CACHE = tape.TAPES.parent/"neural_starts"


def environment() -> p0.PushCubeV4Env:
    if mujoco.__version__ != "3.3.7":
        raise ValueError("Requires P0 MuJoCo 3.3.7")
    cfg = p0.P0ProtocolConfig()
    return p0.PushCubeV4Env(p0.PushCubeV4Config(obs_protocol="full_state",mode="memory_v4",
                         shift_name="nominal",substeps=cfg.substeps,max_steps=cfg.max_push_steps,
                         goal_radius=cfg.goal_radius))


def source(env, seed: int) -> tuple:
    if seed not in p0.DEV_SEEDS:
        raise ValueError("P0 development only")
    rng = np.random.default_rng(seed*1009+31)
    demos = p0.generate_source_demonstrations(env,rng,cfg=p0.P0ProtocolConfig(),n_demos=32)
    return rng,demos


def blocks(env,seed: int,rng: np.random.Generator):
    """Mirror the P0 physics draws. Checksums below reject any schedule drift."""
    cfg = p0.P0ProtocolConfig()
    keys = p0.seed_key_angles(seed)
    def physical(name,suite,active,n,delay,window=None,rule="penultimate",forbidden=None,split="train"):
        return [p0.generate_physical_episode(env,rng,cfg=cfg,suite=suite,split=split,
                phase_name=name,active_key_angles=active,
                all_forbidden_key_angles=keys if forbidden is None else forbidden,
                delay=int(rng.integers(*delay)) if isinstance(delay,tuple) else delay,
                event_window=window,rule_mode=rule) for _ in range(n)]

    def paired(name,suite,active,n,delay,offset=0):
        return p0.generate_paired_counterexamples(env,rng,cfg=cfg,suite=suite,phase_name=name,
                    active_key_angles=active,all_forbidden_key_angles=keys,delay=delay,
                    n_pairs=n,pair_id_offset=offset)

    yield physical("ambient_full_circle","jepa_pretrain",(0.,),cfg.source_jepa_episodes,
                   14,16,"ambient_unlabeled",(0.,))
    physical("ambient_full_circle_probe","jepa_probe",(0.,),28,14,16,"ambient_unlabeled",(0.,),"eval")
    yield physical("source_1write_latch","source_latch",keys[:2],cfg.source_latch_episodes,
                   (14,20),None,"single_latch")
    yield physical("t1_online_train","T1",keys[:2],cfg.t1_online_episodes,(14,21),16)
    yield paired("t1_paired_eval","T1",keys[:2],cfg.t1_eval_pairs,16)
    yield physical("t2_source_phi01","T2",keys[:2],cfg.t2_source_episodes,(16,25),16)
    yield physical("t2_target_unseen_phi23","T2",keys[2:],cfg.t2_target_episodes,(16,25),16)
    for j,d in enumerate(p0.T2_DELAYS):
        yield paired(f"t2_eval_L{d}","T2",keys[2:],cfg.t2_eval_pairs_per_delay,d,1000*j)
    for j,(name,num) in enumerate(zip(p0.T3_PHASES,(1,2,3,4,1,2),strict=True)):
        yield physical(name,"T3",keys[:num],cfg.t3_episodes_per_phase,(14,21),max(14,4*num+6))
        yield paired(name+"_eval","T3",keys[:num],cfg.t3_eval_episodes_per_phase//2,16,1000*j)


def paths(seed: int) -> tuple[Path,Path]:
    if seed not in p0.DEV_SEEDS:
        raise ValueError("Only explicit development seeds")
    return CACHE/f"starts-{seed}.npz",CACHE/f"starts-{seed}.json"


def provenance(seed: int) -> dict:
    return {"file":sha256(Path(__file__).read_bytes()).hexdigest(),
            "generator":sha256(Path(p0.__file__).read_bytes()).hexdigest(),
            "tape":sha256(tape.paths(tape.TAPES,seed)[1].read_bytes()).hexdigest(),
            "environment":sha256((ROOT/"mqr/jepa/contact_benchmark_v4.py").read_bytes()).hexdigest()}


def load(seed: int) -> tuple[dict,dict]:
    data,meta = paths(seed)
    info = json.loads(meta.read_text())
    if info["seed"]!=seed or info["sources"]!=provenance(seed):
        raise ValueError("Stale physics starts")
    with np.load(data,allow_pickle=False) as fp:
        arrays = {k:fp[k] for k in fp}
    if info["sha256"]!={k:tape.array_digest(v) for k,v in arrays.items()}:
        raise ValueError("Changed physics starts")
    return arrays,info


def collect(seed: int, verify: bool) -> None:
    dest,meta = paths(seed)
    CACHE.mkdir(exist_ok=True,parents=True)
    if not verify and (dest.exists() or meta.exists()):
        raise FileExistsError("Preserve earlier starts")
    before = provenance(seed)
    tape_arrays,reference = tape.load(tape.TAPES,seed,require_reference=False)
    env = environment()
    rng,demos = source(env,seed)
    arrays = {"source.obs":np.concatenate([e.observations[:-1] for e in demos]),
              "source.next":np.concatenate([e.observations[1:] for e in demos]),
              "source.actions":np.concatenate([e.actions for e in demos]),
              "source.offsets":np.cumsum([0,*(len(e.actions) for e in demos)])}
    manifests = {}
    parameters = None
    for eps in blocks(env,seed,rng):
        name = eps[0].phase_name
        sha = sha256(b"".join(bytes.fromhex(p0.episode_content_hash(e)) for e in eps)).hexdigest()
        if name != "source_1write_latch":
            if (reference["blocks"][name]["input_sha256"]!=sha or
                    not np.array_equal(tape_arrays[name+".pairs"],[e.pair_id for e in eps])):
                raise ValueError("Different P0 stream at "+name)
        fields = sorted(eps[0].env_params)
        if parameters is None:
            parameters = fields
        if parameters!=fields or any(sorted(e.env_params)!=fields for e in eps):
            raise ValueError("Changed simulator parameters")
        for k in ("true_goal_xy","obs_goal_xy","init_qpos","init_qvel"):
            arrays[name+"."+k] = np.stack([getattr(e,k) for e in eps])
        arrays[name+".pulse"] = np.stack([e.prefix_obs[-1,23:] for e in eps])
        arrays[name+".params"] = np.array([[e.env_params[k] for k in fields] for e in eps])
        manifests[name] = {"input_sha256":sha,"n":len(eps),"split":eps[0].split}
        print(seed,name,len(eps),sha[:10],flush=True)
    if set(manifests)!=set(reference["blocks"])|{"source_1write_latch"} or before!=provenance(seed):
        raise ValueError("Missing histories or changed sources")
    info = dict(seed=seed,sources=before,fields=parameters,blocks=manifests,
                sha256={k:tape.array_digest(v) for k,v in arrays.items()})
    if verify:
        if load(seed)[1]!=info:
            raise ValueError("Irreproducible physics")
    else:
        with dest.open("xb") as fp:
            np.savez(fp,**arrays)
        with meta.open("x") as fp:
            json.dump(info,fp,indent=2,sort_keys=True,allow_nan=False)
        load(seed)
    print("VERIFIED",seed,len(reference["blocks"]),"matched blocks",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,choices=p0.DEV_SEEDS,required=True)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    for s in args.seeds:
        collect(s,args.verify)
