"""Run the fixed two-stage E1 controllers on both public CLEAR-LeWM PushT manifests."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN,EVAL,check,digest,read
from experiments import mqr_jepa_clear as clear
from experiments import mqr_jepa_staged_world as live

old, world = live.run, live.world
fit, base, sha, clips, panel = old.fit,old.base,old.sha,old.clips,old.panel
OUT, CACHE = old.OUT.parent/"clear", old.CACHE.parent/"clear"
PARENT = "d06492dda6252ab32a84a02bd19b1d842877713f11ebfe80baeef61268415e9c"
HISTORICAL = "ba1a8d5130bf8964ea726efac095c6f83c8487c7d49ce594ab0ce5d17a147be3"
LEVELS = ("strict","moderate")
MAP = clear.OUT/"sources/pusht.json"
sys.path.insert(0,str(clear.CLEAR))


def previous(level: str, w: int, draw: int) -> dict:
    check(level in LEVELS and w in TRAIN and draw in EVAL,"Unexpected comparison")
    directory = clear.OUT/"pusht"/level
    f = directory/clear.rowname(w,draw,"direct")
    index = read(directory/"summary.json")
    check(index["selection"] == HISTORICAL and index["inputs"][f.name] == sha(f),"Changed CLEAR Direct")
    return read(f)


def sources(level: str) -> tuple:
    """Bind the original camera inputs, the pre-start commands and the old scale, never refit."""
    check(level in LEVELS,"Unknown stopping rule")
    ledger = read(MAP)
    public, controls = old.old.audited("published")
    spec = dict(group=level, weights=list(TRAIN), draws=list(EVAL),n=100,inputs={},
                checkpoints=public["checkpoints"])
    rows,seen = {},set()
    used = {e for e,_ in read(clips.OUT/"clips.json")["windows"]}
    check(len(used)==4852,"Unrecognized predictor split")
    for draw in EVAL:
        filename = clear.manifest_name(level,draw)
        p = clear.MANIFESTS/"pusht"/filename
        info = ledger["manifests"][filename]
        manifest = read(p)
        starts = [[r["episode_id"],r["start_step"]] for r in manifest["pairs"]]
        check(sha(p)==info["sha256"] and info["starts"]==starts and len(starts)==100
              and all(r["goal_step"]==r["start_step"]+25 and not r["initial_success"]
                      for r in manifest["pairs"]), "Wrong start or goal")
        seen.update(e for e,_ in starts)
        fact = dict(starts=starts,initial_history_sha256=info["initial_history_sha256"],
                    action_statistics_sha256=ledger["action_statistics_sha256"],
                    outside=info["overlap"]["outside"],manifest=sha(p))
        spec["inputs"][str(draw)] = fact
        for w in TRAIN:
            ref = previous(level,w,draw)
            key = old.old.name(w,draw)
            check(ref["starts"]==starts and ref["protocol"]==level and
                  ref["manifest_sha256"]==sha(p) and ref["selection"]==HISTORICAL
                  and all(fact[k]==ref["trace"][k] for k in
                          ("initial_history_sha256","action_statistics_sha256"))
                  and digest(np.asarray(controls[key]["scale"]))==fact["action_statistics_sha256"],
                  "Changed scale, history or CLEAR provenance")
            rows[key] = dict(scale=controls[key]["scale"],reference=ref)
    check(not used.intersection(seen),"Evaluation reused a source from the local fit/probe partition")
    spec["origins"] = len(seen)
    return spec,rows


def design() -> dict:
    old.bind(PARENT)
    panel.selection(clear.OUT,HISTORICAL)
    check(clear.git(clear.CLEAR,"rev-parse","HEAD")==clear.PIN and
          not clear.git(clear.CLEAR,"status","--porcelain"),"Wrong CLEAR checkout")
    files = [Path(__file__), ROOT/"analysis/mqr_jepa_staged_clear.py",
             ROOT/"test_mqr_jepa_staged_clear.py", ROOT/"analysis/mqr_jepa_staged_clear_protocol.md",
             ROOT/"analysis/mqr_jepa_staged_repeat_results.md", MAP, Path(clear.__file__),
             Path(clear.stopping.__file__),old.OUT/"outcomes.json",
             *(clear.OUT/"pusht"/level/"summary.json" for level in LEVELS)]
    return dict(parent=PARENT,clear=HISTORICAL,tree=panel.tree_digest(clear.CLEAR/"clear_lewm"),
                primary=old.PRIMARY,methods={k:list(v) for k,v in old.ARMS.items()},
                upstream=list(old.WORLD),levels={k:sources(k)[0] for k in LEVELS},
                dependencies={str(f.relative_to(ROOT)):sha(f) for f in files})


def bind(selection: str) -> None:
    recorded = panel.selection(OUT,selection)
    check(recorded["design"]==design() and recorded["runtime"]==panel.environment()
          and recorded["code"]==panel.sources(),"Changed selection or inputs")


class SelectedRows:
    """Allow only exact frame indices and pre-start action slices in a declared batch."""

    def __init__(self, source, allowed: set):
        self.source, self.allowed = source, allowed

    def __getitem__(self, index):
        def scalar(x):
            return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))

        if isinstance(index, slice) and index.step is None and scalar(index.start) and scalar(index.stop):
            key = (int(index.start), int(index.stop))
        elif scalar(index):
            key = int(index)
        else:
            raise ValueError("Unsupported index type")
        if key not in self.allowed:
            raise ValueError("Undeclared frame or action read")
        return self.source[index]


def selected(archive, starts: list) -> dict:
    """Expose the existing two independent readers to a batch-restricted HDF5 view."""
    if not starts or any(e < 0 or t < 0 for e, t in starts):
        raise ValueError("Missing or negative source coordinates")
    offsets = np.full(max(e for e, _ in starts) + 1, -1, dtype=np.int64)
    lengths, frames, actions = {}, set(), set()
    for e, t in starts:
        if e not in lengths:
            offsets[e] = np.asarray(archive["ep_offset"][e]).item()
            lengths[e] = np.asarray(archive["ep_len"][e]).item()
        if offsets[e] < 0 or t + 25 >= lengths[e]:
            raise ValueError("Goal outside selected source")
        j = int(offsets[e]) + t
        frames.update((j, j + 25))
        if t:
            actions.add((j - min(t, 5), j))
    return dict(ep_offset=offsets, ep_len=lengths, action=SelectedRows(archive["action"], actions),
                pixels=SelectedRows(archive["pixels"], frames), state=SelectedRows(archive["state"], frames))


class WorldRows:
    """Minimal endpoints for SWM _extract_init_goal and exact pre-start action blocks.

    No video is requested. SWM uses only the first and last row of the frame pair.
    The experiment owns the HDF5 handle and closes it after completing the batch.
    """

    column_names = ("pixels", "state")
    h5_file = None

    def __init__(self, archive, starts: list):
        self.view = selected(archive, starts)
        self.starts = [(int(e), int(t)) for e, t in starts]
        self.history = {(e, max(0, t - 5), t) for e, t in self.starts if t}

    def load_chunk(self, episodes, starts, ends) -> list:
        requests = [(int(e), int(t), int(r)) for e, t, r in zip(episodes, starts, ends, strict=True)]
        offsets = self.view["ep_offset"]
        if len(requests) == 1 and requests[0] in self.history:
            e, t, r = requests[0]
            return [{"action": self.view["action"][offsets[e]+t:offsets[e]+r]}]
        check(requests == [(e, t, t + 26) for e, t in self.starts], "Unscheduled World read")
        pairs = []
        for e, t in self.starts:
            j = int(offsets[e]) + t
            pair = {k: torch.from_numpy(np.stack((self.view[k][j], self.view[k][j + 25])))
                    for k in self.column_names}
            pair["pixels"] = pair["pixels"].permute(0, 3, 1, 2)
            pairs.append(pair)
        return pairs


def install(instance, level: str) -> None:
    """Install the actual monotone hold counter used by CLEAR, including across t25."""
    from clear_lewm import runner,protocols

    check(Path(runner.__file__).resolve()==clear.CLEAR/"clear_lewm/runner.py" and level in LEVELS,
          "Unknown evaluation code or protocol")
    config = protocols.PROTOCOLS[level]
    check(config.goal_offset==25 and config.eval_budget==50 and config.success_mode=="task-sustained"
          and config.pusht_block_only==(level=="strict")
          and config.hold_steps("pusht")== (3 if level=="strict" else 1),"Incorrect protocol")
    runner._install_pusht_success(instance,config)


def simulate(item: tuple, *, level: str) -> tuple:
    """One Pymunk environment. The official wrapper determines all live stops."""
    from stable_worldmodel.envs.pusht.env import PushT

    (start,target),seed,actions = item
    check(actions.dtype==np.float32 and actions.shape in ((25,2),(50,2)) and
          np.isfinite(actions).all(),"Bad command panel")
    env = PushT()
    install(SimpleNamespace(envs=SimpleNamespace(envs=[env])),level)
    try:
        env.reset(seed=seed)
        path = [base.physical.snapshot(env)]
        env._set_state(start)
        env._set_goal_state(target)
        path.append(base.physical.snapshot(env))
        for t,action in enumerate(actions,1):
            _,_,hit,timeout,_ = env.step(action.copy())
            check(not timeout, "Unexpected truncation")
            path.append(base.physical.snapshot(env))
            if hit:
                path.extend([path[-1]]*(len(actions)-t))
                break
        img = env.render().copy() if t==25 and not hit else None
        return t,bool(hit),np.asarray(path,dtype="<f8"),img
    finally:
        env.close()


class Physics:
    """Supply only a new simulator to the already audited staged experiment."""

    def __init__(self, pool, level: str):
        self.pool,self.level = pool,level

    def map(self, fn, tasks, chunksize: int):
        check(fn is base.physical.simulate,"Unexpected executor input")
        return self.pool.map(partial(simulate,level=self.level),tasks,chunksize=chunksize)


@dataclass(frozen=True)
class Batch(old.Batch):
    level: str
    pilot: bool

    @property
    def root(self) -> Path:
        return CACHE/"pilot" if self.pilot else OUT

    @property
    def record(self) -> Path:
        return self.root/self.level/(self.key+".json")

    @property
    def folder(self) -> Path:
        return CACHE/("pilot-data" if self.pilot else "data")/self.level/self.key

    def upstream(self, arm: str) -> Path:
        return self.root/"world"/self.level/(self.key+"-"+arm+".json")


def batches(selection: str, pilot: bool):
    import cv2

    cv2.setNumThreads(1)
    gpu = old.e1.bind_gpu()
    if not pilot:
        bind(selection)
    _,processor = fit.tokens.preprocess()
    inventory = read(fit.tokens.OUT)
    processed = 0
    for level in LEVELS:
        spec,book = old.old.development() if pilot else sources(level)
        for w in spec["weights"]:
            info = inventory["weights"][str(w)]
            check(info["weights"]==spec["checkpoints"][str(w)], "Changed released weights")
            model = fit.checkpoint(w,info)
            policies = old.stage.controllers(w,gpu)
            before = old.stage.fingerprints(model,policies)
            for draw in spec["draws"]:
                yield Batch(model,policies,processor,spec,book[old.old.name(w,draw)],w,draw,level,pilot)
                processed += 1
            check(before==old.stage.fingerprints(model,policies), "Changed frozen network")
            del model,policies
            gc.collect()
            torch.cuda.empty_cache()
    if not pilot:
        bind(selection)
    check(processed==(2 if pilot else 18),"Incomplete grid")


def check_direct(group: str, w: int, draw: int, metadata: dict, calls: list, first: dict,
                 after: dict, result: dict) -> None:
    """Require exact reproduction of the original CLEAR Direct trace for either stop rule."""
    if group=="pilot":
        if metadata["level"]=="strict":
            ref = metadata["reference"]["trace"]["solver_calls"][0]
            check(calls[0]["plan"]==ref["plan_sha256"] and calls[0]["inputs"]==ref["inputs"],
                  "Changed pilot opening")
            return
    else:
        check(metadata["reference"]==previous(group,w,draw),"Wrong historical record")
    base.physical.check_baseline(metadata["reference"],dict(calls=calls),
                                 dict(result,slots=after["slots"],prefix=after["prefix"]))


def world_run(b: Batch, arm: str, case: dict, archive) -> dict:
    import eval as evaluator

    swm = evaluator.swm
    init = swm.World.__init__

    def wrapped(instance,*args,**kwargs):
        init(instance,*args,**kwargs)
        install(instance,b.level)

    def rows(name, *, keys_to_cache, cache_dir):
        check(name == "pusht_expert_train" and not keys_to_cache and Path(cache_dir) == clips.HOME,
              "Unexpected dataset")
        return WorldRows(archive, b.fact["starts"])

    with patch.object(swm.World,"__init__",wrapped), patch.object(world,"policy_class",live.policy_class), \
            patch.object(swm.data,"HDF5Dataset",rows):
        record = world.evaluate(evaluator,b.model,b.controllers,b.weight,b.draw,arm,b.spec,b.original)
    record["level"] = b.level
    compare_world(b,arm,record,case)
    return record


def compare_world(b: Batch, arm: str, record: dict, case: dict) -> None:
    check(record["arm"]==arm and record["level"]==b.level and
          record["model"]==b.spec["checkpoints"][str(b.weight)],"Changed World context")
    if b.pilot and b.level=="strict":
        world.reset.validate(record)
        output = case["arms"][arm]
        check(record["issued"]==output["sent"] and
              digest(np.asarray(record["success"],bool))==output["success"] and
              digest(np.asarray(record["trace"]["live_steps"],np.int64))==output["stops"],
              "Unexpected strict pilot result")
    else:
        live.verify(record,case,b.original["reference"])


@torch.no_grad()
def execute(phase: str, selection: str, workers: int, pilot: bool, verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1<=workers<=8 and not (pilot and (verify or selection)),"Invalid run")
    root = CACHE/"pilot" if pilot else OUT
    if phase=="world":
        check(pilot or read(root/"native.verified.json")=={"record":sha(root/"native.json")},
              "Missing repeated native run")
        native = read(root/"native.json")
        check(native["selection"]==selection,"Wrong native run")
    files = {}
    with h5py.File(clips.SOURCE,"r",swmr=True) as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for b in batches(selection,pilot):
            b.original["level"] = b.level
            key = b.level+"/"+b.key
            if phase=="native":
                with patch.object(old.old,"check_direct",check_direct):
                    case = old.cell(b,selected(archive,b.fact["starts"]),Physics(pool,b.level),verify)
                check(set(case["arms"])==set(old.ARMS) and case["origins"]==b.fact["starts"],
                      "Missing submission")
                clips.save(b.record,case,verify)
                files[key] = sha(b.record)
            else:
                check(sha(b.record)==native["files"][key],"Changed native record")
                case = read(b.record)
                for arm in old.WORLD:
                    record = world_run(b,arm,case,archive)
                    file = b.upstream(arm)
                    clips.save(file,record,verify)
                    files[key+"/"+arm] = sha(file)
                    gc.collect()
            print("Checked staged CLEAR",phase,key,flush=True)
            del b
    path = root/(phase+".json")
    clips.save(path,dict(selection=selection,files=files),verify)
    if verify:
        clips.save(root/(phase+".verified.json"),dict(record=sha(path)),False)
    print("Verified staged CLEAR",phase,len(files),flush=True)


def options(analysis: bool=False):
    cli = argparse.ArgumentParser(description=__doc__)
    if not analysis:
        cli.add_argument("phase",choices=("freeze","native","world"))
    cli.add_argument("--selection",default="")
    cli.add_argument("--workers",type=int,default=4)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    return cli.parse_args()


if __name__ == "__main__":
    args = options()
    if args.phase=="freeze":
        panel.make_lock(OUT,design(),"Frozen R to L under both CLEAR v0.8 PushT predicates.")
        print(sha(OUT/"design.json"))
    else:
        execute(args.phase,args.selection,args.workers,args.pilot,args.verify)
