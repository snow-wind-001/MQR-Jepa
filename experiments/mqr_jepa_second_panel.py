"""Paired E1 replays using a measured JEPA innovation and only the two actual Direct plans."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from itertools import product
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_counts as counts
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_content_update as content
from experiments import mqr_jepa_hidden_velocity as history
from experiments import mqr_jepa_raw_feedback as value
from mqr.jepa.frame_controller import DirectPlan, alternatives

temporal, study = history.verified, history.study
physics, native, fit = content.sim, study.prior, content.fit
sha, signed, seal = counts.sha, counts.signed, history.seal
DEV = counts.BASE / "e1_development/secants"
OUT = counts.BASE / "e1_second"
CACHE = history.home / "cache/second-panel"
METHODS = ("direct", *("content_"+k for k in content.net.METHODS), *("value_"+k for k in value.run.METHODS))
NAMES = tuple(view+"_"+k for view in content.VIEWS for k in METHODS)
MAIN = ("raw_content_ring", "local_value_ring")


class Dialogue(NamedTuple):
    """Inputs for surviving rows only. No physical information or episode ID."""
    first: DirectPlan
    second: DirectPlan
    scale: np.ndarray
    pixels: np.ndarray  # [B,3,224,224,3], start, goal, unmodified recent RGB


class Entry(NamedTuple):
    key: str
    draw: int
    starts: list
    slots: np.ndarray
    first: np.ndarray
    views: list[Dialogue]
    stamps: list[str]
    baselines: list[dict]


def paths(args) -> tuple[Path, Path]:
    root = CACHE/f"pilot{args.pilot}" if args.pilot else OUT
    cache = root/"cache" if args.pilot else CACHE/"formal"
    return root/args.backend, cache/args.backend


def parents(args) -> tuple:
    opts = argparse.Namespace(task=args.task, nvidia=False, pilot=0)
    # Even on NVIDIA, use the original per-task value weights trained on Mesa.
    model_dir, fitted = value.run.roots(opts)
    report = signed(model_dir/"fit.json")
    cfg = read(model_dir/"design.json")
    gate = {}
    for name, folder in (("returns", model_dir), ("content_update", content.roots(opts)[0])):
        upstream = signed(DEV/(name+".json"))
        check(upstream["advance"] is True and upstream["receipts"][args.task] == sha(folder/"outcomes.json"),
              "Development selection is unconfirmed")
        result = signed(folder/"outcomes.json")
        setup = read(folder/"design.json")
        plan = signed(folder/"choices.json")
        check(result["choices"]==sha(folder/"choices.json")
              and setup["task"]==args.task and setup["pilot"]==0
              and all(sha(ROOT/k)==v for k,v in setup["code"].items()), "Changed development rule")
        if name=="content_update":
            check(plan["design"]==sha(folder/"design.json")
                  and setup["names"]==list(content.NAMES), "Content method changed")
        gate[name] = sha(DEV/(name+".json"))
    check(report["design"] == sha(model_dir/"design.json")
          and cfg["parents"]["inputs"]==sha(DEV/args.task/"inputs/design.json")
          and cfg["methods"]==list(value.run.METHODS)
          and sha(model_dir/"fit.json") == signed(model_dir/"choices.json")["fit"],
          "Release readout was changed")
    gate.update(fit=sha(model_dir/"fit.json"), design=report["design"])
    return gate, fitted, report


def source_root(args) -> tuple[Path, Path]:
    if args.pilot:
        p = study.CACHE / "pilot1" / args.backend / args.task
        return p, p/"cache"
    return study.OUT/args.backend, study.CACHE/"formal"/args.backend


def grid(args) -> list:
    if args.pilot:
        check((args.task, args.backend) in (("pusht","mesa"), ("reacher","nvidia")),
              "Only registered wiring rows")
        return [(0, native.DATA[args.task][1])]
    check(args.task in TASKS and (args.task=="reacher" or args.backend=="mesa"), "Unknown panel")
    return list(product(counts.WEIGHTS, counts.DRAWS))


def design(args) -> dict:
    task = args.task
    gate, _, report = parents(args)
    dev = DEV/task/"inputs/design.json"
    origins = read(dev)["origins"]
    development = {e for e, _ in origins}
    check(len(development)==len(origins)==1920, "Development pool changed")
    folder, _ = source_root(args)
    if args.pilot:
        refs = {f"branch{j}":sha(folder/f"branch{j}-{task}.json") for j in (1,2)}
        episodes = {e for e,_ in native.starts(task,0,args.backend=="nvidia")[0]["starts"]}
    else:
        _, refs, _, _, groups = counts.inputs("temporal_world",args.backend)
        refs = dict(refs, task=sha(folder/f"audit-{task}.json"))
        episodes = {e for block in groups[task].values() for e,_ in block["starts"]}
        check(not episodes.intersection(development), "Training or validation source reached public grid")
    code = (Path(__file__), Path(value.__file__), Path(content.__file__), Path(content.net.__file__),
            Path(content.camera.__file__), Path(content.plan.__file__), Path(value.run.__file__),
            Path(value.run.net.__file__), Path(value.run.net.nominal.__file__), Path(history.__file__),
            Path(temporal.__file__), Path(temporal.replay.__file__), Path(physics.__file__),
            Path(physics.cube.__file__), Path(fit.__file__), Path(study.__file__), Path(counts.__file__),
            Path(native.__file__), Path(study.fork.__file__), ROOT/"mqr/jepa/frame_controller.py",
            ROOT/"mqr/jepa/temporal_trust.py", ROOT/"mqr/jepa/zero_fusion.py",
            ROOT/"mqr/jepa/orthogonal_innovation.py", ROOT/"analysis/mqr_jepa_return_memory.py",
            ROOT/"analysis/mqr_jepa_content_update.py", ROOT/"analysis/mqr_jepa_directional_memory.py",
            ROOT/"analysis/mqr_jepa_second_panel.py", ROOT/"analysis/mqr_jepa_second_panel_protocol.md",
            ROOT/"analysis/mqr_jepa_secant_physics.py", ROOT/"analysis/mqr_jepa_marker_panel.py",
            ROOT/"test_mqr_jepa_second_panel.py")
    return dict(task=task, backend=args.backend, pilot=args.pilot, names=list(NAMES), main=list(MAIN),
                cells=[study.kernel.name(task,w,d) for w,d in grid(args)], references=refs,
                episodes=len(episodes), development=sha(dev), gate=gate, fallback=report["fallback"],
                code={str(p.relative_to(ROOT)):sha(p) for p in code}, runtime=study.kernel.panel.environment())


def convert(seen: np.ndarray, action: np.ndarray, past: np.ndarray) -> DirectPlan:
    """Detach archived inputs before making them accessible to the policy."""
    plan = DirectPlan(seen[:,0].copy(), seen[:,1].copy(), seen[:,2:].copy(), action.copy(), past.copy())
    plan.validate(len(seen), past.shape[-1])
    return plan


def load(args, archive, weight: int, draw: int) -> Entry:
    """Verify prior Direct and photometry, then isolate the two visible plan pairs."""
    task = args.task
    folder, cache = source_root(args)
    key = study.kernel.name(task,weight,draw)
    signature = "" if args.pilot else counts.SIGNATURES["temporal_world",args.backend]
    cfg = {"backend":args.backend} if args.pilot else read(folder/"design.json")["design"]
    base,identity,scale,seen,blocks = study.references(cfg,task,weight,draw,archive,bool(args.pilot))
    stages = [history.archived(folder, f"branch{j}", task, key, signature)["stages"] for j in (1,2)]
    def group(name):
        return temporal.load_group(cache/key,name,*stages,task)
    _, initial = group("first")
    log, raw = group("direct")
    camera, secondary = group("sensor_direct")
    first, direct = initial["direct"], raw["direct"]
    active = log["slots"]
    slots = np.asarray(active, np.int64)
    check(active==camera["slots"]==np.flatnonzero(~first["hits"]).tolist()
          and np.array_equal(first["actions"],blocks)
          and np.array_equal(first["stops"],np.minimum(25,direct["stops"])), "Different origin")
    study.fork.check_direct(base,identity["trace"]["identity_latents"][-1],active,raw["live"],log,direct)
    commands = study.fork.inverse_transform(blocks,scale)
    starts = base["starts"]
    f = study.fork.view(task, archive, starts)
    views, stamps = [], []
    local = raw if camera["reused"] else secondary
    check(camera["reused"]==bool(not secondary), "Missing or spurious local solve")
    alternative = local["direct" if camera["reused"] else "local_direct"]
    if len(active):
        rgb, goal, prior = content.src.visible(f,starts,len(scale[0]))
        check(np.array_equal(temporal.replay.history(f,starts,len(scale[0])),prior)
              and np.array_equal(temporal.replay.images(f,starts,0),rgb)
              and np.array_equal(temporal.replay.images(f,starts,25),goal), "Changed capture")
        live = raw["live"]
        corrected,keep = temporal.local(rgb[slots], live["rgb"])
        check(keep==camera["keep"] and np.array_equal(corrected,local["live"]["rgb"])
              and camera["reused"]==np.array_equal(live["rgb"],corrected)
              and np.array_equal(live["target"],goal[slots])
              and np.array_equal(live["history"],commands[slots,20:]), "Incorrect local camera or history")
        past = value.run.standard(prior,scale)
        check(digest(past.reshape(100,1,-1))==base["trace"]["solver_calls"][0]["inputs"]["action"],
              "Changed past commands")
        for obj, row in ((raw,direct),(local,alternative)):
            current = obj["live"]
            check(np.array_equal(current["nominal"],row["actions"]), "Non-Direct proposal supplied")
            head = convert(seen[slots],blocks[slots],prior[slots])
            tail = convert(current["seen"],current["nominal"],live["history"])
            inputs = np.stack((rgb[slots],goal[slots],live["rgb"]),1)
            views.append(Dialogue(head,tail,scale.copy(),inputs))
            stamps.append(digest(current["rgb"]))
    else:
        check(not raw["live"] and camera["reused"],"Revived terminated slots")
    if not args.pilot:
        cell = signed(folder/f"audit-{task}.json")["cells"][key]
        check(starts==cell["starts"],"Moved public starts")
        for name, row in (("direct",direct), ("local_direct",alternative)):
            reference = cell["summary"][name]
            check(reference["hits"]==row["hits"].tolist() and reference["stops"]==row["stops"].tolist()
                  and reference["delivered"]==digest(row["sent"]), "Baseline differs from cleared result")
    return Entry(key,draw,starts,slots,commands,views,stamps,[direct,alternative])


def content_inputs(data: Dialogue) -> content.Inputs:
    a,b = data.first, data.second
    return content.Inputs(*(np.stack((getattr(a,k),getattr(b,k)),1)
                            for k in ("start","goal","path","blocks")), data.pixels)


@torch.inference_mode()
def choose(data: Dialogue, local: bool, observed: str, actors: dict, fallback: bool) -> dict:
    """A hard boundary. Measurements after step 25 are not arguments."""
    v = content_inputs(data)
    codes, requests = content.arrays(v,local,observed)
    check(np.array_equal(requests,alternatives(data.second.blocks)), "Candidate formula changed")
    result = content.record(v,codes,requests,"cuda:0")
    support = data.first.features(data.scale, data.first.blocks[:,None])
    query = data.second.features(data.scale, requests)
    error = value.run.net.evidence(*(value.run.cpu(z) for z in (
        data.first.path[:,-1], data.second.start, data.second.goal, data.second.path)))
    block = value.run.Block(*support,*query,support.base,error,torch.ones(len(codes),dtype=torch.bool))
    fitted = value.decisions(block,actors,fallback)
    choices = np.column_stack((fitted["actions"][:,:1], result["choice"], fitted["actions"][:,1:]))
    check(choices.shape==(len(codes),len(METHODS)) and choices.dtype==np.int64
          and np.all((choices>=0)&(choices<5)), "Unknown decision")
    return dict(**result, codes=codes, requests=requests, choices=choices,
                probability=fitted["probabilities"], utility=fitted["scores"])


def chosen(view: dict, scale: np.ndarray) -> np.ndarray:
    """De-standardize in the same two FP32 operations as E1."""
    n = len(view["choices"])
    blocks = view["requests"][np.arange(n)[:,None],view["choices"]]
    actions = study.fork.inverse_transform(blocks.reshape(n*len(METHODS),5,-1),scale)
    return actions.reshape(n,len(METHODS),25,-1)


def entries(args):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(history.home/"datasets"/(TASKS[args.task]+".h5"),"r",swmr=True) as f:
        for weight,draw in grid(args):
            yield f,load(args,f,weight,draw)


def commit(args, spec: dict) -> dict:
    _, cache = paths(args)
    _, fitted, report = parents(args)
    actors = value.models(fitted,report,5 if args.task=="cube" else 2)
    gpu = fit.bind()
    check(spec["runtime"]["gpu"]==gpu,"Wrong physical GPU")
    book = {}
    for _, item in entries(args):
        arrays = dict(slots=item.slots, first=item.first)
        outputs = []
        for j,data in enumerate(item.views):
            view = choose(data, bool(j), item.stamps[j], actors, report["fallback"])
            arrays.update({content.VIEWS[j]+"_"+k:x for k,x in view.items()})
            outputs.append(chosen(view,data.scale))
        if outputs:
            arrays["commands"] = np.concatenate(outputs,axis=1)
        book[item.key] = fit.retain(cache/"choices"/(item.key+".npz"),arrays,args.verify)
        print("Submitted paired suffixes",item.key,flush=True)
    return book


def owners(commands: np.ndarray) -> np.ndarray:
    """Within one source slot, coalesce only byte-identical 25-step suffixes."""
    check(commands.ndim==3 and commands.shape[1:] in ((25,2),(25,5))
          and commands.dtype==np.float32 and np.isfinite(commands).all(), "Malformed suffix")
    seen = {}
    return np.asarray([seen.setdefault(x.tobytes(),j) for j,x in enumerate(commands)], np.int16)


def trajectory(env, task: str, pair: tuple, draw: int, slot: int, commands: np.ndarray) -> dict:
    native.reset(env,task,pair,draw,slot)
    points, controls, internal = [], [], []
    for u in commands:
        if task=="reacher":
            time = float(env.env.physics.data.time)
        obs, _, hit, cutoff, _ = env.step(u.copy())
        check(not cutoff, "Unanticipated truncation")
        points.append(native.coordinates(env,task,obs))
        controls.append(physics.effective(env,task,u)[1])
        internal.append(round((env.env.physics.data.time-time)/env.env.control_timestep())
                        if task=="reacher" else 1)
        if hit:
            break
    stop = len(points)
    check(hit or stop==50, "Stopped before the budget without success")
    return dict(stop=np.int16(stop), hit=np.bool_(hit), inner=np.pad(np.asarray(internal,np.int8),(0,50-stop)),
                position=np.pad(np.asarray(points,float),((0,50-stop),(0,0))),
                applied=np.pad(np.asarray(controls,float),((0,50-stop),(0,0))))


def execute(env, f, task: str, item: Entry, arrays: dict) -> dict:
    check(np.array_equal(item.slots,arrays["slots"]) and np.array_equal(item.first,arrays["first"]),
          "Changed dispatched prefix")
    result, mapping, active = [], [], item.slots.tolist()
    for i,source in enumerate(item.starts):
        pair = native.initial(task,f,source)
        suffix = arrays["commands"][active.index(i)] if i in active else None
        leader = owners(suffix) if i in active else np.zeros(len(NAMES),np.int16)
        indices = {}
        for j,k in enumerate(leader):
            if k==j:
                u = item.first[i] if suffix is None else np.vstack((item.first[i],suffix[j]))
                row = trajectory(env,task,pair,item.draw,i,u)
                check((row["stop"]>25)==(i in active), "Lost first hit")
                indices[j] = len(result)
                result.append(row)
        mapping.append([indices[k] for k in leader])
    return dict(lookup=np.array(mapping,np.int32), **{k:np.stack([r[k] for r in result]) for k in result[0]})


def parent(args, step: str) -> tuple:
    folder, _ = paths(args)
    record = folder/(step+"-"+args.task+".json")
    report = signed(record)
    check(report["design"]==sha(folder/("design-"+args.task+".json")), "Changed lock")
    return report["cells"],sha(record)


def replay(args, ledger: dict) -> dict:
    _, cache = paths(args)
    results = {}
    with native.simulator(args.task) as env, (physics.paired(env) if args.task=="cube" else nullcontext()):
        for f,item in entries(args):
            x = fit.retrieve(cache/"choices"/(item.key+".npz"),ledger[item.key])
            rows = execute(env,f,args.task,item,x)
            results[item.key] = fit.retain(cache/"execution"/(item.key+".npz"),rows,args.verify)
            print("Replayed committed suffixes",item.key,flush=True)
    return results


def options(audit: bool):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("audit","controls","aggregate") if audit else ("choices","execution"))
    parser.add_argument("--task",choices=(*TASKS,"all"),required=True)
    parser.add_argument("--backend",choices=("nvidia","mesa"),default="mesa")
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--pilot",type=int,default=0)
    return parser.parse_args()


def pipeline(args, audit=None) -> None:
    check(args.pilot>=0 and args.task in TASKS,"Invalid evaluation")
    folder, _ = paths(args)
    spec = design(args)
    path = folder/("design-"+args.task+".json")
    if args.phase=="choices" and not args.verify:
        seal(path,spec,False)
    check(read(path)==spec,"Changed matched replay")
    refs = {}
    if args.phase=="choices":
        cells = commit(args,spec)
    else:
        choices,refs["choices"] = parent(args,"choices")
        if args.phase=="audit":
            cells = audit(args,choices)
        else:
            _,refs["audit"] = parent(args,"audit")
            check(signed(folder/("audit-"+args.task+".json"))["inputs"]=={"choices":refs["choices"]}, "Mismatched choices")
            if args.phase=="execution":
                cells = replay(args,choices)
            else:
                execution,refs["execution"] = parent(args,"execution")
                check(signed(folder/("execution-"+args.task+".json"))["inputs"]==
                      {k:refs[k] for k in ("choices","audit")}, "Wrong decision audit")
                cells = audit(args,choices,execution)
    check(spec==design(args) and sorted(cells)==sorted(spec["cells"]), "Incomplete or changed task")
    seal(folder/(args.phase+"-"+args.task+".json"),dict(design=sha(path),inputs=refs,cells=cells),args.verify)
    print("Verified paired second plans",args.phase,args.task,len(cells),flush=True)


if __name__=="__main__":
    pipeline(options(False))
