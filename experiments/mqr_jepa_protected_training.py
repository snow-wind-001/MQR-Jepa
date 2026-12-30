"""Train the original INTACT predictor and actor from a controlled input representation."""
from __future__ import annotations

from dataclasses import asdict
import gc
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_protected_content as proof
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_spatial_training as baseline
from mqr.jepa import protected_rgb as protected

old, rgb, sha = baseline.old, baseline.inputs, baseline.sha
storage, inputs, clips = baseline.storage, old.inputs, old.clips
DEVICE, SNAPSHOTS = old.DEVICE, old.SNAPSHOTS
PRIMARY, RECIPES = protected.PRIMARY, protected.RECIPES
OUT, CACHE = proof.OUT/"training", inputs.CACHE/"protected"/"training"
CERTIFICATE = proof.OUT/"certificate.json"


def design(gpu: str) -> dict:
    record = rgb.verified(CERTIFICATE)
    check(record["config"]==proof.design() and record["config"]["rho"]==protected.RHO
          and record["features"]["rows"]==4096*8,"Unknown input certificate")
    files = (Path(__file__),Path(proof.__file__),Path(protected.__file__),Path(baseline.__file__),Path(rgb.__file__),
             ROOT/"analysis/mqr_jepa_observer_reference.py",
             ROOT/"mqr/jepa/spatial_training.py",ROOT/"mqr/jepa/protected_content.py",
             ROOT/"analysis/mqr_jepa_protected_rgb_protocol.md",ROOT/"analysis/mqr_jepa_protected_training.py",
             ROOT/"test_mqr_jepa_protected_rgb.py",ROOT/"analysis/mqr_jepa_motion_training.py",
             ROOT/"analysis/mqr_jepa_motion_reference.py")
    return dict(gpu=gpu,torch=str(torch.__version__),source=sha(CERTIFICATE),
                code={**old.design(gpu)["code"],**{str(p.relative_to(ROOT)):sha(p) for p in files}},
                methods={k:asdict(v) for k,v in RECIPES.items()},primary=PRIMARY,weights=list(TRAIN),
                lr=.0005,image_lr=.01,decay=.001,clip=1.,initial=0,updates=128,batch=32,
                checkpoints=list(SNAPSHOTS),rho=protected.RHO,history=3)


def samples(gpu: str) -> dict:
    """Only C, already issued commands, and outgoing commands from the fit partition."""
    plan,raw = rgb.registered(gpu)
    meta = read(inputs.OUT/"references.json")
    coeff = storage.retrieve(inputs.CACHE/"references.npz",meta["arrays"])
    check(plan["windows"][:4096]==meta["training"] and coeff["target"].shape==(4096,8,192) and
          digest(coeff["target"])==rgb.verified(CERTIFICATE)["features"]["target"],"Wrong image cache")
    for k in ("previous","command"):
        values = [clips.load(clips.CACHE/k/(label+".npy"),raw["samples"][label][k])
                  for label,_ in clips.batches() if label.startswith("fit-")]
        coeff[k] = np.concatenate(values)
        check(coeff[k].shape==(4096,8,10) and coeff[k].dtype==np.float32
              and inputs.signature(coeff[k])==meta["inputs"][k],"Incorrect command inputs")
    check(np.array_equal(coeff["command"][:,:-1],coeff["previous"][:,1:]),"Unaligned previous commands")
    return coeff


def build(w: int, name: str, data: dict, device: str) -> tuple:
    """Create the same initial JEPA parameters, removing the ViT before moving to the training device."""
    import stable_pretraining as spt
    spec = RECIPES[name]
    label = "intact" if spec.memory=="frozen" else "content_"+spec.memory
    model,net,cfg = old.build(w,label,"cpu")
    stats = spt.data.dataset_stats.ImageNet
    encoder = protected.CosineEncoder(data["center"],data["denominator"],stats["mean"],stats["std"])
    protected.configure(model,spec,encoder)
    check(net.kind==spec.memory and not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm)
          for m in model.modules()),"Unexpected controller")
    return model.to(device), net.to(device), cfg


def optimizer(model, net):
    head = [p for p in model.projector.parameters() if p.requires_grad]
    rest = [p for k,p in model.named_parameters() if not k.startswith("projector.")]+list(net.parameters())
    check(all(p.requires_grad for p in rest),"Frozen world predictor or actor")
    return torch.optim.AdamW([dict(params=rest,lr=.0005),dict(params=head,lr=.01)],
                             weight_decay=.001,foreach=False,fused=False)


def batch(data: dict, index: torch.Tensor) -> tuple:
    return tuple(torch.from_numpy(data[k][index.numpy()]).to(DEVICE) for k in ("target","command","previous"))


def objective(modules: tuple, reg, h: torch.Tensor, u: torch.Tensor, previous: torch.Tensor) -> tuple:
    """Use the existing displacement objective without a target-image anchor loss."""
    return baseline.heads(modules,reg,"spatial_free",h,u,previous,h)


def signatures(outputs: dict) -> dict:
    return {k:digest(v.detach().float().cpu().numpy()) for k,v in outputs.items()}


def common_gradients(model: torch.nn.Module) -> dict:
    """First update before clipping. Added paths can alter the total clipping coefficient."""
    values = {}
    for k,p in model.named_parameters():
        if not k.startswith("projector."):
            values[k] = None if p.grad is None else digest(p.grad.detach().cpu().numpy()+0.)
    return values


def paired_start(entry: dict, reference: dict) -> None:
    """A zero output map alone cannot establish equality of predictor or actor parameters."""
    world, memory = entry["initial"]
    shared = {k:v for k,v in world.items() if not k.startswith("projector.")}
    keys = {"action_encoder","predictor","pred_proj","intent_actor"}
    check({k.split(".")[0] for k in shared}==keys|{"encoder"} and
          shared==reference.setdefault("world",shared),"Different initial JEPA or image parameters")
    step = entry["history"][0]
    grads = step["common"]
    check({k.split(".")[0] for k in grads}==keys and
          grads==reference.setdefault("grads",grads) and
          step["outputs"]==reference.setdefault("outputs",step["outputs"]) and
          step["stats"]==reference.setdefault("stats",step["stats"]),
          "Different outputs, losses or shared pre-clip gradients")
    spec = RECIPES[entry["name"]]
    if spec.memory=="frozen":
        check(not memory and entry["trainable"][1]==0,"Unexpected memory parameters")
    else:
        trainable = {k:v for k,v in memory.items() if k!="recurrent.initial"}
        h = np.zeros(32,dtype=np.float32)
        if spec.memory!="gru":
            h[::2] = np.sqrt(2.)
        check(entry["trainable"][1]==31264 and len(trainable)==7 and
              trainable==reference.setdefault("memory",trainable) and memory["recurrent.initial"]==digest(h),
              "Different initial memory or parameter count")


def gradients(model,net) -> dict:
    groups = dict(projection=model.projector,action=model.action_encoder,prediction=model.predictor,
                  output=model.pred_proj,actor=model.intent_actor,memory=net)
    result = {}
    for k,module in groups.items():
        rows = {name:p.grad.detach().norm() for name,p in module.named_parameters() if p.grad is not None}
        if not rows:
            result[k] = {}
            continue
        lengths = torch.stack(list(rows.values()))
        result[k] = (dict(zip(rows,lengths.tolist(),strict=True)) if k in ("projection","memory")
                     else dict(total=float(lengths.norm())))
    return result


def state(model,net) -> dict:
    return {str(i)+"."+k:v for i,m in enumerate((model,net)) for k,v in storage.state(m).items()}


def location(w: int,name: str) -> Path:
    return CACHE/f"s{w}-{name}.npz"


@torch.no_grad()
def snapshot(model, h: torch.Tensor) -> dict:
    z = model.projector(h)
    return dict(parameters={k:v.tolist() for k,v in storage.state(model.projector).items()},
                bound=protected.bound_at_snapshot(model.projector),z=signatures({"z":z})["z"],
                displacement=float(torch.linalg.vector_norm(z-h)/torch.linalg.vector_norm(h)))


def fit_one(w: int, name: str, data: dict, verify: bool, pilot: bool, modules=None) -> dict:
    check(modules is None or pilot,"No weight reuse in formal training")
    modules = build(w,name,data,DEVICE) if modules is None else modules
    model,net,_ = modules
    check(next(model.parameters()).device==torch.device("cuda:0"),"Fit requires physical GPU 0")
    reg = old.regularizer().to(DEVICE).output_regularizer
    update = optimizer(model,net)
    monitor = torch.from_numpy(data["target"][:32]).to(DEVICE)
    history,frames = [],{"0":snapshot(model,monitor)}
    initial = [storage.hashes(m) for m in (model,net)]
    for step,idx in enumerate(old.order(w)[:2 if pilot else 128]):
        h,u,previous = batch(data,idx)
        seed = 93001+1024*w+step
        update.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        loss,outputs,stats = objective(modules,reg,h,u,previous)
        if step==0:
            check(torch.equal(outputs["z"],h) and torch.equal(outputs["adjacent"],h[:,:-1]) and
                  torch.equal(outputs["roll"],h[:,:1].expand(-1,5,-1)),"Nonneutral initialization")
        loss.backward()
        grad = gradients(model,net)
        first = baseline.shared_hash(model,True) if not step else ""
        if not step:
            initial_grads = common_gradients(model)
            memory_grads = common_gradients(net)
        norm = torch.nn.utils.clip_grad_norm_([*model.parameters(),*net.parameters()],1.,foreach=False,
                                              error_if_nonfinite=True)
        log = dict(step=step,seed=seed,ids=digest(idx.numpy()),first=first,outputs=signatures(outputs),
                   stats={k:float(v.detach()) for k,v in stats.items()},norm=float(norm),gradients=grad)
        if not step:
            log.update(common=initial_grads,memory=memory_grads)
        check(np.isfinite(list(log["stats"].values())).all(),"Nonfinite objective")
        update.step()
        history.append(log)
        del loss,outputs,stats
        if step+1 in SNAPSHOTS or pilot:
            frames[str(step+1)] = snapshot(model,monitor)
            print("Checked protected projection",w,name,step+1,flush=True)
    weights = {} if pilot else storage.retain(location(w,name),state(model,net),verify)
    return dict(seed=w,name=name,initial=initial,weights=weights,history=history,snapshots=frames,
                trainable=[sum(p.numel() for p in m.parameters() if p.requires_grad) for m in (model,net)])


def restore(w: int,name: str,data: dict,book: dict,device: str=DEVICE) -> tuple:
    path = OUT/f"s{w}-{name}.json"
    check(w in TRAIN and name in RECIPES and sha(path)==book["receipts"][str(w)][name],"Changes in training")
    record = read(path)
    saved = storage.retrieve(location(w,name),record["weights"])
    modules = build(w,name,data,device)
    for i,m in enumerate(modules[:2]):
        key = str(i)+"."
        m.load_state_dict({k[len(key):]:torch.from_numpy(v) for k,v in saved.items() if k.startswith(key)})
        m.eval().requires_grad_(False)
    return modules


def run(args) -> None:
    gpu = old.bind()
    from sdpa_policy import sdpa_kernel_context

    spec = design(gpu)
    if not args.pilot:
        clips.save(OUT/"design.json",spec,args.verify)
    data = samples(gpu)
    results = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if args.pilot else TRAIN:
            shared = {}
            results[str(w)] = {}
            for name in RECIPES:
                path = OUT/f"s{w}-{name}.json"
                start = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                marker = OUT/("repeat" if args.verify else "first")/path.name
                if args.resume and not args.pilot and marker.exists():
                    check(read(marker)==dict(record=sha(path),design=sha(OUT/"design.json")),
                          "Resume would change the earlier fit")
                    entry = read(path)
                    storage.retrieve(location(w,name),entry["weights"])
                else:
                    entry = fit_one(w,name,data,args.verify,args.pilot)
                    if not args.pilot:
                        clips.save(path,entry,args.verify)
                        clips.save(marker,dict(record=sha(path),design=sha(OUT/"design.json")),False)
                paired_start(entry,shared)
                if not args.pilot:
                    results[str(w)][name] = sha(path)
                print("Completed protected training",w,name,len(entry["history"]),
                      torch.cuda.max_memory_reserved(),round(time.monotonic()-start,2),flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if not args.pilot:
        check(spec==design(gpu),"Changed training provenance")
        rgb.seal(OUT/"training.json",dict(design=sha(OUT/"design.json"),receipts=results),args.verify)
    print("Verified protected training",len(results),len(RECIPES),flush=True)


if __name__=="__main__":
    run(baseline.options())
