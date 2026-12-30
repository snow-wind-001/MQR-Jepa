"""Load the paper E5 runtime in a fresh process and pin its external causal adapter."""
from __future__ import annotations

from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
REF = (ROOT/"UsedCode/JEPA/INTACT-JEPA").resolve()
PAPER = REF/"paper_runtime"
HOME = ROOT/".external/jepa-study"
ASSETS = HOME/"e5"
MANIFEST = REF/"checkpoints/PAPER_E5_MATRIX_MANIFEST.json"
RUNTIME_MODULES = ("sitecustomize","jepa","module","utils","eval","prior_only_solver")
CONTROL = dict(INVERSE_DIRECT_TARGET_MODE="query", INVERSE_QUERY_CONDITION_SOURCE="goal",
               INVERSE_QUERY_BYPASS_PREDICTOR="0", INVERSE_QUERY_BETA_MODE="off",
               INVERSE_QUERY_GAMMA="1.0", INVERSE_QUERY_SCALE="1.0")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    result = sha256()
    with path.open("rb") as handle:
        for part in iter(lambda:handle.read(1024*1024), b""):
            result.update(part)
    return result.hexdigest()


def fingerprint() -> dict:
    """Bind all imports and the exact upstream file set listed by the release."""
    listed = {f:d for d,f in (line.split() for line in (PAPER/"RUNTIME_SHA256SUMS").read_text().splitlines())}
    check = {k:sha(PAPER/k) for k in listed}
    require(len(listed)==5 and check==listed, "Changed E5 runtime")
    return dict(hashes=check, utils=sha(PAPER/"utils.py"), history=sha(REF/"history_policy.py"),
                manifest=sha(MANIFEST), options=CONTROL)


def start() -> SimpleNamespace:
    """Load E5 before importing any E1 helpers. Never mix the actor definitions."""
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
            and torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled()
            and torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
            and torch.backends.cuda.math_sdp_enabled()
            and not torch.backends.cuda.mem_efficient_sdp_enabled()
            and not torch.backends.cuda.flash_sdp_enabled()
            and not getattr(torch.backends.cuda,"cudnn_sdp_enabled",lambda:False)()
            and all(os.environ.get(k)==v for k,v in CONTROL.items()), "Use the E5 process defaults")
    fingerprint()
    modules = {}
    for name in RUNTIME_MODULES:
        obj = importlib.import_module(name)
        require(Path(obj.__file__).resolve()==PAPER/(name+".py"), "Mixed runtime "+name)
        modules[name] = obj
    name = "_e5_causal_history"
    spec = importlib.util.spec_from_file_location(name,REF/"history_policy.py")
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return SimpleNamespace(**modules,history=obj)


def device() -> str:
    """Fail closed when a logical cuda:0 does not identify physical GPU 0."""
    uuid = subprocess.check_output(
        ["nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    require(uuid.startswith("GPU-") and os.environ.get("CUDA_VISIBLE_DEVICES")==uuid
            and os.environ.get("CUDA_DEVICE_ORDER")=="PCI_BUS_ID", "Bind physical GPU 0 before Python")
    require(torch.cuda.device_count()==1, "Expected one CUDA device")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.18,0)
    return uuid


def shard(task: str, weight: int) -> dict:
    """Verify the exact local E5 shared-encoder checkpoint, including the Hydra config."""
    table = json.loads(MANIFEST.read_text())
    require(table["release"]["revision"]=="paper-e5-goal-v1" and table["protocol"]["epoch"]==5,
            "Unexpected E5 version")
    cell, = [v for v in table["cells"] if v["id"]=="goal_intact"]
    entry, = [s for s in cell["training_seeds"] if s["seed"]==weight]
    data, = [item for item in entry["shards"] if item["task"]==task]
    file = ASSETS/data["path"]
    cfg = file.with_name("config.json")
    require(file==ASSETS/"checkpoints"/f"recovery_delta_full_{task}_s{weight}/weights_epoch_5.pt"
            and file.stat().st_size==data["bytes"] and sha(file)==data["sha256"]
            and sha(cfg)==data["config_sha256"],"Invalid weight or configuration")
    config = json.loads(cfg.read_text())
    require(config["inverse_actor"]["feature_layout"]=="delta_condition_product"
            and config["predictor"]["num_frames"]==3 and config["actor_warmstart"],
            "Wrong E5 grammar or context")
    sidecar = file.with_name("multitask_metadata_epoch_5.json")
    meta = json.loads(sidecar.read_text())
    require(meta["epoch"]==5 and meta["seed"]==weight and meta["task"]==task and meta["shared_encoder"]
            and meta["actor_input"]["condition_source"]=="goal"
            and meta["shared_state_sha256"]==entry["shared_state_sha256"], "Mismatched E5 metadata")
    return dict(**data,shared=entry["shared_state_sha256"], metadata=sha(sidecar))


def shared_digests(task: str, weight: int) -> dict:
    """Verify actual encoder and projector state, including batch-normalization buffers."""
    path = ASSETS/shard(task,weight)["path"]
    state = torch.load(path, weights_only=True, map_location="cpu")
    result = {}
    for prefix in ("encoder.","projector."):
        hashes = {}
        for name in sorted(k for k in state if k.startswith(prefix)):
            v = state[name].contiguous().numpy()
            value = sha256(str((name,v.shape,v.dtype.str)).encode()+v.tobytes()).hexdigest()
            hashes[name] = value
        require(hashes, "Missing shared state")
        result[prefix[:-1]] = sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    return result


def model(runtime, task: str, weight: int):
    """Call the public loader for a manifest-checked local path only."""
    device()
    file = ASSETS/shard(task, weight)["path"]
    net = runtime.eval.swm.wm.utils.load_pretrained(str(file),cache_dir=str(ASSETS))
    require(type(net) is runtime.jepa.JEPA and type(net.inverse_actor) is runtime.module.InverseTransitionActor
            and net.get_action_dim()==(25 if task=="cube" else 10) and not net.predict_residual,
            "Incorrect architecture")
    net.set_actor_warmstart(True)
    net.interpolate_pos_encoding = True
    return net.eval().requires_grad_(False).to("cuda:0")
