"""Materialize the frozen 16-example calibration set independently from control data."""
from __future__ import annotations

import argparse
import base64
from pathlib import Path
import sys
import zlib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_reacher_views as study
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from mqr.jepa import view_memory as memory


OUTPUT = study.DEV/"reacher_calibration.json"


def decode(blob: dict) -> np.ndarray:
    buf = zlib.decompress(base64.b64decode(blob["zlib_base64"], validate=True))
    a = np.frombuffer(buf, dtype=blob["dtype"]).reshape(blob["shape"])
    check(np.isfinite(a).all() and digest(a) == blob["sha256"], "Invalid saved calibration array")
    return a


def get(seed: int, view: str) -> np.ndarray | memory.ViewMap:
    """Only use the predetermined development support and matching released encoder."""
    data = read(OUTPUT)
    check(data["parent"] == e1.sha256_file(study.OUTPUT)
          and data["code"] == e1.sha256_file(Path(__file__)), "Changed camera calibration")
    if view == "spatial":
        return decode(data["offset"])
    ref, live = map(decode, data["encodings"][str(seed)])
    return memory.view_maps(ref, live)[view]


@torch.inference_mode()
def collect() -> dict:
    gpu = e1.bind_gpu()
    import eval as evaluator
    import stable_worldmodel as swm
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from sdpa_policy import sdpa_kernel_context

    home = e1.DEFAULT_HOME
    check(Path(evaluator.__file__).resolve() == e1.REFERENCE/"eval.py", "Unexpected evaluator")
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name="reacher", overrides=[f"cache_dir={home}", "eval.num_eval=16"])
    cfg.world.max_episode_steps = 100
    dataset = evaluator.get_dataset(cfg, cfg.eval.dataset_name)
    support, _, facts = study.split(np.asarray(dataset.lengths))
    original = read(study.OUTPUT)
    check(support == original["calibration"] and facts["support_clear_overlap"] == 0
          and original["dependencies"][Path(memory.__file__).name] == e1.sha256_file(Path(memory.__file__))
          and original["dependencies"][Path(study.__file__).name] == e1.sha256_file(Path(study.__file__)),
          "Different frozen support")
    setup = OmegaConf.to_container(cfg.eval.callables, resolve=True)
    a, b, _ = study.capture(cfg, dataset, support, setup)
    field = memory.bias_field(a, b)
    check(digest(field) == original["fields"]["spatial"]["sha256"], "Spatial field mismatch")
    preproc = swm.policy.BasePolicy(transform={"pixels": evaluator.img_transform(cfg)})
    encodings = {}
    for seed in e1.TRAINING_SEEDS:
        policy = e1.checkpoint(home, "reacher", seed)
        record = original["scores"][str(seed)]
        check(e1.sha256_file(home/"checkpoints"/policy) == record["weight"], "Different encoder")
        model = swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to("cuda")
        vectors = []
        for x in (a, b):
            inputs = preproc._prepare_info({"pixels": x[:, None]})["pixels"].to("cuda")
            with sdpa_kernel_context("math"):
                vectors.append(model.encode({"pixels": inputs})["emb"][:, -1].cpu().numpy())
        check(study.render.retrieval(*vectors)["per_slot_mse"] == record["calibration"]["gap"]["mse_by_source"],
              "Changed calibration vectors")
        encodings[str(seed)] = [e1.packed_array(z) for z in vectors]
        del model
    return dict(code=e1.sha256_file(Path(__file__)), gpu=gpu, starts=support, parent=e1.sha256_file(study.OUTPUT),
                images=[e1.packed_array(z) for z in (a, b)], offset=e1.packed_array(field), encodings=encodings)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = collect()
    if OUTPUT.exists() or args.verify:
        check(read(OUTPUT) == data, "Different camera calibration")
    else:
        e1.write_json(OUTPUT, data)
    print("Reconstructed", len(data["starts"]), "pairs for", list(data["encodings"]))


if __name__ == "__main__":
    main()
