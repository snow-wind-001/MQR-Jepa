"""Compare Reacher camera backends on identical archived poses, one GL context at a time."""
from __future__ import annotations

import argparse
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_reacher_views as study
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments.mqr_jepa_intact_eval import bind_gpu, sha256_file, write_json

PROTOCOL = ROOT/"analysis/mqr_jepa_reacher_backend_protocol.md"
BACKENDS = ("mesa", "nvidia")


def nvidia_card() -> dict:
    """Verify the EGL index by DRM device and PCI bus, independently of CUDA numbering."""
    lib = ct.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.restype = ct.c_void_p
    get = ct.CFUNCTYPE(ct.c_uint, ct.c_int, ct.POINTER(ct.c_void_p),
                       ct.POINTER(ct.c_int))(lib.eglGetProcAddress(b"eglQueryDevicesEXT"))
    query = ct.CFUNCTYPE(ct.c_char_p, ct.c_void_p, ct.c_int)(lib.eglGetProcAddress(b"eglQueryDeviceStringEXT"))
    devices = (ct.c_void_p * 32)()
    count = ct.c_int()
    index = int(os.environ["MUJOCO_EGL_DEVICE_ID"])
    check(get(len(devices), devices, ct.byref(count)) and 0 <= index < count.value, "Missing EGL index")
    node = query(devices[index], 0x3233)  # EGL_DRM_DEVICE_FILE_EXT
    check(node is not None, "No physical DRM device")
    name = Path(node.decode()).name
    bus = Path("/sys/class/drm", name, "device").resolve(strict=True).name
    expected = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=pci.bus_id", "--format=csv,noheader"], text=True).strip()
    check(expected.lower().endswith(bus) and bus.count(":") == 2, "EGL device is not physical GPU 0")
    return dict(drm=name, bus=bus)


def graphics(env, backend: str) -> dict:
    """Query the current dm_control drawing context, not a separate GL test surface."""
    from OpenGL import GL

    with env.env.physics.contexts.gl.make_current() as ctx:
        info = {key: ctx.call(GL.glGetString, getattr(GL, "GL_"+key)).decode()
                for key in ("VENDOR", "RENDERER", "VERSION")}
    if backend == "mesa":
        check("llvmpipe" in info["RENDERER"].lower(), "Expected software rasterization")
    else:
        check(backend == "nvidia" and "NVIDIA" in info["VENDOR"], "Expected NVIDIA renderer")
        info.update(nvidia_card())
    return dict(info, egl=int(os.environ["MUJOCO_EGL_DEVICE_ID"]))


def fingerprint(env) -> dict:
    """Bind physical, material and optical configuration separately from the driver."""
    model = env.env.physics.model
    keys = ("cam_pos", "cam_quat", "cam_fovy", "mat_rgba", "tex_data", "geom_rgba",
            "light_pos", "light_dir", "light_diffuse", "body_inertia", "body_mass",
            "dof_damping", "actuator_ctrlrange", "actuator_gear")
    return dict(camera=int(env.camera_id), shape=[224, 224, 3], samples=int(model.vis.quality.offsamples),
                timestep=float(model.opt.timestep), model={k: digest(getattr(model, k)) for k in keys})


def restore(env, file, pair: list, slot: int) -> int:
    """Replay the archive's original state and goal without rendering or acting."""
    ep, step = pair
    i = int(file["ep_offset"][ep])+step
    env.reset(seed=slot)
    env.set_state(file["qpos"][i], file["qvel"][i])
    env.set_target_qpos(file["qpos"][i+25])
    for key in ("qpos", "qvel", "finger_pos"):
        check(np.array_equal(env.info[key], file[key][i]), "Wrong restored "+key)
    check(np.array_equal(env.env.task.target_qpos, file["qpos"][i+25]), "Wrong joint target")
    return i


def capture(backend: str) -> tuple:
    import h5py
    import hdf5plugin  # noqa: F401
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

    env = ReacherDMControlWrapper(task="qpos_match", seed=0)
    previous = None
    frames = []
    try:
        with h5py.File(study.HOME/"datasets/reacher.h5") as file:
            support, query, layout = study.split(file["ep_len"][:])
            for slot, item in enumerate(support+query):
                i = restore(env, file, item, slot)
                image = env.render()
                if previous is None:
                    previous = env.env.physics
                    gl = graphics(env, backend)
                    model = fingerprint(env)
                check(previous is env.env.physics and image.shape == (224, 224, 3),
                      "Changed simulation instance or image shape")
                frames.append((file["pixels"][i], image.copy(), file["pixels"][i+25]))
            check(model == fingerprint(env), "Model changed across episodes")
    finally:
        env.close()
    images = tuple(np.stack(x) for x in zip(*frames, strict=True))
    facts = dict(support=support, query=query, layout=layout, model=model)
    return tuple(x[:16] for x in images), tuple(x[16:] for x in images), facts, gl


def output(backend: str) -> Path:
    return study.DEV/f"reacher_backend_{backend}.json"


def collect(backend: str) -> dict:
    gpu = bind_gpu()
    if backend == "nvidia":
        nvidia_card()
    import eval as evaluator
    from hydra import compose, initialize_config_dir

    check(Path(evaluator.__file__).resolve() == study.REFERENCE/"eval.py", "Wrong evaluator")
    with initialize_config_dir(version_base=None, config_dir=str(study.REFERENCE/"config/eval")):
        cfg = compose(config_name="reacher", overrides=[f"cache_dir={study.HOME}", "eval.num_eval=16"])
    cal, test, facts, gl = capture(backend)
    old = read(study.OUTPUT)
    check(old["calibration"] == facts["support"] and old["held_out_starts"] == facts["query"]
          and facts["layout"] == old["sources"], "Different source sample")
    images, _, fields = study.corrections(cal, *test[:2])
    views = dict(local=test[1], spatial=images["spatial"], channel=images["channel"])
    pixels = {k: study.render.view_gap(test[0], x) for k, x in views.items()}
    calibration = study.render.view_gap(*cal[:2])
    paths = [Path(__file__), PROTOCOL, study.OUTPUT, Path(study.__file__), Path(study.render.__file__),
             Path(study.memory.__file__)]
    dependencies = {p.name: sha256_file(p) for p in paths}
    if backend == "mesa":
        check(calibration == read(study.SUPPORT)["pixels"] and fields == old["fields"] and
              all(gap == old["pixels"][k] for k, gap in pixels.items()),
              "Single-context Mesa images differ from SWM")
    else:
        ref = read(output("mesa"))
        check(ref["dependencies"] == dependencies and ref["facts"] == facts and ref["gpu"] == gpu
              and ref["pixels"]["local"]["reference_digest"] == pixels["local"]["reference_digest"],
              "Unmatched backend inputs")
    scores = {}
    for s in study.TRAINING_SEEDS:
        row = study.evaluate(cfg, evaluator, s, cal, test, {k: v for k, v in views.items() if k != "local"})
        original = old["scores"][str(s)]
        check(all(row[k] == original[k] for k in ("reference", "goal_mse", "weight")),
              "Different checkpoint or reference features")
        if backend == "mesa":
            check(all(v == original["methods"][k] for k, v in row["methods"].items()),
                  "Mesa encoder did not replicate original diagnostics")
        scores[str(s)] = row
    return dict(scope="reacher_view_backend_development", dependencies=dependencies, backend=backend, gpu=gpu,
                facts=facts, gl=gl, calibration=calibration, fields=fields, pixels=pixels, scores=scores)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=BACKENDS, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    path = output(args.backend)
    result = collect(args.backend)
    if args.verify or path.exists():
        check(read(path) == result, "Recomputed backend diagnostic changed")
    else:
        write_json(path, result)
    print(result["gl"], result["pixels"]["local"]["mae"], result["pixels"]["local"]["equal_frames"])
    for s, row in result["scores"].items():
        print(s, {k: (r["strict_top1"], round(r["relative_mse"], 6)) for k, r in row["methods"].items()})


if __name__ == "__main__":
    main()
