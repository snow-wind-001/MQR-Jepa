"""Optional scheduling for independent CPU-rendered Cube environments.

Keep the upstream pool, reset, wrappers, simulation step, termination logic and
rendering. Partition only its wait-mode step mask. A worker owns a disjoint set
of rows, including the writes to the preallocated SWM info arrays. No task
state is available to the solver through this utility.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def split_mask(mask: np.ndarray | None, count: int, workers: int) -> list[np.ndarray]:
    """Partition all active indices in the official wait-mode mask exactly once."""
    if count <= 0 or workers < 1:
        raise ValueError("Nonpositive environment or worker count")
    if mask is None:
        mask = np.ones(count, dtype=bool)
    if mask.dtype != np.bool_ or mask.shape != (count,):
        raise ValueError("Expected one boolean per environment")
    active = np.flatnonzero(mask)
    if not len(active):
        return [mask.copy()]
    result = []
    for group in np.array_split(active, min(workers, len(active))):
        submask = np.zeros_like(mask)
        submask[group] = True
        result.append(submask)
    return result


class CubeScheduler:
    """Optional parallel invocation of the original EnvPool.step with disjoint masks."""

    def __init__(self, pool, workers: int):
        from mujoco.egl import EGL

        if (workers < 2 or not all(type(e.unwrapped).__name__ == "CubeEnv" for e in pool.envs)
                or "step" in vars(pool)):
            raise ValueError("Parallel stepping is restricted to an unmodified Cube pool")
        self.egl = EGL
        self.pool = pool
        self.original = pool.step
        self.workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.closed = False
        pool.step = self.step

    def _run(self, actions, partition):
        try:
            return self.original(actions, mask=partition)
        finally:
            # Each renderer makes its own EGL context current. Return the
            # context before its next step can run on a different thread.
            self.egl.eglReleaseThread()

    def step(self, actions: np.ndarray, mask: np.ndarray | None = None) -> tuple:
        if self.closed:
            raise RuntimeError("Scheduler is closed")
        parts = split_mask(mask, self.pool.num_envs, self.workers)
        if len(parts) == 1:
            return self.original(actions, mask=mask)
        self.egl.eglReleaseThread()
        jobs = [self.executor.submit(self._run, actions, part) for part in parts]
        obs, rewards, terminated, truncated, info = jobs[0].result()
        for part, job in zip(parts[1:], jobs[1:]):
            other, r, d, t, same = job.result()
            if obs is not None or other is not None or same is not info:
                raise RuntimeError("Upstream pool no longer shares a single info array")
            rewards[part], terminated[part], truncated[part] = r[part], d[part], t[part]
        return obs, rewards, terminated, truncated, info

    def close(self) -> None:
        if not self.closed:
            self.executor.shutdown(wait=True)
            del self.pool.step
            self.closed = True


def close_world(world) -> None:
    """Release classic MuJoCo renderers before Python tears down EGL.

    OGBench inherits a no-op gym.Env.close in the tested release. Do this only
    after evaluation or when unwinding an exception.
    """
    try:
        world.close()
    finally:
        for env in world.envs.envs:
            obj = env.unwrapped
            if type(obj).__name__ == "CubeEnv" and getattr(obj, "_renderer", None) is not None:
                obj._renderer.close()
                obj._renderer = None
