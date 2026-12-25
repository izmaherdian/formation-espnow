"""Mengelompokkan pengujian ke dalam batch besar dan menjalankannya di beberapa proses."""
import os
from multiprocessing import get_context

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

from .metrics import evaluate  # noqa: E402
from .simulator import run  # noqa: E402

CHUNK = 400
WORKERS = max(1, (os.cpu_count() or 2) - 1)


def _work(task):
    cfg, trajectory, controller, index, conditions, seeds, gains = task
    return index, evaluate(run(cfg, trajectory, conditions, seeds, controller, gains), cfg["base"])


def run_many(cfg, jobs, pool=None, chunk=CHUNK):
    """jobs: daftar (trajectory, controller, conditions, seed, gains atau None). Hasil: daftar dict, urut."""
    groups = {}
    for i, job in enumerate(jobs):
        groups.setdefault(job[:2], []).append(i)
    tasks = []
    for (trajectory, controller), idx in groups.items():
        for a in range(0, len(idx), chunk):
            part = idx[a:a + chunk]
            gains = [jobs[i][4] for i in part]
            stacked = {k: np.array([g[k] for g in gains], float) for k in gains[0]} if gains[0] else None
            tasks.append((cfg, trajectory, controller, part, [jobs[i][2] for i in part],
                          [jobs[i][3] for i in part], stacked))
    order = {"square": 0, "straight": 1, "sudden_stop": 2}
    tasks.sort(key=lambda task: (order.get(task[1], 3), -len(task[3])))      # yang terlama dulu
    results = [None] * len(jobs)
    own = pool is None
    pool = pool or make_pool()
    try:
        for index, m in pool.imap_unordered(_work, tasks):
            for j, i in enumerate(index):
                results[i] = {k: float(v[j]) for k, v in m.items()}
    finally:
        if own:
            pool.close()
            pool.join()
    return results


def make_pool():
    return get_context("spawn").Pool(WORKERS)
