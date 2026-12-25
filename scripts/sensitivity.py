"""Apakah kesimpulan bertahan bila drone punya waktu tunda respons seperti yang diukur di tesis (0.22-0.59 s)?

Gain TIDAK ditala ulang. Lintasan lurus, 20 ulangan (seed uji yang sama), kanal normal dan latency 500 ms.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from formation.batch import _work, make_pool  # noqa: E402
from formation.config import load  # noqa: E402

DELAYS = (0.0, 0.1, 0.22, 0.3, 0.37, 0.45, 0.59)
LATENCY = (None, 500)
SEEDS = range(20)

if __name__ == "__main__":
    base, tasks, key = load(), [], []
    nom = base["scenarios"]["nominal"]
    conds = [nom if lat is None else {**nom, "latency_ms": lat} for lat in LATENCY for _ in SEEDS]
    for d in DELAYS:
        cfg = copy.deepcopy(base)
        cfg["base"]["plant"]["extra_dead_time"] = d
        for c in base["controllers"]:
            tasks.append((cfg, "straight", c, len(tasks), conds, list(SEEDS) * len(LATENCY), None))
            key.append((d, c))
    out = {}
    with make_pool() as pool:
        for i, m in pool.imap_unordered(_work, tasks):
            d, c = key[i]
            n = len(SEEDS)
            out[i] = [{"dead_time": d, "controller": c, "latency": "normal" if lat is None else lat,
                       **{k: float(np.mean(m[k][j * n:(j + 1) * n])) for k in ("rmse", "max_error", "final_error", "in_spec", "min_distance")}}
                      for j, lat in enumerate(LATENCY)]
    rows = [r for i in sorted(out) for r in out[i]]
    (ROOT / "results" / "sensitivity.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['dead_time']:.2f} {r['controller']:8s} {r['latency']!s:7s} rmse {100*r['rmse']:6.1f}  akhir {100*r['final_error']:6.1f}  "
              f"sesuai {100*r['in_spec']:4.0f}%  jarak {100*r['min_distance']:5.1f}")
