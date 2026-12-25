"""Dua hasil penalaan SMC (dari dua titik awal) berbiaya hampir sama. Apakah ketahanannya juga sama?

Pemenang penalaan tetap yang dipakai di semua pengujian lain; skrip ini hanya membandingkan. Lintasan lurus, seed 0-19.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from formation.batch import make_pool, run_many  # noqa: E402
from formation.config import load  # noqa: E402

if __name__ == "__main__":
    cfg = load()
    t = json.loads((ROOT / "results" / "tuning.json").read_text())["SMC"]
    sc, nom, T = cfg["scenarios"], cfg["scenarios"]["nominal"], cfg["controllers"]["SMC"]["model_T"]
    order = np.argsort(t["J_starts"])
    cand = {"menang": t["gains"], "kedua": t["gains_starts"][order[1]]}
    conds = {"nominal": nom, "latency": {**nom, "latency_ms": 500.0}, "gust": {**nom, "gust": True},
             "combined": {**nom, **sc["scenarios"]["combined"]["set"]}, "wind": {**nom, "wind_speed": 8.0}, "outage": {**nom, "outage_s": 3.0},
             "gps": {**nom, "gps_std": 1.27}}
    with make_pool() as pool:
        res = iter(run_many(cfg, [("straight", "SMC", q, s, g) for g in cand.values() for q in conds.values() for s in range(20)], pool, 60))
    out = {k: {"gains": g, "J": t["J_starts"][order[i]], "limit": T * g["eta"],
               "rmse": {c: float(np.mean([next(res)["rmse"] for _ in range(20)])) for c in conds}} for i, (k, g) in enumerate(cand.items())}
    (ROOT / "results" / "smc_limit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
