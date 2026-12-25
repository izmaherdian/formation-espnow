"""Seberapa basi data leader yang dipakai follower? Selisih posisi leader sebenarnya dan posisi leader menurut follower.

Lintasan lurus, seed 0-19, hanya saat leader melaju tetap. Gerak leader tidak bergantung pada kontroler follower.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from formation.config import load  # noqa: E402
from formation.simulator import run  # noqa: E402

if __name__ == "__main__":
    cfg = load()
    sc, nom, v = cfg["scenarios"], cfg["scenarios"]["nominal"], cfg["base"]["leader"]["speed"]
    conds = {"ideal": {**nom, **sc["scenarios"]["ideal"]["set"]}, "nominal": nom,
             "loss": {**nom, "loss": 0.6, "burst_mean_packets": 5}, "latency100": {**nom, "latency_ms": 100.0},
             "latency500": {**nom, "latency_ms": 500.0}, "outage3": {**nom, "outage_s": 3.0}}
    log = run(cfg, "straight", [c for c in conds.values() for _ in range(20)], list(range(20)) * len(conds), "LQR")
    t, start = log["t"], log["t_start"]
    lead = log["position"][:, 0, :, 0]                           # (K, B) arah laju
    known = log["known_leader"][:, 0].reshape(len(t), 2, -1).mean(1)
    cruise = (t > start + 5) & (t < start + cfg["scenarios"]["trajectories"]["straight"]["length"] / v - 1)
    gap = (lead - known)[cruise].reshape(cruise.sum(), len(conds), 20)
    out = {c: {"mean_cm": float(100 * gap[:, i].mean()), "worst_cm": float(100 * gap[:, i].max(0).mean()),
               "mean_ms": float(1000 * gap[:, i].mean() / v)} for i, c in enumerate(conds)}
    # pembagian error P (tesis) saat melaju tetap: jarak karena data lama + jarak karena kontroler
    pick = ("nominal", "latency500")
    log = run(cfg, "straight", [conds[c] for c in pick for _ in range(20)], list(range(20)) * 2, "P_tesis")
    p = log["position"][:, 0]
    err = (p[..., :1] + log["offset"][0] - p[..., 1:]).mean(-1)[cruise].reshape(cruise.sum(), 2, 20).mean((0, 2))
    out["p_tesis_total_cm"] = {c: float(100 * e) for c, e in zip(pick, err)}
    (ROOT / "results" / "data_age.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
