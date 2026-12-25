"""Penalaan ulang bila drone punya waktu tunda respons 0.37 s (rata-rata tabel tesis).

Prosedur, batas, kandidat, dan seed sama dengan tune.py. Hasil HANYA ditulis ke results/retune_delay.json;
config/controllers.yaml tidak diubah. Lalu dinilai pada seed uji 0-19, lintasan lurus.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from formation.batch import make_pool, run_many  # noqa: E402
from formation.config import load  # noqa: E402
from tune import BOUNDS, FIRST, NEXT, ROUNDS, STARTS, cost, sample  # noqa: E402

DEAD_TIME = 0.37

if __name__ == "__main__":
    cfg, t0 = load(), time.time()
    only = sys.argv[1:]                       # nama kontroler; kosong = semua. Hasil yang lain dipertahankan.
    BOUNDS = {c: b for c, b in BOUNDS.items() if not only or c in only}
    cfg["base"]["plant"]["extra_dead_time"] = DEAD_TIME
    state = {(c, s): {"box": list(b.values()), "J": np.inf, "history": []} for c, b in BOUNDS.items() for s in STARTS}
    with make_pool() as pool:
        for rnd in range(ROUNDS):
            batch = [(k, p) for k, st in state.items() for p in sample(FIRST if rnd == 0 else NEXT, st["box"], k[1] * 100 + rnd)]
            for (k, p), j in zip(batch, cost(cfg, [(k[0], dict(zip(BOUNDS[k[0]], p))) for k, p in batch], pool)):
                if j < state[k]["J"]:
                    state[k]["J"], state[k]["best"] = float(j), p
            for (c, s), st in state.items():
                st["history"].append(st["J"])
                f = 0.5 ** (rnd + 1) / 2
                st["box"] = [(max(lo, b * (lo / hi) ** f), min(hi, b * (hi / lo) ** f))
                             for b, (lo, hi) in zip(st["best"], BOUNDS[c].values())]
            print(f"putaran {rnd + 1}: " + "  ".join(f"{c}/{s}={st['J']:.4f}" for (c, s), st in state.items())
                  + f"  [{time.time() - t0:.0f} s]", flush=True)
        nom, report, jobs = cfg["scenarios"]["nominal"], {}, []
        for c, b in BOUNDS.items():
            win = min((state[c, s] for s in STARTS), key=lambda r: r["J"])
            report[c] = {"gains": dict(zip(b, map(float, win["best"]))), "J": win["J"], "history": win["history"],
                         "J_starts": [state[c, s]["J"] for s in STARTS]}
        report["P_tesis"] = {"gains": {"kp": cfg["controllers"]["P_tesis"]["kp"]}}
        conds = {"normal": nom, "500": {**nom, "latency_ms": 500}}
        for c, r in report.items():
            jobs += [("straight", c, q, s, r["gains"]) for q in conds.values() for s in range(20)]
        res = iter(run_many(cfg, jobs, pool))
        for c, r in report.items():
            for q in conds:
                m = [next(res) for _ in range(20)]
                r[q] = {k: float(np.mean([x[k] for x in m])) for k in ("rmse", "final_error", "in_spec", "min_distance")}
    if only:
        report = {**json.loads((ROOT / "results" / "retune_delay.json").read_text())["controllers"], **report}
    (ROOT / "results" / "retune_delay.json").write_text(json.dumps({"dead_time": DEAD_TIME, "controllers": report}, indent=1))
    for c, r in report.items():
        print(c, json.dumps(r))
