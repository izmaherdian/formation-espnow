"""Penalaan semua kontroler dengan prosedur, skenario, dan jumlah kandidat yang sama.

Biaya  J = RMSE formasi (m) + 0.1 * kekasaran perintah (m/s^2), dirata-rata atas:
  lintasan square dan sudden_stop; kanal nominal dan kondisi gabungan (tanpa GPS); seed 1000-1001.
Seed ini tidak pernah dipakai pada pengujian (0-19).
Pencarian: Sobol dalam skala logaritma, lalu kotak pencarian dipersempit di sekitar kandidat terbaik.
Dijalankan dari dua titik awal yang berbeda untuk memeriksa apakah hasilnya serupa.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from formation.batch import make_pool, run_many  # noqa: E402
from formation.config import load  # noqa: E402

BOUNDS = {
    "P": {"kp": (0.2, 8)},
    "PID": {"kp": (0.2, 8), "ki": (0.003, 3), "kd": (0.003, 3)},
    "LQR": {"q_e": (0.05, 100), "q_v": (0.0003, 10), "q_i": (0.0003, 30)},
    "PV": {"kp": (0.2, 8)},
    "SMC": {"lam": (0.2, 8), "eta": (0.03, 10), "phi": (0.01, 3)},
    "APF": {"k_att": (0.2, 8), "k_rep": (0.0001, 0.3), "influence_radius": (0.5, 0.95)},
}
SEEDS, STARTS = (1000, 1001), (11, 22)
FIRST, NEXT, ROUNDS, W_ROUGH = 64, 32, 7, 0.1


def cost(cfg, wanted, pool):
    """wanted: daftar (kontroler, gains). Mengembalikan J tiap kandidat."""
    sc = cfg["scenarios"]
    conds = [sc["nominal"], {**sc["nominal"], **sc["scenarios"]["combined"]["set"]}]
    cases = [(tr, c, s) for tr in ("square", "sudden_stop") for c in conds for s in SEEDS]
    jobs = [(tr, name, c, s, g) for name, g in wanted for tr, c, s in cases]
    res = run_many(cfg, jobs, pool)
    J = np.array([r["rmse"] + W_ROUGH * r["roughness"] for r in res])
    return J.reshape(len(wanted), len(cases)).mean(1)


def sample(n, box, seed):
    lo, hi = np.log(np.array(box)).T
    return np.exp(lo + (hi - lo) * qmc.Sobol(len(box), seed=seed).random(n))


def check_zero(cfg, report, pool):
    """Gain yang terdorong ke batas BAWAH dibandingkan dengan nol: bila biayanya sama, suku itu memang tidak perlu."""
    for c, r in report.items():
        for k in r.get("at_bound", []):
            if r["gains"][k] < 1.03 * BOUNDS[c][k][0]:
                J = float(cost(cfg, [(c, {**r["gains"], k: 0.0})], pool)[0])
                print(f"{c}: {k}=0 memberi J={J:.4f}, dibandingkan {r['J']:.4f}")
                if J < 1.01 * r["J"]:
                    r.setdefault("bound_ok", {})[k] = f"praktis nol, J({k}=0)={J:.4f}"


if __name__ == "__main__":
    cfg, t0 = load(), time.time()
    only = sys.argv[1:]                       # nama kontroler; kosong = semua. Hasil yang lain dipertahankan.
    BOUNDS = {c: b for c, b in BOUNDS.items() if not only or c in only}
    state = {(c, s): {"box": list(b.values()), "best": None, "J": np.inf, "history": []}
             for c, b in BOUNDS.items() for s in STARTS}
    with make_pool() as pool:
        for rnd in range(ROUNDS):
            batch = []
            for (c, s), st in state.items():
                pts = sample(FIRST if rnd == 0 else NEXT, st["box"], s * 100 + rnd)
                batch += [((c, s), p) for p in pts]
            J = cost(cfg, [(key[0], dict(zip(BOUNDS[key[0]], p))) for key, p in batch], pool)
            for (key, p), j in zip(batch, J):
                if j < state[key]["J"]:
                    state[key]["J"], state[key]["best"] = float(j), p
            for (c, s), st in state.items():
                st["history"].append(st["J"])
                shrink = 0.5 ** (rnd + 1)
                st["box"] = [(max(lo, b * (lo / hi) ** (shrink / 2)), min(hi, b * (hi / lo) ** (shrink / 2)))
                             for b, (lo, hi) in zip(st["best"], BOUNDS[c].values())]
            print(f"putaran {rnd + 1}: " + "  ".join(f"{c}/{s}={st['J']:.4f}" for (c, s), st in state.items())
                  + f"  [{time.time() - t0:.0f} s]", flush=True)

    path = ROOT / "config" / "controllers.yaml"
    text, report = path.read_text(), {}
    current = yaml.safe_load(text)
    for c, b in BOUNDS.items():
        runs = [state[c, s] for s in STARTS]
        win = min(runs, key=lambda r: r["J"])
        gains = {k: float(f"{v:.4g}") for k, v in zip(b, win["best"])}
        h = win["history"]
        edge = [k for k, v in gains.items() if min(v / b[k][0], b[k][1] / v) < 1.03]
        report[c] = {"gains": gains, "J": win["J"], "J_starts": [r["J"] for r in runs],
                     "gains_starts": [dict(zip(b, map(float, r["best"]))) for r in runs], "history": h,
                     "last_two_improvements": [1 - h[-2] / h[-3], 1 - h[-1] / h[-2]], "at_bound": edge,
                     "candidates": len(STARTS) * (FIRST + NEXT * (ROUNDS - 1))}
        current[c].update(gains)
        print(c, gains, f"J={win['J']:.4f}", "beda antar-awal=%.2f%%" % (100 * abs(runs[0]["J"] / runs[1]["J"] - 1)),
              "di batas:", edge)
    with make_pool() as pool:
        check_zero(cfg, report, pool)
        if only:
            report = {**json.loads((ROOT / "results" / "tuning.json").read_text()), **report}
        report["P_tesis"] = {"J": float(cost(cfg, [("P_tesis", {"kp": current["P_tesis"]["kp"]})], pool)[0])}
    header = "\n".join(line for line in text.splitlines() if line.startswith("#"))
    path.write_text(header + "\n" + yaml.safe_dump(current, sort_keys=False))
    (ROOT / "results" / "tuning.json").write_text(json.dumps(report, indent=1))
    print("P_tesis J=%.4f" % report["P_tesis"]["J"])
