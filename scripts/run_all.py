"""Menjalankan seluruh pengujian. Hasil: results/runs.csv (tiap pengujian), summary.csv, meta.json."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from formation.batch import run_many  # noqa: E402
from formation.config import expand_cases, load  # noqa: E402

KEYS = ("latency_ms", "loss", "burst_mean_packets", "outage_s", "wind_speed", "gust", "gps_std", "predict")


def config_hash():
    """Sidik jari config + kode simulasi: hasil lama dikenali bila salah satunya berubah."""
    h = hashlib.sha256()
    for p in sorted([*ROOT.glob("config/*.yaml"), *ROOT.glob("formation/**/*.py")]):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def summarize(rows, metrics):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in ("scenario", "trajectory", *KEYS, "controller")), []).append(r)
    out = []
    for key, g in groups.items():
        s = dict(zip(("scenario", "trajectory", *KEYS, "controller"), key), n=len(g))
        for m in metrics:
            x = np.array([r[m] for r in g])
            s[m] = x.mean()
            s[m + "_ci"] = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
        out.append(s)
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="nama skenario; hasil dicetak saja, tidak disimpan")
    ap.add_argument("--trajectory", choices=("straight", "square", "sudden_stop"), help="satu lintasan saja; tidak disimpan")
    ap.add_argument("--seeds", type=int)
    a = ap.parse_args()
    cfg, t0 = load(), time.time()
    first = cfg["scenarios"]["first_seed"]
    labels, jobs = [], []
    for c in expand_cases(cfg["scenarios"]):
        if (a.only and c.scenario not in a.only) or (a.trajectory and c.trajectory != a.trajectory):
            continue
        for ctrl in cfg["controllers"]:
            for s in range(first, first + min(c.seeds, a.seeds or c.seeds)):
                labels.append({"scenario": c.scenario, "trajectory": c.trajectory,
                               **{k: c.conditions[k] for k in KEYS}, "controller": ctrl, "seed": s})
                jobs.append((c.trajectory, ctrl, c.conditions, s, None))
    results = run_many(cfg, jobs)
    rows = [{**l, **r} for l, r in zip(labels, results)]
    wall = time.time() - t0
    print(f"{len(rows)} pengujian dalam {wall:.0f} s")
    summary = summarize(rows, list(results[0]))
    if a.only or a.seeds or a.trajectory:
        for s in summary:
            print(f"{s['scenario']:<16}{s['trajectory']:<12}{s['controller']:<8} rmse={s['rmse']:.3f}±{s['rmse_ci']:.3f}"
                  f" in_spec={s['in_spec']:.2f} dmin={s['min_distance']:.2f}  " + " ".join(f"{k}={s[k]}" for k in KEYS))
    else:
        write(ROOT / "results" / "runs.csv", rows)
        write(ROOT / "results" / "summary.csv", summary)
        (ROOT / "results" / "meta.json").write_text(json.dumps(
            {"runs": len(rows), "seconds": round(wall), "hash": config_hash(), "gains": cfg["controllers"]}, indent=1))
