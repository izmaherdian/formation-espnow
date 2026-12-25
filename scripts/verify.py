"""Memeriksa semua syarat lolos, dari dinamika sampai slide. Mencatat tiap putaran di results/verification_log.md."""
import copy
import csv
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from export_slides import CTRL, Data, passing, read  # noqa: E402
from formation.batch import run_many  # noqa: E402
from formation.config import expand_cases, load, undecided  # noqa: E402
from make_gifs import GIFS  # noqa: E402
from run_all import KEYS, config_hash  # noqa: E402

RES, SLIDES = ROOT / "results", ROOT / "slides"
checks = []


def check(part, name, ok, info=""):
    checks.append((part, name, bool(ok), str(info)))
    print(f"[{'LOLOS' if ok else 'GAGAL'}] {part}: {name}  {info}", flush=True)


def pytest(path):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"tests/{path}"], cwd=ROOT,
                       capture_output=True, text=True)
    return path, r.returncode == 0, r.stdout.strip().splitlines()[-1]


def tuning(cfg):
    t = json.loads((RES / "tuning.json").read_text())
    for c, r in t.items():
        if "history" not in r:
            continue
        last = max(r["last_two_improvements"])
        check("Penalaan", f"{c} konvergen", last < 0.01, f"dua putaran terakhir membaik <= {100 * last:.2f}%")
        gap = abs(r["J_starts"][0] / r["J_starts"][1] - 1)
        check("Penalaan", f"{c} serupa dari dua titik awal", gap < 0.02, f"selisih J {100 * gap:.2f}%")
        edge = [k for k in r["at_bound"] if k not in r.get("bound_ok", {})]
        check("Penalaan", f"{c} tidak menempel di batas", not edge, edge or r.get("bound_ok", ""))
        check("Penalaan", f"{c} dipakai di config", all(cfg["controllers"][c][k] == v for k, v in r["gains"].items()))


def results(cfg):
    meta = json.loads((RES / "meta.json").read_text())
    check("Pengujian", "hasil berasal dari kode dan config saat ini", meta["hash"] == config_hash())
    rows = read(RES / "runs.csv")
    want = sum(c.seeds for c in expand_cases(cfg["scenarios"])) * len(cfg["controllers"])
    check("Pengujian", "jumlah pengujian lengkap", len(rows) == want == meta["runs"], f"{len(rows)}/{want}")
    bad = sum(not np.isfinite(v) for r in rows for v in r.values() if isinstance(v, float))
    check("Pengujian", "tidak ada NaN", bad == 0)
    # ulangi sebagian acak, bandingkan dengan yang tersimpan
    pick = np.random.default_rng(len(checks)).choice(len(rows), 60, replace=False)
    pick = [i for i in pick if rows[i]["trajectory"] != "square"][:40]
    jobs = []
    for i in pick:
        r = rows[i]
        c = dict(cfg["scenarios"]["nominal"])
        if r["scenario"] == "ideal":
            c |= cfg["scenarios"]["scenarios"]["ideal"]["set"]
        jobs.append((r["trajectory"], r["controller"], c | {k: r[k] for k in KEYS}, int(r["seed"]), None))
    again = run_many(cfg, jobs)
    diff = max(abs(a["rmse"] - rows[i]["rmse"]) for a, i in zip(again, pick))
    check("Pengujian", f"{len(pick)} pengujian acak diulang, hasil sama", diff < 1e-5, f"selisih RMSE maks {diff:.1e} m")
    S = Data(read(RES / "summary.csv"))
    wide = [(s["scenario"], s["trajectory"], s["controller"], round(s["rmse_ci"] / s["rmse"], 2)) for s in S.rows
            if s["scenario"] not in ("gps", "combined_gps") and s["rmse_ci"] > max(0.10 * s["rmse"], 0.01)]
    check("Pengujian", "interval kepercayaan RMSE <= 10% atau 1 cm (tanpa GPS)", not wide, wide[:4])


def delay(cfg):
    """Uji waktu tunda drone: cocok dengan data utama, bisa diulang, dan penalaan ulangnya konvergen."""
    sens, ret = (json.loads((RES / f"{n}.json").read_text()) for n in ("sensitivity", "retune_delay"))
    S, d = Data(read(RES / "summary.csv")), ret["dead_time"]
    get = lambda x, c, lat="normal": next(r for r in sens if (r["dead_time"], r["controller"], r["latency"]) == (x, c, lat))
    gap = max(abs(get(0.0, c)["rmse"] - S.get("nominal", "straight", c)["rmse"]) for c in CTRL)
    check("Waktu tunda", "tunda nol sama dengan pengujian utama", gap < 1e-4, f"selisih {gap:.0e}")
    slow = copy.deepcopy(cfg)
    slow["base"]["plant"]["extra_dead_time"] = d
    names, nom = ("P", "PV", "PID", "LQR", "SMC"), cfg["scenarios"]["nominal"]
    jobs = [("straight", c, nom, s, g) for c in names for g in (None, ret["controllers"][c]["gains"]) for s in range(20)]
    # gain lama ditulis eksplisit supaya kedua kelompok masuk satu batch
    jobs = [(t, c, q, s, g or {k: cfg["controllers"][c][k] for k in ret["controllers"][c]["gains"]}) for t, c, q, s, g in jobs]
    r = np.array([x["rmse"] for x in run_many(slow, jobs)]).reshape(len(names), 2, 20).mean(2)
    want = np.array([[get(d, c)["rmse"], ret["controllers"][c]["normal"]["rmse"]] for c in names])
    check("Waktu tunda", "dijalankan ulang memberi hasil sama", np.abs(r - want).max() < 1e-6, f"selisih {np.abs(r - want).max():.0e}")
    for c, q in ret["controllers"].items():
        if "history" in q:
            h, gap = q["history"], abs(q["J_starts"][0] / q["J_starts"][1] - 1)
            check("Waktu tunda", f"penalaan ulang {c} konvergen", max(1 - h[-2] / h[-3], 1 - h[-1] / h[-2]) < 0.01 and gap < 0.02,
                  f"antar titik awal {100 * gap:.2f}%")
    say = lambda text, ok: check("Klaim", text, ok)
    fin = lambda c: [x["final_error"] for x in sens if x["controller"] == c and x["dead_time"] >= 0.3 and x["latency"] == "normal"]
    say("Drone lambat (>= 0,3 s): P, PID, APF berosilasi; P + v leader, LQR, SMC, P (tesis) tenang",
        all(min(fin(c)) > 0.12 for c in ("P", "PID", "APF")) and all(max(fin(c)) < 0.03 for c in ("LQR", "P_tesis", "PV", "SMC")))
    new = {c: ret["controllers"][c]["normal"]["rmse"] for c in CTRL}
    say("Setelah ditala ulang: LQR, SMC, P + v leader < PID < P dan APF", max(new[c] for c in ("LQR", "SMC", "PV")) < new["PID"] < min(new["P"], new["APF"]))
    ab = json.loads((RES / "ablation.json").read_text())
    say("P (tesis) + kecepatan leader mendekati LQR (beda < 2,5 cm) dan tenang", all(
        abs(ab["P_tesis_ff"][k] - ab["LQR"][k]) < 0.025 for k in ("nominal", "latency500", "nominal_slow")) and ab["P_tesis_ff"]["nominal_slow_final"] < 0.03)


def gifs(cfg):
    rows = read(RES / "runs.csv")
    off = np.array([[-3**0.5 / 2] * 2, [-0.5, 0.5]])
    for n, (_, traj, scen, change, _) in GIFS.items():
        z = np.load(RES / "gifs" / f"{n}.npz")
        im = Image.open(RES / "gifs" / f"{n}.gif")
        p = z["position"].astype(float)
        keep = z["t"] >= 6 - 1e-9
        e = p[..., 1:] - p[..., :1] - off
        rmse = np.sqrt((e**2).sum(2)[:, keep].mean((1, 2)))
        gap = 0
        for c, v in zip(z["controllers"], rmse):
            ctrl, pred = c.split("+")[0], "+" in c
            r = [r for r in rows if r["scenario"] == ("predict_" + scen if pred else scen) and r["trajectory"] == traj
                 and r["controller"] == ctrl and int(r["seed"]) == int(z["seed"]) and all(abs(r[k] - x) < 1e-9 for k, x in change.items())]
            gap = max(gap, abs(r[0]["rmse"] - v)) if len(r) == 1 else 9
        size = (RES / "gifs" / f"{n}.gif").stat().st_size / 1e6
        check("GIF", n, gap < 1e-4 and im.n_frames == len(z["frames"]) and size <= 10,
              f"{im.n_frames} frame, {size:.1f} MB, selisih RMSE dengan runs.csv {gap:.0e}")


def claims():
    """Kalimat kesimpulan di slide diuji terhadap data, supaya tidak tertinggal bila hasil berubah."""
    S = Data(read(RES / "summary.csv"))
    r = lambda s, t, c, m="rmse", **k: S.get(s, t, c, **k)[m]
    T, TUNED = ("straight", "square", "sudden_stop"), ("P", "PV", "PID", "LQR", "APF", "SMC")
    LEAD = ("PV", "LQR", "SMC")
    lv = S.levels("latency", "straight", "latency_ms")
    best = lambda s, t, **k: min(CTRL, key=lambda c: r(s, t, c, **k))
    ab = json.loads((RES / "ablation.json").read_text())
    say = lambda text, ok: check("Klaim", text, ok)
    top = lambda s, t, **k: {c for c in CTRL if round(100 * r(s, t, c, **k), 1) == min(round(100 * r(s, t, x, **k), 1) for x in CTRL)}
    say("Tiga kontroler berkecepatan leader paling teliti pada ESP-NOW normal, semua lintasan", all(
        max(r("nominal", t, c) for c in LEAD) < min(r("nominal", t, c) for c in CTRL if c not in LEAD) for t in T))
    say("LQR dalam 0,5 cm dari yang terbaik di semua latency", all(
        r("latency", t, "LQR", latency_ms=x) < min(r("latency", t, c, latency_ms=x) for c in CTRL) + 0.005 for t in ("straight", "sudden_stop") for x in lv))
    say("Menaikkan gain P memangkas RMSE sekitar dua pertiga", 0.6 < 1 - r("nominal", "straight", "P") / r("nominal", "straight", "P_tesis") < 0.73)
    say("Kanal normal vs ideal berbeda < 1 cm", all(abs(r("nominal", t, c) - r("ideal", t, c)) < 0.01 for t in T for c in CTRL))
    say("Paket hilang 60% menambah RMSE < 2 cm", all(r(s, "straight", c, loss=0.6) - r("nominal", "straight", c) < 0.02
                                                      for s in ("loss_random", "loss_burst") for c in CTRL))
    say("Putus 3 s: error terbesar semua kontroler 90-105 cm", all(0.9 < r("outage", "straight", c, "max_error", outage_s=3.0) < 1.05 for c in CTRL))
    say("Gabungan: PID terbaik di lurus, LQR/SMC di persegi", top("combined", "straight") == {"PID"} and top("combined", "square") <= {"LQR", "SMC"})
    say("Gabungan: P di atas LQR dalam waktu dalam batas (lurus, berhenti)", all(
        r("combined", t, "P", "in_spec") > r("combined", t, "LQR", "in_spec") for t in ("straight", "sudden_stop")))
    say("Gust: PID terbaik di lurus, LQR/SMC di persegi", top("gust", "straight") == {"PID"} and top("gust", "square") <= {"LQR", "SMC"} and abs(r("gust", "square", "LQR") - r("gust", "square", "SMC")) < 0.003)
    say("Angin 8 m/s: SMC jauh terburuk di antara yang ditala, lainnya < 11 cm", r("wind", "straight", "SMC", wind_speed=8.0) > 0.2
        and all(r("wind", "straight", c, wind_speed=8.0) < 0.11 for c in TUNED if c != "SMC"))
    say("Putus 3 s: SMC ber-RMSE terbesar di antara yang ditala", max(TUNED, key=lambda c: r("outage", "straight", c, outage_s=3.0)) == "SMC")
    say("LQR paling konsisten: selisih terbesarnya dari yang terbaik paling kecil", min(CTRL, key=lambda c: max(
        r(s, "straight", c, **k) - min(r(s, "straight", x, **k) for x in CTRL) for s, k in (("nominal", {}), ("latency", {"latency_ms": 500.0}),
        ("loss_burst", {"loss": 0.6}), ("outage", {"outage_s": 3.0}), ("wind", {"wind_speed": 8.0}), ("gust", {}), ("combined", {})))) == "LQR")
    lim = json.loads((RES / "smc_limit.json").read_text())
    x, y = lim["menang"], lim["kedua"]
    say("Dua hasil penalaan SMC: biaya beda < 1%, RMSE angin beda > 5 kali", y["J"] / x["J"] < 1.01 and x["rmse"]["wind"] > 5 * y["rmse"]["wind"]
        and abs(x["rmse"]["wind"] - r("wind", "straight", "SMC", wind_speed=8.0)) < 1e-6)
    say("GPS 1,27 m: SMC terkecil, tetapi tidak lagi bila batas dorongannya besar", top("gps", "straight", gps_std=1.27) == {"SMC"}
        and y["rmse"]["gps"] > 0.95 * min(r("gps", "straight", c, gps_std=1.27) for c in CTRL if c != "SMC"))
    age = json.loads((RES / "data_age.json").read_text())
    tot, v = age["p_tesis_total_cm"], 30.0
    say("Dua sebab tertinggal: P (tesis) = v/kp + pergeseran data (selisih < 1 cm)", all(
        abs(tot[c] - v / 0.85 - age[c]["mean_cm"]) < 1 for c in ("nominal", "latency500")))
    say("Pergeseran data = kecepatan leader x umur data (100 dan 500 ms, selisih < 1 cm)", all(
        abs(age[f"latency{x}"]["mean_cm"] - v * x / 1000) < 1 for x in (100, 500)))
    say("Kecepatan leader memangkas RMSE P (tesis) lebih banyak daripada menala gain", ab["P_tesis_ff"]["nominal"] < ab["P"]["nominal"] / 2)
    up = lambda s, **k: [r(s, "straight", c, **k) - r("ideal", "straight", c) for c in CTRL]
    say("Makin tua data, makin besar tambahan RMSE setiap kontroler", all(a < b < c < d < e for a, b, c, d, e in zip(
        up("nominal"), up("latency", latency_ms=100.0), up("latency", latency_ms=300.0), up("latency", latency_ms=500.0), up("latency", latency_ms=1000.0))))
    say("Gust lebih mengganggu daripada angin konstan 8 m/s, kecuali untuk SMC", all(
        (r("gust", "straight", c) > r("wind", "straight", c, wind_speed=8.0)) == (c != "SMC") for c in CTRL))
    say("Prediksi hampir tidak membantu saat putus 3 s (RMSE berubah < 1 cm)", all(
        abs(r("predict_outage", "straight", c, outage_s=3.0) - r("outage", "straight", c, outage_s=3.0)) < 0.01 for c in CTRL))
    pas = passing("sudden_stop", 4.0)
    say("PID paling jauh melewati posisi saat leader berhenti", max(pas) == pas[CTRL.index("PID")])
    say("Menambahkan kecepatan leader pada gain yang sama selalu menurunkan RMSE", all(
        ab[a][k] < ab[b][k] for a, b in (("P_ff", "P"), ("P_tesis_ff", "P_tesis")) for k in ("nominal", "latency500", "nominal_slow", "latency500_slow")))
    say("Gust menaikkan RMSE LQR lebih banyak daripada P", r("gust", "straight", "LQR") - r("nominal", "straight", "LQR")
        > 3 * (r("gust", "straight", "P") - r("nominal", "straight", "P")))
    say("Prediksi memangkas RMSE 40-60% pada 500 ms (semua yang ditala)", all(
        0.4 < 1 - r("predict_latency", "straight", c, latency_ms=500.0) / r("latency", "straight", c, latency_ms=500.0) < 0.6 for c in TUNED))
    say("PID paling dekat ke drone lain saat berhenti mendadak", min(TUNED, key=lambda c: r("nominal", "sudden_stop", c, "min_distance")) == "PID")
    say("GPS 25 cm: kontroler terbaik pun lebih buruk daripada kontroler terburuk tanpa error GPS", min(r("gps", "straight", c, gps_std=0.25) for c in CTRL)
        > max(r("nominal", "straight", c) for c in CTRL))
    say("GPS 25 cm: SMC terkecil, formasi rusak untuk semua (< 10% waktu dalam batas)", top("gps", "straight", gps_std=0.25) == {"SMC"}
        and all(r("gps", "straight", c, "in_spec", gps_std=0.25) < 0.10 for c in CTRL))
    say("P + kecepatan leader setara LQR (beda < 1 cm)", all(abs(ab["P_ff"][k] - ab["LQR"][k]) < 0.01 for k in ("nominal", "latency500")))
    say("Tidak ada yang tidak stabil: error akhir < 12 cm (tanpa GPS)", max(q["final_error"] for q in S.rows if q["gps_std"] == 0) < 0.12)


def slides():
    before = (SLIDES / "data" / "angka.tex").read_text()
    r = subprocess.run([sys.executable, "scripts/export_slides.py"], cwd=ROOT, capture_output=True, text=True)
    check("Slide", "angka di slide sama dengan hasil simulasi", r.returncode == 0 and before == (SLIDES / "data" / "angka.tex").read_text(),
          r.stderr[-200:])
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=SLIDES, capture_output=True,
                       text=True, errors="replace")
    log = (SLIDES / "main.log").read_text(errors="replace")
    check("Slide", "kompilasi tanpa error", r.returncode == 0)
    check("Slide", "tidak ada referensi hilang", not re.search(r"undefined|Citation .* undefined|multiply defined", log))
    over = [float(x) for x in re.findall(r"Overfull \\[hv]box \(([\d.]+)pt", log)]
    check("Slide", "tidak ada isi yang melebihi slide", not [x for x in over if x > 1.5], sorted(over)[-3:])
    check("Slide", "semua huruf tersedia", "Missing character" not in log)


if __name__ == "__main__":
    t0, cfg = time.time(), load()
    with ThreadPoolExecutor(5) as ex:
        for path, ok, last in ex.map(pytest, ["test_framework.py", "test_modules.py", "test_plant.py", "test_simulation.py",
                                         "test_repeatability.py"]):
            check("Tes", path, ok, last)
    check("Config", "tidak ada nilai kosong", not undecided(cfg))
    tuning(cfg)
    with ThreadPoolExecutor(1) as ex:          # kompilasi slide tidak bergantung pada pemeriksaan simulasi
        pdf = ex.submit(slides)
        results(cfg)
        claims()
        delay(cfg)
        gifs(cfg)
        pdf.result()
    failed = [c for c in checks if not c[2]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} lolos dalam {time.time() - t0:.0f} s")
    log = RES / "verification_log.md"
    if not log.exists():
        log.write_text("# Catatan verifikasi\n")
    with open(log, "a") as f:
        f.write(f"\n## {datetime.now():%Y-%m-%d %H:%M} - {len(checks) - len(failed)}/{len(checks)} lolos (kode+config {config_hash()})\n")
        f.writelines(f"- GAGAL {p}: {n} {i}\n" for p, n, _, i in failed)
    sys.exit(bool(failed))
