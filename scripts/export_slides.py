"""Mengubah hasil simulasi menjadi CSV, tabel, dan makro angka untuk slide.

Semua angka hasil di slide berasal dari sini; tidak ada yang diketik manual.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from check_plant import linear, step  # noqa: E402
from formation.config import expand_cases, load  # noqa: E402
from formation.controllers import LABELS  # noqa: E402
from formation.simulator import run  # noqa: E402
from make_gifs import GIFS  # noqa: E402

OUT = ROOT / "slides" / "data"
CTRL = list(LABELS)
TRAJ = {"straight": "Lurus", "square": "Persegi", "sudden_stop": "Berhenti mendadak"}


def read(path):
    def conv(v):
        try:
            return float(v)
        except ValueError:
            return {"True": 1.0, "False": 0.0}.get(v, v)
    with open(path) as f:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(f)]


def id_num(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def table(path, spec, head, rows, over=""):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    path.write_text("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + over + " & ".join(head) + " \\\\\n\\midrule\n"
                    + body + "\n\\bottomrule\n\\end{tabular}\n")


def ctrl_table(path, groups):
    """Tabel seragam: kolom selalu semua kontroler, urutannya sama. groups: daftar kelompok baris (dipisah garis);
    baris = (label, nilai per kontroler, desimal, 'min' | 'max' | None). Nilai terbaik ditebalkan, juga bila seri."""
    blocks = []
    for rows in groups:
        lines = []
        for label, values, d, best in rows:
            text = [v if isinstance(v, str) else id_num(v, d) for v in values]
            if best:
                shown = [round(v, d) for v in values]
                top = (min if best == "min" else max)(shown)
                if len(set(shown)) > 1:
                    text = [f"\\textbf{{{x}}}" if v == top else x for x, v in zip(text, shown)]
            lines.append(" & ".join([label, *text]) + r" \\")
        blocks.append("\n".join(lines))
    path.write_text("\\begin{tabular}{@{}l*{" + str(len(CTRL)) + "}{r}@{}}\n\\toprule\n & \\kepalakontroler \\\\\n\\midrule\n"
                    + "\n\\midrule\n".join(blocks) + "\n\\bottomrule\n\\end{tabular}\n")


class Data:
    def __init__(self, rows):
        self.rows = rows

    def get(self, scenario, trajectory, controller, **cond):
        hit = [r for r in self.rows if r["scenario"] == scenario and r["trajectory"] == trajectory
               and r["controller"] == controller and all(abs(r[k] - v) < 1e-9 for k, v in cond.items())]
        assert len(hit) == 1, (scenario, trajectory, controller, cond, len(hit))
        return hit[0]

    def levels(self, scenario, trajectory, key):
        return sorted({r[key] for r in self.rows if r["scenario"] == scenario and r["trajectory"] == trajectory})


def sweep_csv(data, scenario, trajectory, key, metric, scale=1.0, xscale=1.0, name=None, extra=()):
    levels = data.levels(scenario, trajectory, key)
    with open(OUT / f"{name or scenario + '_' + trajectory + '_' + metric}.csv", "w") as f:
        f.write("x," + ",".join(f"{c.replace('_', '')},{c.replace('_', '')}ci" for c in CTRL) + "\n")
        for x in levels:
            r = [data.get(scenario, trajectory, c, **{key: x}) for c in CTRL]
            f.write(f"{x * xscale:g}," + ",".join(f"{a[metric] * scale:.5g},{a[metric + '_ci'] * scale:.5g}" for a in r) + "\n")


def breaking_level(data, scenario, trajectory, key, controller, which):
    """Tingkat gangguan terkecil saat lebih dari separuh ulangan melewati batas; None bila tidak pernah."""
    for x in data.levels(scenario, trajectory, key):
        r = data.get(scenario, trajectory, controller, **{key: x})
        if max(r["broken_" + w] for w in which) > 0.5:
            return x
    return None


def gif_run(name, length):
    """Pengujian yang digambar di grafik waktu (ulangan paling dekat median)."""
    z = np.load(ROOT / "results" / "gifs" / f"{name}.npz")
    assert list(z["controllers"]) == CTRL
    p, t = z["position"].astype(float), z["t"] - 6.0
    off = np.array([[-(3**0.5) / 2] * 2, [-0.5, 0.5]])
    return p, p[..., 1:] - p[..., :1] - off, t, length / 0.3


def passing(name, length):
    """Seberapa jauh (cm) follower maju melewati posisi formasinya setelah leader berhenti."""
    _, d, t, stop = gif_run(name, length)
    return [max(0.0, 100 * d[i][t >= stop][:, 0].max()) for i in range(len(CTRL))]


def phases(name, length):
    p, d, t, stop = gif_run(name, length)
    e = 100 * np.linalg.norm(d, axis=2).max(-1)
    u, v = p[..., 1] - p[..., 0], p[..., 2] - p[..., 0]
    angle = np.degrees(np.arccos((u * v).sum(2) / np.linalg.norm(u, axis=2) / np.linalg.norm(v, axis=2)))[:, t >= 0]
    return {"start": list(e[:, (t >= 0) & (t < 5)].max(1)), "steady": list(e[:, (t >= stop - 5) & (t < stop)].mean(1)),
            "low": list(angle.min(1)), "high": list(angle.max(1))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load()
    sc, S = cfg["scenarios"], Data(read(ROOT / "results" / "summary.csv"))
    meta = json.loads((ROOT / "results" / "meta.json").read_text())
    tune = json.loads((ROOT / "results" / "tuning.json").read_text())
    macro = {"nRuns": f"{meta['runs']:,}".replace(",", "."), "nCases": str(len(expand_cases(sc))), "nSeeds": str(sc["seeds"]), "nSeedsAcak": str(sc["scenarios"]["loss_random"]["seeds"]),
             "nCand": str(tune["P"]["candidates"])}

    # step response
    from scipy.optimize import least_squares
    curves = {c: step(c, True, t_end=8.0) for c in (0.1, 0.3, 0.5)}
    a = curves[0.3]
    T = cfg["controllers"]["LQR"]["model_T"]
    fit = least_squares(lambda x: linear(a[:, 0], 0.3, x[0]) - a[:, 2], [0.3])
    assert abs(fit.x[0] - T) < 0.002, "model_T di config tidak sesuai step response"
    r2 = 1 - np.sum(fit.fun**2) / np.sum((a[:, 2] - a[:, 2].mean())**2)
    macro |= {"stepT": f"{T:.2f}", "stepR": f"{r2:.2f}", "stepOver": f"{100 * (a[:, 2].max() / 0.3 - 1):.0f}"}
    with open(OUT / "step.csv", "w") as f:
        f.write("t,v01,v03,v05,lin\n")
        for i in range(0, 601, 4):
            f.write(f"{a[i, 0]:.3f}," + ",".join(f"{curves[c][i, 2] / c:.4f}" for c in curves) + f",{linear(a[i, 0], 1, T):.4f}\n")

    t63 = lambda y: a[np.argmax(y >= 1 - np.exp(-1)), 0]
    ys = [curves[c][:, 2] / c for c in curves] + [linear(a[:, 0], 1, T)]
    table(OUT / "tabel_step.tex", "lrrrr", ["Ciri respons", "0,1 m/s", "0,3 m/s", "0,5 m/s", "model"],
          [["Waktu sampai 63\\% (s)"] + [id_num(t63(y), 2) for y in ys], ["Nilai tertinggi (\\%)"] + [id_num(100 * y.max(), 0) for y in ys],
           ["Nilai pada 3 s (\\%)"] + [id_num(100 * np.interp(3, a[:, 0], y), 0) for y in ys]],
          "& \\multicolumn{3}{c}{dinamika nonlinear} & linear\\\\\\cmidrule(lr){2-4}\n")

    # penalaan
    names = [c for c in CTRL if c in tune and "history" in tune[c]]
    with open(OUT / "tuning.csv", "w") as f:
        f.write("round," + ",".join(names) + "\n")
        for i in range(len(tune["P"]["history"])):
            f.write(f"{i + 1}," + ",".join(f"{tune[c]['history'][i]:.5f}" for c in names) + "\n")
    sym = {"kp": "k_p", "ki": "k_i", "kd": "k_d", "q_e": "q_e", "q_v": "q_v", "q_i": "q_i", "k_att": "k_a", "k_rep": "k_r",
           "influence_radius": "r_0", "lam": r"\lambda", "eta": r"\eta", "phi": r"\phi"}
    rows = [[LABELS["P_tesis"], "$k_p=" + id_num(cfg["controllers"]["P_tesis"]["kp"], 2).replace(",", "{,}") + "$", id_num(tune["P_tesis"]["J"], 3)]]
    for c in names:
        g = ",\\ ".join(f"{sym[k]}={float(f'{v:.2g}'):g}".replace(".", "{,}") for k, v in tune[c]["gains"].items())
        rows.append([LABELS[c], f"${g}$", id_num(tune[c]["J"], 3)])
    table(OUT / "tabel_gain.tex", "lll", ["Kontroler", "Gain", "$J$"], rows)

    # kemiringan dan galat tunak
    f_tilt = lambda s, tracks, **k: max(S.get(s, tr, c, **k)["max_tilt_deg"] for c in CTRL for tr in tracks)
    macro |= {"tiltNominal": f"{f_tilt('nominal', TRAJ):.1f}", "tiltWind": f"{f_tilt('wind', ('straight', 'square'), wind_speed=8.0):.0f}"}
    dev = lambda deg: 100 * (np.tan(np.radians(deg)) / np.radians(deg) - 1)
    macro |= {"tanNominal": id_num(dev(f_tilt("nominal", TRAJ))), "tanWind": id_num(dev(f_tilt("wind", ("straight", "square"), wind_speed=8.0)), 0)}
    ideal = {**sc["nominal"], "latency_ms": 0.0, "jitter_ms": 0.0, "loss": 0.0}
    lg = run(cfg, "straight", [ideal], [0], "P_tesis")
    k = int(24 / lg["dt"])
    macro["lagSim"] = f"{100 * (lg['position'][k, 0, 0, 0] - lg['position'][k, 0, 0, 1] - 3**0.5 / 2):.0f}"

    # sweep
    for tr in ("straight", "sudden_stop"):
        for m, scale in (("rmse", 100), ("in_spec", 100), ("min_distance", 100)):
            for s in ("latency", "predict_latency"):
                sweep_csv(S, s, tr, "latency_ms", m, scale)
            sweep_csv(S, "loss_random", tr, "loss", m, scale, 100)
            sweep_csv(S, "loss_burst", tr, "loss", m, scale, 100)
    for tr in ("straight", "square"):
        for m, scale in (("rmse", 100), ("in_spec", 100), ("max_error", 100), ("max_tilt_deg", 1)):
            sweep_csv(S, "wind", tr, "wind_speed", m, scale)
    for m in ("rmse", "in_spec"):
        sweep_csv(S, "gps", "straight", "gps_std", m, 100)

    # kelompok batang: baris = kondisi, kolom = kontroler
    def bars(name, cells, metric, scale=100):
        with open(OUT / f"{name}.csv", "w") as f:
            f.write("i,label," + ",".join(f"{c.replace('_', '')},{c.replace('_', '')}ci" for c in CTRL) + "\n")
            for i, (label, s, tr, cond) in enumerate(cells):
                r = [S.get(s, tr, c, **cond) for c in CTRL]
                f.write(f"{i},{label}," + ",".join(f"{a[metric] * scale:.5g},{a[metric + '_ci'] * scale:.5g}" for a in r) + "\n")
    bars("bar_nominal", [(TRAJ[t], "nominal", t, {}) for t in TRAJ], "rmse")
    for m in ("rmse", "max_error"):
        bars(f"bar_outage_{m}", [(f"{TRAJ[t]} {o:g} s", s, t, {"outage_s": o}) for s in ("outage",)
                                 for t in ("straight", "sudden_stop") for o in (1.0, 3.0)], m)
        bars(f"bar_predict_outage_{m}", [(f"{TRAJ[t]} {o:g} s", "predict_outage", t, {"outage_s": o})
                                         for t in ("straight", "sudden_stop") for o in (1.0, 3.0)], m)
    bars("bar_combined", [(TRAJ[t], "combined", t, {}) for t in TRAJ], "rmse")
    bars("bar_combined_spec", [(TRAJ[t], "combined", t, {}) for t in TRAJ], "in_spec")
    bars("bar_combined_gps", [(TRAJ[t], "combined_gps", t, {}) for t in TRAJ], "rmse")
    for m, name in (("rmse", "bar_gust"), ("in_spec", "bar_gust_spec")):
        bars(name, [(TRAJ[t], "gust", t, {}) for t in ("straight", "square")], m)

    # tabel hasil: ukuran yang sama untuk semua kondisi
    val_of = lambda s_, t, m, scale=100, **k: [scale * S.get(s_, t, c, **k)[m] for c in CTRL]
    four = lambda r: [("RMSE (cm)", r("rmse"), 1, "min"), ("Error terbesar (cm)", r("max_error"), 1, "min"),
                      ("Waktu dalam batas (\\%)", r("in_spec"), 0, "max"), ("Jarak terdekat (cm)", r("min_distance"), 0, None)]
    base_row = ("RMSE pada ESP-NOW normal (cm)", val_of("nominal", "straight", "rmse"), 1, "min")
    CONDS = {"latency": ("latency", "straight", {"latency_ms": 500.0}), "hilang": ("loss_burst", "straight", {"loss": 0.6}),
             "putus": ("outage", "straight", {"outage_s": 3.0}), "berhenti": ("nominal", "sudden_stop", {}),
             "angin": ("wind", "straight", {"wind_speed": 8.0}), "gust": ("gust", "straight", {}),
             "gabungan": ("combined", "straight", {}), "gps": ("gps", "straight", {"gps_std": 0.25})}
    for name, (s_, t, k) in CONDS.items():
        rows = four(lambda m: val_of(s_, t, m, **k))
        if name == "berhenti":
            rows.append(("Maju melewati posisi (cm)$^*$", passing("sudden_stop", 4.0), 1, "min"))
        ctrl_table(OUT / f"banding_{name}.tex", [[base_row], rows])
    ctrl_table(OUT / "banding_normal.tex", [
        [(f"RMSE {TRAJ[t].lower()}, {label} (cm)", val_of(s_, t, "rmse"), 1, "min")
         for s_, label in (("ideal", "sempurna"), ("nominal", "normal"))] for t in TRAJ]
        + [four(lambda m: val_of("nominal", "straight", m))[1:] + [
            ("Kekasaran perintah (m/s$^2$)", val_of("nominal", "straight", "roughness", 1), 2, "min")]])
    pr = lambda s_, t, m: val_of(s_, t, m, latency_ms=500.0)
    a, b = pr("latency", "straight", "rmse"), pr("predict_latency", "straight", "rmse")
    ctrl_table(OUT / "banding_prediksi.tex", [
        [("RMSE tanpa prediksi (cm)", a, 1, "min"), ("RMSE dengan prediksi (cm)", b, 1, "min"),
         ("Perubahan RMSE (\\%)", [f"$-${100 * (1 - y / x):.0f}" for x, y in zip(a, b)], 0, None)],
        [("Jarak terdekat tanpa prediksi (cm)", pr("latency", "sudden_stop", "min_distance"), 0, None),
         ("Jarak terdekat dengan prediksi (cm)", pr("predict_latency", "sudden_stop", "min_distance"), 0, None)]])
    ph = phases("nominal_lurus", 8.0)
    ctrl_table(OUT / "banding_waktu.tex", [[
        ("Mulai jalan: error terbesar (cm)", ph["start"], 1, "min"), ("Melaju tetap: error rata-rata (cm)", ph["steady"], 1, "min"),
        ("Berhenti: maju melewati posisi (cm)", passing("nominal_lurus", 8.0), 1, "min"),
        ("Sudut di leader terkecil (batas \\ang{50})", ph["low"], 0, None), ("Sudut di leader terbesar (batas \\ang{70})", ph["high"], 0, None)]])
    for c, x, y in zip(CTRL, ph["steady"], passing("nominal_lurus", 8.0)):
        tag = {"P_tesis": "Pt"}.get(c, c)
        macro |= {f"tetap{tag}": id_num(x), f"lewat{tag}": id_num(y)}

    a = cfg["controllers"]["APF"]
    with open(OUT / "tolakan.csv", "w") as f:
        f.write("d,v\n")
        for d in np.arange(0.4, 1.101, 0.01):
            f.write(f"{100 * d:.0f},{max(0.0, a['k_rep'] * (1 / d - 1 / a['influence_radius'])) / d**2:.6f}\n")

    # titik pecah
    def cell(s, t, key, c, fmt, which):
        n = S.get("nominal", t, c)
        if max(n["broken_" + w] for w in which) > 0.5:
            return "sejak awal"
        x = breaking_level(S, s, t, key, c, which)
        return "bertahan" if x is None else fmt(x)
    spec = [("latency", "straight", "latency_ms", lambda x: f"{x:g} ms"), ("latency", "sudden_stop", "latency_ms", lambda x: f"{x:g} ms"),
            ("loss_burst", "straight", "loss", lambda x: f"{100 * x:.0f}\\%"), ("loss_burst", "sudden_stop", "loss", lambda x: f"{100 * x:.0f}\\%"),
            ("outage", "straight", "outage_s", lambda x: f"{x:g} s"), ("wind", "square", "wind_speed", lambda x: f"{x:g} m/s")]
    names = ["Latency, lurus", "Latency, berhenti mendadak", "Paket hilang, lurus", "Paket hilang, berhenti mendadak",
             "Komunikasi putus, lurus", "Angin konstan, persegi"]
    head = lambda text: (rf"\multicolumn{{{len(CTRL) + 1}}}{{@{{}}l}}{{\key{{{text}}}}}\\[0.3mm] " , None)
    grp = lambda which, text: [((head(text)[0] if i == 0 else "") + n, [cell(s, t, k, c, f, (which,)) for c in CTRL], 0, None)
                               for i, (n, (s, t, k, f)) in enumerate(zip(names, spec))]
    ctrl_table(OUT / "banding_pecah.tex", [grp("angle", r"Batas sudut $\pm$\ang{10}"), grp("side", r"Batas sisi $\pm$50 cm")])
    # kalimat batas sisi: disusun dari data, bukan ditulis tetap
    side = {(s, t, k): {c: breaking_level(S, s, t, k, c, ("side",)) for c in CTRL} for s, t, k, _ in spec}
    out3 = set(side["outage", "straight", "outage_s"].values())
    others = {(k[0], c): v for k, d in side.items() if k[0] != "outage" for c, v in d.items() if v is not None}
    assert out3 == {3.0} and set(others) == {("latency", "P_tesis"), ("wind", "SMC")}, (out3, others)
    assert all(q["broken_distance"] == 0 for q in S.rows if q["gps_std"] == 0)
    gp = [100 * S.get("gps", "straight", c, gps_std=0.25)["rmse"] for c in CTRL]
    macro |= {"gpsMin": f"{min(gp):.0f}", "gpsMaks": f"{max(gp):.0f}"}
    big = {c: 100 * S.get("gps", "straight", c, gps_std=1.27)["rmse"] for c in CTRL}
    macro |= {"gpsBesarSMC": f"{big['SMC']:.0f}", "gpsBesarMin": f"{min(v for c, v in big.items() if c != 'SMC'):.0f}"}

    # prediksi: P dan LQR, tanpa dan dengan
    for t in ("straight", "sudden_stop"):
        for m in ("rmse", "min_distance"):
            with open(OUT / f"prediksi_{t}_{m}.csv", "w") as f:
                f.write("x,P,Ppred,LQR,LQRpred,PID,PIDpred\n")
                for x in S.levels("latency", t, "latency_ms"):
                    f.write(f"{x:g}," + ",".join(f"{100 * S.get(k, t, c, latency_ms=x)[m]:.4g}" for c in ("P", "LQR", "PID")
                                                  for k in ("latency", "predict_latency")) + "\n")
    ab = json.loads((ROOT / "results" / "ablation.json").read_text())
    for name, tag in (("P", "P"), ("P_ff", "Pff"), ("LQR", "LQR"), ("P_tesis", "Pt"), ("P_tesis_ff", "Ptff")):
        macro |= {f"ablNom{tag}": id_num(100 * ab[name]["nominal"]), f"ablLat{tag}": id_num(100 * ab[name]["latency500"]),
                  f"ablTunda{tag}": id_num(100 * ab[name]["nominal_slow"]), f"ablAkhir{tag}": id_num(100 * ab[name]["nominal_slow_final"])}

    # waktu tunda respons drone: gain tetap, lalu gain yang ditala ulang
    sens = json.loads((ROOT / "results" / "sensitivity.json").read_text())
    ret = json.loads((ROOT / "results" / "retune_delay.json").read_text())
    pick = lambda d, c, lat="normal": next(r for r in sens if (r["dead_time"], r["controller"], r["latency"]) == (d, c, lat))
    for m in ("rmse", "in_spec"):
        with open(OUT / f"tunda_{m}.csv", "w") as f:
            f.write("x," + ",".join(c.replace("_", "") for c in CTRL) + "\n")
            for d in sorted({r["dead_time"] for r in sens}):
                f.write(f"{d:g}," + ",".join(f"{100 * pick(d, c)[m]:.4g}" for c in CTRL) + "\n")
    d = ret["dead_time"]
    new = ret["controllers"]
    old_of = lambda m, x=d: [100 * pick(x, c)[m] for c in CTRL]
    new_of = lambda m: [100 * new[c]["normal"][m] for c in CTRL]
    ctrl_table(OUT / "banding_tunda.tex", [[base_row], four(old_of) + [("Error di akhir pengujian (cm)", old_of("final_error"), 1, "min")]])
    ctrl_table(OUT / "banding_tala_ulang.tex", [
        [(f"{label}, gain {g}{unit}", f(m), n, best) for g, f in (("lama", old_of), ("baru", new_of))]
        for label, unit, m, n, best in (("RMSE", " (cm)", "rmse", 1, "min"), ("Waktu dalam batas", " (\\%)", "in_spec", 0, "max"),
                                        ("Jarak terdekat", " (cm)", "min_distance", 0, None), ("Error akhir", " (cm)", "final_error", 1, "min"))])
    two = lambda v: float(f"{v:.2g}")
    gains = lambda c, g: "\\ ".join(f"${sym[k]}={two(v):g}$".replace(".", "{,}") for k, v in g.items())
    table(OUT / "tabel_gain_baru.tex", "lll", ["", "gain lama", "gain baru"],
          [[LABELS[c], gains(c, {k: cfg["controllers"][c][k] for k in new[c]["gains"]}), gains(c, new[c]["gains"])]
           for c in CTRL if c != "P_tesis"])
    for c in CTRL:
        tag = {"P_tesis": "Pt"}.get(c, c)
        macro |= {f"tundaRmse{tag}": id_num(100 * pick(d, c)["rmse"]), f"tundaBaru{tag}": id_num(100 * new[c]["normal"]["rmse"]),
                  f"tundaAkhir{tag}": id_num(100 * pick(d, c)["final_error"])}
    rows = [("ESP-NOW normal", "nominal", "straight", {}), ("Leader berhenti mendadak", *CONDS["berhenti"]), ("Latency 500 ms", *CONDS["latency"]),
            ("Paket hilang 60\\%, berkelompok", *CONDS["hilang"]), ("Komunikasi putus 3 s", *CONDS["putus"]), ("Angin konstan 8 m/s", *CONDS["angin"]),
            ("Gust 2--4 m/s", *CONDS["gust"]), ("Gabungan: latency, hilang, gust", *CONDS["gabungan"]), ("Error GPS 25 cm", *CONDS["gps"])]
    rows = [(n, val_of(s_, t, "rmse", **k), 1, "min") for n, s_, t, k in rows] + [(f"Drone lambat {id_num(d, 2)} s, ditala ulang", new_of("rmse"), 1, "min")]
    ctrl_table(OUT / "banding_semua.tex", [rows])
    mean = {"ESP-NOW normal": "pemakai kecepatan leader paling teliti", "Latency 500 ms": "semua tertinggal, tidak berosilasi",
            "Paket hilang 60\\%, berkelompok": "hampir tidak terasa pada 50 Hz", "Komunikasi putus 3 s": "semua rusak, SMC paling lama pulih",
            "Angin konstan 8 m/s": "tertahan; SMC lambat pulih", "Gust 2--4 m/s": "di persegi, LQR dan SMC terbaik",
            "Gabungan: latency, hilang, gust": "di persegi, LQR dan SMC terbaik", "Error GPS 25 cm": "posisi lebih menentukan",
            f"Drone lambat {id_num(d, 2)} s, ditala ulang": "gain lama: P, PID, APF berosilasi"}
    short = {"Paket hilang 60\\%, berkelompok": "Hilang 60\\%", "Komunikasi putus 3 s": "Putus 3 s", "Angin konstan 8 m/s": "Angin 8 m/s", "Gust 2--4 m/s": "Gust",
             "Gabungan: latency, hilang, gust": "Gabungan", "Error GPS 25 cm": "GPS 25 cm", f"Drone lambat {id_num(d, 2)} s, ditala ulang": "Drone lambat"}
    lines = []
    for n, v, *_ in rows:
        if n in mean:
            top = min(round(q, 1) for q in v)
            lines.append(" & ".join([short.get(n, n)] + [f"\\textbf{{{id_num(q)}}}" if round(q, 1) == top else id_num(q) for q in v] + [mean[n]]) + r" \\")
    # umur data ESP-NOW dan akibatnya
    age = json.loads((ROOT / "results" / "data_age.json").read_text())
    base = {c: S.get("ideal", "straight", c)["rmse"] for c in CTRL}
    add = lambda s, **k: [100 * (S.get(s, "straight", c, **k)["rmse"] - base[c]) for c in CTRL]
    span = lambda v, n=0: f"{id_num(min(v), n)}--{id_num(max(v), n)}"
    body = []
    for name, key, v, n, why in (
            ("Normal", "nominal", add("nominal"), 1, "paket baru datang tiap 20 ms"),
            ("Paket hilang 60\\%", "loss", add("loss_burst", loss=0.6), 1, "paket berikutnya segera menggantikan"),
            ("Latency 100 ms", "latency100", add("latency", latency_ms=100.0), 1, "terlambat, tetapi leader belum jauh"),
            ("Latency 500 ms", "latency500", add("latency", latency_ms=500.0), 0, "semua data terlambat setengah detik"),
            ("Putus 3 s", "outage3", add("outage", outage_s=3.0), 0, "tidak ada data baru, leader terus melaju")):
        a, w = age[key], "worst_cm" if key == "outage3" else "mean_cm"
        ms = a[w] / 100 / cfg["base"]["leader"]["speed"] * 1000
        body.append(f"{name} & {round(ms, -1) if ms > 1000 else ms:.0f} & {id_num(a[w], 1 if a[w] < 10 else 0)} & {span(v, n)} & {why} " + r"\\")
    (OUT / "baris_umur.tex").write_text("Sempurna & 0 & 0 & 0 & pembanding \\\\\n" + "\n".join(body) + "\n\\bottomrule\n")
    lima, tot = add("latency", latency_ms=500.0), age["p_tesis_total_cm"]["latency500"]
    basi = age["latency500"]["mean_cm"]
    macro |= {"umurLimaMin": id_num(min(lima), 0), "umurLimaMaks": id_num(max(lima), 0),
              "akarTotal": f"{tot:.2f}", "akarKontroler": f"{tot - basi:.2f}", "akarTotalCm": id_num(tot, 0),
              "akarKontrolerCm": id_num(tot - basi, 0), "akarDataCm": id_num(basi, 0),
              "predLimaLQR": id_num(100 * S.get("predict_latency", "straight", "LQR", latency_ms=500.0)["rmse"]),
              "gustLurusLQR": id_num(100 * S.get("gust", "straight", "LQR")["rmse"]),
              "putusMin": f"{100 * min(S.get('outage', 'straight', c, outage_s=3.0)['rmse'] for c in CTRL):.0f}"}
    (OUT / "baris_kesimpulan.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")
    macro["nKondisi"] = str(len(rows))
    for i, c in enumerate(CTRL):
        macro["terbaik" + {"P_tesis": "Pt"}.get(c, c)] = str(sum(round(r[1][i], 1) == min(round(v, 1) for v in r[1]) for r in rows))

    # SMC: dua hasil penalaan
    lim = json.loads((ROOT / "results" / "smc_limit.json").read_text())
    x, y = lim["menang"], lim["kedua"]
    macro |= {"smcBatasA": f"{100 * x['limit']:.0f}", "smcBatasB": f"{100 * y['limit']:.0f}",
              "smcAnginA": id_num(100 * x["rmse"]["wind"]), "smcAnginB": id_num(100 * y["rmse"]["wind"])}
    pair = lambda f: [f(x), f(y)]
    table(OUT / "tabel_smc.tex", "lrr", ["", "SMC dipakai", "SMC pembanding"],
          [["Biaya penalaan $J$"] + pair(lambda q: id_num(q["J"], 4)), ["Dorongan koreksi maksimum"] + pair(lambda q: f"{100 * q['limit']:.0f} cm/s")]
          + [[f"RMSE {n} (cm)"] + pair(lambda q: id_num(100 * q["rmse"][k])) for k, n in (
              ("nominal", "ESP-NOW normal"), ("latency", "latency 500 ms"), ("gust", "gust"), ("combined", "gabungan"),
              ("wind", "angin 8 m/s"), ("outage", "putus 3 s"), ("gps", "error GPS 1,27 m"))])
    windy = {**sc["nominal"], "wind_speed": 8.0}
    logs = [run(cfg, "straight", [windy], [0], c, g) for c, g in (("SMC", x["gains"]), ("SMC", y["gains"]), ("LQR", None))]
    e = [100 * np.linalg.norm(q["position"][..., 1:] - q["position"][..., :1] - q["offset"][None, :, None, :], axis=1).max(-1)[:, 0] for q in logs]
    with open(OUT / "waktu_smc.csv", "w") as f:
        f.write("t,menang,kedua,LQR\n")
        for i in range(int(6 / 0.02), len(logs[0]["t"]), 8):
            f.write(f"{logs[0]['t'][i] - 6:.2f}," + ",".join(f"{q[i]:.2f}" for q in e) + "\n")
    macro["apfTolak"] = id_num(100 * cfg["controllers"]["APF"]["k_rep"] * (1 / 0.5 - 1 / cfg["controllers"]["APF"]["influence_radius"]) / 0.25)
    macro["dminNormalAPF"] = f"{100 * min(S.get('nominal', t, 'APF')['min_distance'] for t in TRAJ):.0f}"
    macro |= {"tundaKpBaru": id_num(ret["controllers"]["P"]["gains"]["kp"], 2), "tundaDetik": id_num(d, 2)}
    worst = lambda c: max(r["final_error"] for r in sens if r["controller"] == c and r["latency"] == "normal" and r["dead_time"] >= 0.22)
    macro |= {f"tundaAkhirMaks{c}": id_num(100 * worst(c), 0 if c != "LQR" else 1) for c in ("P", "PID", "LQR")}
    macro |= {f"lqrK{n}": id_num(abs(k), 2) for n, k in zip(("e", "v", "i"), ab["K"])}
    g = cfg["controllers"]
    macro |= {"kpTala": id_num(g["P"]["kp"], 2), "kpPV": id_num(g["PV"]["kp"], 2), "kaTala": id_num(g["APF"]["k_att"], 2), "apfRadius": id_num(100 * g["APF"]["influence_radius"], 0),
              "pidKp": id_num(g["PID"]["kp"], 2), "pidKi": id_num(g["PID"]["ki"], 2), "pidKd": id_num(g["PID"]["kd"], 3)}
    normal = [S.get("nominal", t, "P")["min_distance"] for t in TRAJ]
    macro["dminNormalP"] = f"{100 * min(normal):.0f}"
    macro["bedaApfP"] = id_num(max(abs(100 * (S.get(q["scenario"], q["trajectory"], "APF", **{k: q[k] for k in (
        "latency_ms", "loss", "burst_mean_packets", "outage_s", "wind_speed", "gust", "gps_std", "predict")})["rmse"] - q["rmse"]))
        for q in S.rows if q["controller"] == "P" and q["gps_std"] == 0), 2)

    # deret waktu galat (dari pengujian yang sama dengan GIF)
    for name in ("nominal_lurus", "outage", "sudden_stop", "latency", "combined"):
        z = np.load(ROOT / "results" / "gifs" / f"{name}.npz")
        p, t = z["position"].astype(float), z["t"]
        off = lg["offset"]
        e = 100 * np.linalg.norm(p[..., 1:] - p[..., :1] - off[None, None], axis=2).max(-1)
        with open(OUT / f"waktu_{name}.csv", "w") as f:
            f.write("t," + ",".join(c.replace("_", "") for c in z["controllers"]) + "\n")
            for i in range(int(5 / 0.02), len(t), 8):
                f.write(f"{t[i] - 6:.2f}," + ",".join(f"{x:.2f}" for x in e[:, i]) + "\n")

    # makro angka untuk kalimat: \rmse{skenario}{lintasan}{kontroler} dst. lewat nama tetap
    val = {}
    for c in CTRL:
        n = {"P_tesis": "Pt", "P": "P", "PID": "PID", "LQR": "LQR", "APF": "APF", "PV": "PV", "SMC": "SMC"}[c]
        g = lambda s, t, m="rmse", scale=100, d=1, **k: id_num(scale * S.get(s, t, c, **k)[m], d)
        val |= {f"nomLurus{n}": g("nominal", "straight"), f"nomPersegi{n}": g("nominal", "square"), f"nomStop{n}": g("nominal", "sudden_stop"),
                f"latLima{n}": g("latency", "straight", latency_ms=500.0), f"latSatu{n}": g("latency", "straight", latency_ms=1000.0),
                f"latSeratus{n}": g("latency", "straight", latency_ms=100.0), f"latNol{n}": g("latency", "straight", latency_ms=0.0),
                f"prLima{n}": g("predict_latency", "straight", latency_ms=500.0),
                f"prStopLima{n}": g("predict_latency", "sudden_stop", latency_ms=500.0), f"latStopLima{n}": g("latency", "sudden_stop", latency_ms=500.0),
                f"prStopSatu{n}": g("predict_latency", "sudden_stop", latency_ms=1000.0), f"latStopSatu{n}": g("latency", "sudden_stop", latency_ms=1000.0),
                f"lossEnam{n}": g("loss_random", "straight", loss=0.6), f"burstEnam{n}": g("loss_burst", "straight", loss=0.6),
                f"lossSembilan{n}": g("loss_random", "straight", loss=0.9), f"burstDelapan{n}": g("loss_burst", "straight", loss=0.8),
                f"putusRmse{n}": g("outage", "straight", outage_s=3.0),
                f"putusTiga{n}": g("outage", "straight", "max_error", outage_s=3.0), f"putusSatu{n}": g("outage", "straight", "max_error", outage_s=1.0),
                f"angin{n}": g("wind", "straight", wind_speed=8.0), f"anginNol{n}": g("wind", "straight", wind_speed=1.0),
                f"gust{n}": g("gust", "square"), f"gab{n}": g("combined", "square"), f"gabLurus{n}": g("combined", "straight"),
                f"gabSpec{n}": g("combined", "straight", "in_spec", d=0),
                f"specNom{n}": g("nominal", "straight", "in_spec", d=0),
                f"dminStop{n}": g("nominal", "sudden_stop", "min_distance", d=0), f"dminGab{n}": g("combined", "sudden_stop", "min_distance", d=0),
                f"gpsSatu{n}": g("gps", "straight", gps_std=1.27), f"gpsKecil{n}": g("gps", "straight", gps_std=0.25),
                f"dminLat{n}": g("latency", "sudden_stop", "min_distance", d=0, latency_ms=500.0),
                f"dminPr{n}": g("predict_latency", "sudden_stop", "min_distance", d=0, latency_ms=500.0),
                f"gustLurus{n}": g("gust", "straight"), f"gabStop{n}": g("combined", "sudden_stop"),
                f"gabSpecPersegi{n}": g("combined", "square", "in_spec", d=0),
                f"putusStop{n}": g("outage", "sudden_stop", "max_error", outage_s=3.0),
                f"specLat{n}": g("latency", "straight", "in_spec", d=0, latency_ms=500.0),
                f"nomMaks{n}": g("nominal", "straight", "max_error"), f"stopMaks{n}": g("nominal", "sudden_stop", "max_error"),
                f"kasar{n}": g("nominal", "straight", "roughness", 1, 2), f"kasarGab{n}": g("combined", "straight", "roughness", 1, 2)}
    macro |= val
    (OUT / "angka.tex").write_text("% dibuat oleh scripts/export_slides.py, jangan diedit\n"
                                   + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macro.items()))
    rows = []
    for n in GIFS:
        z = np.load(ROOT / "results" / "gifs" / f"{n}.npz")
        rows.append([f"\\texttt{{{n.replace('_', chr(92) + '_')}.gif}}", GIFS[n][0].replace('%', chr(92) + '%').replace('2-4', '2--4'), TRAJ[GIFS[n][1]].lower(), str(int(z["seed"]))])
    table(OUT / "tabel_gif.tex", "lllr", ["Berkas", "Kondisi", "Lintasan", "Ulangan"], rows)
    print(f"{len(macro)} makro, {len(list(OUT.glob('*.csv')))} CSV")


if __name__ == "__main__":
    main()
