"""Membuat GIF (results/gifs/) dan potongan frame untuk slide (slides/figures/film_*.pdf).

Semua digambar dari posisi hasil simulasi. Seed yang ditampilkan adalah yang RMSE rata-ratanya
paling dekat median, bukan yang paling bagus.
"""
import csv
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from formation.config import load  # noqa: E402
from formation.controllers import LABELS  # noqa: E402
from formation.geometry import shape  # noqa: E402
from formation.simulator import run  # noqa: E402

COLOR = {"P_tesis": "#7a7a7a", "P": "#257de0", "PID": "#f47230", "LQR": "#00b894", "APF": "#6a4ce2",
         "PV": "#c2185b", "SMC": "#7b8f00"}
INK, MUTED, GRID, BAD = "#191919", "#666666", "#e6e6e6", "#c62828"
ALL = list(LABELS)
# nama: (judul, lintasan, skenario, perubahan, [(kontroler, prediksi)], waktu potongan slide)
GIFS = {
    "nominal_lurus": ("Kanal ESP-NOW normal", "straight", "nominal", {}, None),
    "nominal_persegi": ("Kanal ESP-NOW normal", "square", "nominal", {}, None),
    "latency": ("Latency 500 ms", "straight", "latency", {"latency_ms": 500}, None),
    "loss": ("Paket hilang 60%, berkelompok", "straight", "loss_burst", {"loss": 0.6}, None),
    "outage": ("Komunikasi putus 3 detik", "straight", "outage", {"outage_s": 3.0}, None),
    "sudden_stop": ("Leader berhenti mendadak", "sudden_stop", "nominal", {}, None),
    "wind": ("Angin konstan 8 m/s dari utara", "straight", "wind", {"wind_speed": 8.0}, None),
    "gust": ("Gust 2-4 m/s", "square", "gust", {}, None),
    "combined": ("Latency 100 ms + paket hilang 30% + gust", "square", "combined", {}, None),
    "prediksi": ("Latency 500 ms, tanpa dan dengan prediksi", "straight", "latency", {"latency_ms": 500},
                 [("P", False), ("P", True), ("LQR", False), ("LQR", True)]),
}
SPEED, FPS = 2.0, 10           # diputar 2x lebih cepat


def median_seed(scenario, trajectory, change):
    with open(ROOT / "results" / "runs.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["scenario"] == scenario and r["trajectory"] == trajectory
                and all(abs(float(r[k]) - v) < 1e-9 for k, v in change.items())]
    seeds = sorted({int(r["seed"]) for r in rows})
    mean = np.array([np.mean([float(r["rmse"]) for r in rows if int(r["seed"]) == s]) for s in seeds])
    return seeds[int(np.argmin(np.abs(mean - np.median(mean))))]


def simulate(name):
    cfg = load()
    title, trajectory, scenario, change, panels = GIFS[name]
    seed = median_seed(scenario, trajectory, change)
    sc = cfg["scenarios"]
    cond = {**sc["nominal"], **sc["scenarios"][scenario].get("set", {}), **change}
    logs = []
    for ctrl, predict in panels or [(c, False) for c in ALL]:
        logs.append((ctrl, predict, run(cfg, trajectory, [{**cond, "predict": predict}], [seed], ctrl)))
    return cfg, title, trajectory, seed, cond, logs


def setup(trajectory, n, title):
    if trajectory == "square":
        xl, yl, cols = (-1.5, 4.6), (-1.0, 4.9), n
        fig, axes = plt.subplots(1, cols, figsize=(1.75 * cols, 2.55), dpi=100)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.76, bottom=0.10, wspace=0.05)
    else:
        xl, yl = ((-1.5, 8.6) if trajectory == "straight" else (-1.5, 4.7)), (-0.85, 0.85)
        w = 9.0 if trajectory == "straight" else 7.4
        h = w * 0.98 * (yl[1] - yl[0]) / (xl[1] - xl[0])
        fig, axes = plt.subplots(n, 1, figsize=(w, (h + 0.27) * n + 0.85), dpi=100)
        H = (h + 0.27) * n + 0.85
        fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.78 / H, bottom=0.3 / H, hspace=0.27 / h)
    fig.suptitle(title, x=0.012, y=0.99, ha="left", va="top", fontsize=12, color=INK, weight="bold")
    return fig, np.atleast_1d(axes), xl, yl


def draw(ax, log, k, ctrl, predict, cfg, xl, yl, trail=True, label=True):
    """Tampak atas: utara ke kanan, timur ke bawah."""
    ax.clear()
    ax.set(xlim=xl, ylim=yl[::-1], aspect="equal")
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_axisbelow(True)
    ax.set_xticks(np.arange(np.ceil(xl[0]), xl[1]), minor=False)
    ax.set_yticks(np.arange(np.ceil(yl[0]), yl[1]), minor=False)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    p, off, c = log["position"][:, :, 0], log["offset"], COLOR[ctrl]
    lead, left, right = p[k, :, 0], p[k, :, 1], p[k, :, 2]
    if trail:
        ax.plot(*p[:k + 1, :, 0].T, color="#b5b5b5", lw=1)
        for i in (1, 2):
            ax.plot(*p[:k + 1, :, i].T, color=c, lw=1.2, alpha=0.45)
    want = np.stack([lead, lead + off[:, 0], lead + off[:, 1], lead])
    ax.plot(*want.T, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.plot(*np.stack([lead, left, right, lead]).T, color=c, lw=1.8)
    ax.plot(*np.stack([left, right]).T, "o", color=c, ms=8, mec="white", mew=1.2)
    ax.plot(*lead, "o", color=INK, ms=8, mec="white", mew=1.2)
    ax.plot(*log["known_leader"][k].mean(1), "x", color=INK, ms=7, mew=1.4)
    crit = cfg["base"]["criteria"]
    sides, inner, bearing = shape(lead, left, right)
    bad = (np.abs(sides - 1).max() > crit["side_tol"] or np.abs(inner - 60).max() > crit["angle_tol_deg"]
           or np.abs(bearing - 30).max() > crit["angle_tol_deg"] or sides.min() < crit["min_distance"])
    err = np.linalg.norm(p[k, :, 1:] - lead[:, None] - off, axis=0).max()
    name = LABELS[ctrl] + (" + prediksi" if predict else "")
    if label:
        ax.set_title(name, loc="left", fontsize=9.5, color=INK, pad=3)
        narrow = xl[1] - xl[0] < yl[1] - yl[0] + 1          # panel persegi: nama dan peringatan tidak muat sebaris
        ax.set_title(f"{100 * err:.0f} cm" + ("  LEWAT BATAS" if bad and not narrow else ""), loc="right", fontsize=9,
                     color=BAD if bad else MUTED, pad=3)
        if bad and narrow:
            ax.text(0.5, 0.5, "LEWAT\nBATAS", transform=ax.transAxes, ha="center", va="center", fontsize=8.5, color=BAD)
    return err, bad


def status(log, cond, t):
    start, length = log["outage"]
    note = f"t = {t - log['t_start']:4.1f} s"
    if length[0] > 0 and start <= t < start + length[0]:
        note += "   KOMUNIKASI PUTUS"
    return note


KEY = "hitam: leader   ×: posisi leader menurut follower   garis putus-putus: formasi yang diinginkan   angka: error terbesar"


def make(name):
    cfg, title, trajectory, seed, cond, logs = simulate(name)
    ref = logs[0][2]
    t = ref["t"]
    first = int(round((ref["t_start"] - 1) / ref["dt"]))
    step = int(round(SPEED / FPS / ref["dt"]))
    frames_k = list(range(first, len(t), step))
    fig, axes, xl, yl = setup(trajectory, len(logs), title)
    note = fig.text(0.988, 0.985, "", ha="right", va="top", fontsize=10, color=MUTED)
    fig.text(0.012, 0.008, KEY + f"   (seed {seed}, 2x lebih cepat)", ha="left", va="bottom",
             fontsize=7.0 if trajectory == "sudden_stop" else 7.6, color=MUTED)
    images = []
    for k in frames_k:
        for ax, (ctrl, predict, log) in zip(axes, logs):
            draw(ax, log, k, ctrl, predict, cfg, xl, yl)
        note.set_text(status(ref, cond, t[k]))
        note.set_color(BAD if "PUTUS" in note.get_text() else MUTED)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    mid = images[len(images) // 2].quantize(96, dither=Image.Dither.NONE)
    images = [im.quantize(palette=mid, dither=Image.Dither.NONE) for im in images]
    out = ROOT / "results" / "gifs" / f"{name}.gif"
    images[0].save(out, save_all=True, append_images=images[1:], duration=int(1000 / FPS), loop=0, optimize=False)
    np.savez_compressed(ROOT / "results" / "gifs" / f"{name}.npz", t=t, frames=np.array(frames_k), seed=seed,
                        controllers=[c + ("+prediksi" if p else "") for c, p, _ in logs],
                        position=np.stack([lg["position"][:, :, 0] for *_, lg in logs]).astype("f4"),
                        known=np.stack([lg["known_leader"] for *_, lg in logs]).astype("f4"))
    film(name, cfg, trajectory, logs)
    return name, seed, len(images), out.stat().st_size / 1e6


def film(name, cfg, trajectory, logs):
    """Beberapa saat dalam satu gambar: baris = kontroler, kolom = waktu; pandangan mengikuti leader."""
    ref = logs[0][2]
    t0, end = ref["t_start"], ref["t"][-1]
    if ref["outage"][1][0] > 0:
        o = ref["outage"][0]
        times = [o - 1, o + 1.5, o + 2.9, o + 6]
    elif trajectory == "sudden_stop":
        stop = ref["outage"][0] + 0.5
        times = [stop - 1, stop + 0.5, stop + 1.5, stop + 4]
    elif trajectory == "square":
        leg = (end - 6 - t0) / 4
        times = [t0 + leg / 2, t0 + leg + 1.5, t0 + 2 * leg + 1.5, t0 + 3.5 * leg]
    else:
        times = [t0 + 1, t0 + 6, t0 + 15, end - 0.1]
    show = logs
    fig, axes = plt.subplots(len(times), len(show), figsize=(1.75 * len(show), 1.28 * len(times)))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.935, bottom=0.005, wspace=0.04, hspace=0.04)
    for j, (ctrl, predict, log) in enumerate(show):
        for i, tm in enumerate(times):
            k = int(round(tm / log["dt"]))
            c = log["position"][k, :, 0, 0]
            ax = axes[i, j]
            _, bad = draw(ax, log, k, ctrl, predict, cfg, (c[0] - 1.75, c[0] + 0.55), (c[1] - 0.8, c[1] + 0.8), label=False)
            err = np.linalg.norm(log["position"][k, :, 0, 1:] - c[:, None] - log["offset"], axis=0).max()
            ax.text(0.97, 0.05, f"{100 * err:.0f} cm", transform=ax.transAxes, ha="right", fontsize=13,
                    color=BAD if bad else INK)
            if i == 0:
                ax.set_title(LABELS[ctrl] + (" + prediksi" if predict else ""), fontsize=14, color=INK, pad=4)
            if j == 0:
                ax.set_ylabel(f"{tm - t0:.0f} s", fontsize=13, color=INK, rotation=0, ha="right", va="center", labelpad=4)
    fig.savefig(ROOT / "slides" / "figures" / f"film_{name}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    names = sys.argv[1:] or list(GIFS)
    (ROOT / "results" / "gifs").mkdir(parents=True, exist_ok=True)
    (ROOT / "slides" / "figures").mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(min(5, len(names))) as pool:
        for name, seed, n, size in pool.imap_unordered(make, names):
            print(f"{name:<18} seed {seed:>2}  {n} frame  {size:.1f} MB", flush=True)
