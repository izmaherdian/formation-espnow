"""Ukuran kinerja, dihitung dari posisi SEBENARNYA (bukan posisi GPS)."""
import numpy as np

from .geometry import shape

LIMITS = ("side", "angle", "distance")


def longest_run(flag):
    """Panjang deret True terpanjang sepanjang sumbu waktu (sumbu 0)."""
    run, best = np.zeros(flag.shape[1:], int), np.zeros(flag.shape[1:], int)
    for row in flag:
        run = np.where(row, run + 1, 0)
        best = np.maximum(best, run)
    return best


def evaluate(log, base):
    """log: hasil simulator.run. Mengembalikan dict array (B,)."""
    c, dt = base["criteria"], log["dt"]
    keep = log["t"] >= log["t_start"] - 1e-9
    p = log["position"][keep]                       # (K, 2, B, 3): leader, kiri, kanan
    lead, left, right = (np.moveaxis(p[..., i], 1, 0) for i in range(3))
    off = log["offset"]
    err = np.stack([left - lead - off[:, 0, None, None], right - lead - off[:, 1, None, None]])   # (2 f, 2, K, B)
    dist = np.sqrt((err**2).sum(1))                 # (2 f, K, B)
    sides, inner, bearing = shape(lead, left, right)
    dev_side = np.abs(sides - base["formation"]["side"]).max(0)
    dev_angle = np.maximum(np.abs(inner - 60).max(0), np.abs(bearing - base["formation"]["half_angle_deg"]).max(0))
    hold = int(round(c["min_hold"] / dt))
    bad = {"side": dev_side > c["side_tol"], "angle": dev_angle > c["angle_tol_deg"],
           "distance": sides < c["min_distance"]}
    bad["distance"] = bad["distance"].any(0)
    dv = np.diff(log["command"][keep], axis=0) / dt
    B = p.shape[2]
    accel = (dv**2).sum(1).reshape(len(dv), 2, B)
    out = {"rmse": np.sqrt((dist**2).mean((0, 1))), "rmse_left": np.sqrt((dist[0]**2).mean(0)),
           "rmse_right": np.sqrt((dist[1]**2).mean(0)), "max_error": dist.max((0, 1)),
           "final_error": dist[:, -1].max(0),
           "max_side_dev": dev_side.max(0), "max_angle_dev": dev_angle.max(0), "min_distance": sides.min((0, 1)),
           "roughness": np.sqrt(accel.mean((0, 1))), "max_tilt_deg": np.degrees(log["max_tilt"])}
    for name in LIMITS:
        out[f"broken_{name}"] = longest_run(bad[name]) >= hold
    out["in_spec"] = 1 - (bad["side"] | bad["angle"] | bad["distance"]).mean(0)
    return out
