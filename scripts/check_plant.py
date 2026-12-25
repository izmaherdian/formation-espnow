"""Step response kecepatan: dinamika nonlinear vs model linear, integral aktif vs nonaktif."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from formation.plant import Drones  # noqa: E402
from formation.wind import Wind  # noqa: E402

DT = 0.005


def step(cmd, integral, wind=0.0, settle=0.0, t_end=8.0):
    """Perintah kecepatan `cmd` (m/s) diberikan setelah melayang `settle` detik."""
    d = Drones(np.array([[0.0], [0], [-1.5]]), velocity_integral=integral)
    w, out = Wind(speed=wind), []
    for k in range(int((settle + t_end) / DT)):
        t = k * DT
        out.append((t - settle, d.pos[0, 0], d.vel[0, 0], np.degrees(d.tilt[0])))
        d.step_velocity(np.array([[cmd if t >= settle else 0.0], [0.0]]), -1.5, w, t)
    a = np.array(out)
    return a[a[:, 0] >= -1e-9]


def linear(t, cmd, T, td=0.0):
    return cmd * (1 - np.exp(-np.clip(t - td, 0, None) / T))


if __name__ == "__main__":
    curves = {}
    for integral in (True, False):
        for cmd in (0.1, 0.3, 0.5):
            a = step(cmd, integral)
            fit1 = least_squares(lambda x: linear(a[:, 0], cmd, x[0]) - a[:, 2], [0.3])
            fit2 = least_squares(lambda x: linear(a[:, 0], cmd, x[0], x[1]) - a[:, 2], [0.3, 0.02])
            r2 = 1 - np.sum(fit1.fun**2) / np.sum((a[:, 2] - a[:, 2].mean())**2)
            print(f"integral={integral!s:5} cmd={cmd}: T={fit1.x[0]:.3f} s (R2={r2:.4f}) | T,td={fit2.x.round(3)}"
                  f" | puncak={a[:, 2].max() / cmd:.3f}x akhir={a[-1, 2] / cmd:.3f}x miring maks={a[:, 3].max():.2f} deg")
            curves[integral, cmd] = a
        for wind in (4.0, 8.0):
            a = step(0.0, integral, wind)
            print(f"   angin {wind} m/s, perintah 0: hanyut {a[-1, 1]:+.3f} m dalam 8 s, laju akhir {a[-1, 2]:+.3f} m/s,"
                  f" miring {a[-1, 3]:.1f} deg")
