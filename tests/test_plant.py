"""Dinamika tervektorisasi harus sama dengan kode JKSU asli."""
import numpy as np
import pytest

import jksu_reference as ref
from formation.plant import Drones
from formation.wind import Wind

GUST = dict(base=2.0, amplitude=2.0, elevation_deg=-5.0)


def v_cmd(t):
    """Perintah yang sengaja kasar: maju, menyamping, balik arah."""
    return np.array([0.5, 0, 0]) if t < 1.5 else np.array([-0.5, 0.5, 0]) if t < 3 else np.array([0.2, -0.5, 0])


def ours(steps, wind, dt=0.005, integral=True, copies=1):
    d = Drones(np.tile([[1.0], [2.0], [-1.5]], copies), velocity_integral=integral, dt=dt)
    out = []
    for k in range(steps):
        t = k * dt
        d.step_velocity(np.tile(v_cmd(t)[:2, None], copies), -1.5, wind, t)
        out.append(d.s.copy())
    return np.array(out)


@pytest.mark.parametrize("integral", [True, False])
@pytest.mark.parametrize("wind", [dict(), dict(speed=8.0), GUST], ids=["tenang", "8 m/s", "gust"])
def test_same_as_original_code(integral, wind):
    w = Wind(**wind)
    jw = ref.JksuWind(w.magnitude, np.deg2rad(wind.get("elevation_deg", 0.0)))
    a = ref.simulate([1.0, 2.0, -1.5], lambda t: (np.array([0, 0, -1.5]), v_cmd(t)), jw, 900, integral=integral)
    b = ours(900, w, integral=integral, copies=3)
    assert np.abs(b - a[:, :, None]).max() < 1e-7 * 500       # motor berorde 500 rad/s
    assert np.abs(b[:, :13] - a[:, :13, None]).max() < 1e-8   # posisi, sikap, kecepatan


def test_leader_mode_same_as_original_code():
    sp = lambda t: (np.array([0.3 * t, 0.0, -1.5]), np.array([0.3, 0, 0]))
    w = Wind(**GUST)
    a = ref.simulate([0.0, 0, -1.5], sp, ref.JksuWind(w.magnitude, np.deg2rad(-5)), 800, ctrl="xyz_pos")
    d = Drones(np.array([[0.0], [0], [-1.5]]))
    for k in range(800):
        p, v = sp(k * 0.005)
        d.step_position(p[:, None], v[:, None], w, k * 0.005)
    assert np.abs(d.s[:13, 0] - a[-1, :13]).max() < 1e-8


def test_rk4_matches_original_integrator():
    w = Wind(**GUST)
    a = ref.simulate([1.0, 2.0, -1.5], lambda t: (np.array([0, 0, -1.5]), v_cmd(t)),
                     ref.JksuWind(w.magnitude, np.deg2rad(-5)), 900, integrator=ref.Dopri5)
    assert np.abs(ours(900, w)[:, :3, 0] - a[:, :3]).max() < 1e-4


def test_half_step_gives_same_path():
    w = Wind(**GUST)
    coarse, fine = ours(900, w), ours(1800, w, dt=0.0025)
    assert np.abs(coarse[:, :2, 0] - fine[1::2, :2, 0]).max() < 5e-3


def test_drones_are_independent():
    d = Drones(np.array([[0.0, 5.0], [0, 0], [-1.5, -1.5]]))
    for k in range(200):
        d.step_velocity(np.array([[0.0, 0.5], [0, 0]]), -1.5, Wind(), k * 0.005)
    assert abs(d.pos[0, 0]) < 1e-9 and d.pos[0, 1] > 5.2
