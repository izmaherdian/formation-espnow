"""Pemeriksaan fisik pada simulasi lengkap."""
import numpy as np
import pytest

from formation.config import load
from formation.metrics import evaluate
from formation.simulator import run

cfg = load()
NOM = cfg["scenarios"]["nominal"]
IDEAL = {**NOM, "latency_ms": 0.0, "jitter_ms": 0.0, "loss": 0.0}
HARD = {**NOM, **cfg["scenarios"]["scenarios"]["combined_gps"]["set"]}


def test_p_lag_matches_theory():
    """Tertinggal v/kp saat melaju tetap, ditambah v * latency."""
    log = run(cfg, "straight", [IDEAL, {**IDEAL, "latency_ms": 500.0}], [0, 0], "P_tesis")
    p = log["position"][np.argmin(np.abs(log["t"] - 24))][0]
    lag = p[:, 0] - 3**0.5 / 2 - p[:, 1]
    assert lag[0] == pytest.approx(0.3 / 0.85, rel=0.01)
    assert lag[1] - lag[0] == pytest.approx(0.3 * 0.5, rel=0.03)


def test_prediction_changes_nothing_without_delay():
    log = run(cfg, "sudden_stop", [IDEAL, {**IDEAL, "predict": True}], [0, 0], "LQR")["position"]
    assert np.abs(log[:, :, 0] - log[:, :, 1]).max() < 1e-9


def test_metrics_on_perfect_and_broken_formation():
    t = np.arange(500) * 0.02
    off = np.array([[-3**0.5 / 2] * 2, [-0.5, 0.5]])
    p = np.zeros((500, 2, 2, 3))
    p[..., 1:] = off[None, :, None, :]
    p[100:140, 0, 1, 1] -= 0.8                             # pengujian ke-2: follower kiri tertinggal 0.8 s
    log = {"t": t, "dt": 0.02, "t_start": 0.0, "position": p, "offset": off, "command": np.zeros((500, 2, 4)),
           "max_tilt": np.zeros(2)}
    m = evaluate(log, cfg["base"])
    assert m["rmse"][0] == 0 and not m["broken_angle"][0] and m["in_spec"][0] == 1
    assert m["max_error"][1] == pytest.approx(0.8) and m["broken_side"][1] and m["broken_angle"][1]
    assert m["in_spec"][1] == pytest.approx(1 - 40 / 500)
