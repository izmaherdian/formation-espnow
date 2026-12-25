"""Hasil harus bisa diulang dan tidak bergantung pada pengelompokan batch."""
import numpy as np

from formation.config import load
from formation.simulator import run

cfg = load()
NOM = cfg["scenarios"]["nominal"]
HARD = {**NOM, **cfg["scenarios"]["scenarios"]["combined_gps"]["set"]}


def test_same_seed_same_result_and_batch_does_not_matter():
    a = run(cfg, "sudden_stop", [HARD, HARD, NOM], [3, 4, 3], "PID")["position"]
    b = run(cfg, "sudden_stop", [HARD], [3], "PID")["position"]
    c = run(cfg, "sudden_stop", [HARD], [3], "PID")["position"]
    assert np.array_equal(b, c)
    assert np.abs(a[:, :, 0] - b[:, :, 0]).max() < 1e-9
    assert np.abs(a[:, :, 0] - a[:, :, 1]).max() > 1e-3


def test_leader_is_not_affected_by_follower_controller():
    a = run(cfg, "sudden_stop", [HARD], [7], "P")["position"][..., 0]
    b = run(cfg, "sudden_stop", [HARD], [7], "LQR")["position"][..., 0]
    assert np.array_equal(a, b)
