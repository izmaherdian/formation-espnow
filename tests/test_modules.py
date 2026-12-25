"""Kanal, sensor, geometri, dan kontroler diperiksa satu per satu."""
from dataclasses import replace

import numpy as np
import pytest

from formation.channel import Channel, loss_pattern
from formation.controllers.apf import APF
from formation.controllers.lqr import LQR, lqr_gain, model
from formation.controllers.p import P
from formation.controllers.pid import PID
from formation.controllers.pv import PV
from formation.controllers.smc import SMC
from formation.geometry import follower_offsets, shape
from formation.leader import RAMP, START, make_trajectory
from formation.metrics import longest_run
from formation.perception import NeighborTracker, gps_error
from formation.types import Neighbor, Observation

RNG = np.random.default_rng(5)


def observation(error=(0.0, 0.0), leader_v=(0.0, 0.0), other=(5.0, 5.0)):
    own, off = np.zeros((2, 1)), np.array([[-0.9], [0.5]])
    z = np.zeros(1)
    lead = Neighbor(np.array(error)[:, None] - off, np.array(leader_v)[:, None], z, z)
    return Observation(0.0, own, np.zeros((2, 1)), lead, off, Neighbor(np.array(other)[:, None], np.zeros((2, 1)), z, z))


# ---------- geometri dan lintasan
def test_ideal_formation_is_equilateral():
    off = follower_offsets(1.0, 30.0)
    sides, inner, bearing = shape(np.zeros(2), off[:, 0], off[:, 1])
    assert np.allclose(sides, 1) and np.allclose(inner, 60) and np.allclose(bearing, 30)


@pytest.mark.parametrize("name,cfg,end", [("straight", {"length": 8.0}, (8, 0)), ("square", {"side": 4.0}, (0, 0)),
                                          ("sudden_stop", {"stop_at": 4.0}, (4, 0))])
def test_reference_velocity_is_derivative_of_position(name, cfg, end):
    ref, T, _ = make_trajectory(name, cfg, 0.3, 1.5)
    t = np.arange(0, T, 0.01)
    p = np.array([ref(x)[0][:, 0] for x in t])
    v = np.array([ref(x)[1][:, 0] for x in t])
    assert np.allclose(p[0], [0, 0, -1.5]) and np.allclose(p[-1], [*end, -1.5])
    assert np.abs(np.diff(p, axis=0) / 0.01 - (v[1:] + v[:-1]) / 2).max() < 0.16   # loncatan hanya di titik berhenti
    assert np.abs(v).max() <= 0.3 + 1e-12


# ---------- kanal
def link(value, B=1):
    return np.full((B, 1), float(value))


def test_latency_statistics():
    K = 20000
    ch = Channel(link(0.1), link(0.002), np.zeros((K, 1, 4), bool), RNG.standard_normal((K, 1, 4)),
                 np.arange(K) * 0.02, (0.0, link(0)))
    d = ch.arrival - ch.t_tx
    assert d.mean() == pytest.approx(0.1, rel=1e-3) and d.std() == pytest.approx(0.002, rel=0.03)


@pytest.mark.parametrize("loss", [0.019, 0.3, 0.6, 0.8])
@pytest.mark.parametrize("burst", [1, 5])
def test_loss_rate_and_burst_length(loss, burst):
    lost = loss_pattern(link(loss, 100), link(burst, 100), RNG.random((4000, 100, 4)))
    assert lost.mean() == pytest.approx(loss, rel=0.06)
    starts = (lost[1:] & ~lost[:-1]).sum()
    expected = burst if burst > 1 else 1 / (1 - loss)
    assert lost.sum() / starts == pytest.approx(expected, rel=0.05)


def test_receiver_keeps_newest_packet_only():
    t = np.arange(6) * 0.02
    ch = Channel(link(0), link(0), np.zeros((6, 1, 4), bool), np.zeros((6, 1, 4)), t, (0.0, link(0)))
    ch.window = 6
    ch.arrival[:, 0, 0] = [0.0, 0.09, 0.05, np.inf, 0.10, 0.10]       # paket 1 menyusul setelah paket 2
    assert [int(ch.receive(k)[0, 0]) for k in range(6)] == [0, 0, 0, 2, 2, 5]


def test_no_delay_no_loss_delivers_immediately():
    ch = Channel(link(0), link(0), np.zeros((9, 1, 4), bool), np.zeros((9, 1, 4)), np.arange(9) * 0.02, (0.0, link(0)))
    assert [int(ch.receive(k)[0, 0]) for k in range(9)] == list(range(9))


def test_outage_blocks_everything_then_recovers():
    K = 100
    ch = Channel(link(0), link(0), np.zeros((K, 1, 4), bool), np.zeros((K, 1, 4)), np.arange(K) * 0.02, (0.5, link(1.0)))
    got = np.array([ch.receive(k)[0, 0] for k in range(K)])
    assert (got[25:75] == 24).all() and got[76] == 76


# ---------- sensor dan taksiran
def test_gps_error_has_requested_spread():
    e = gps_error(np.array([[0.5]]), 0.02, 2.0, 0.1, RNG.standard_normal((60000, 2, 1, 3)), RNG.standard_normal((60000, 2, 1, 3)))
    assert e.std() == pytest.approx(0.5, rel=0.05)
    assert not gps_error(np.array([[0.0]]), 0.02, 2.0, 0.1, np.ones((3, 2, 1, 3)), np.ones((3, 2, 1, 3))).any()


def track(predict, delay=0.1, stop=None):
    tr = NeighborTracker(np.zeros((2, 1)), 0.2, 0.5, np.array([predict]), 0.5)
    for k in range(1, 400):
        t = k * 0.02
        sent = t - delay
        if sent > 0 and (stop is None or t < stop):
            tr.update(np.array([[0.3 * sent], [0.0]]), np.array([sent]), t)
    return tr.neighbor(t), t


def test_velocity_estimate_and_prediction():
    held, t = track(False)
    ahead, _ = track(True)
    assert held.velocity[0, 0] == pytest.approx(0.3, rel=1e-3) and held.age[0] == pytest.approx(0.1)
    assert held.position[0, 0] == pytest.approx(0.3 * (t - 0.1))
    assert ahead.position[0, 0] == pytest.approx(0.3 * t, abs=1e-3)


def test_long_silence_means_hold_last_position():
    n, _ = track(True, stop=4.0)
    assert n.velocity[0, 0] == 0 and n.position[0, 0] == pytest.approx(0.3 * 3.88, abs=0.01)


# ---------- kontroler
def test_lqr_gain_is_optimal_and_stable():
    T, q = 0.244, (3.0, 0.2, 0.7)
    A, B = model(T)
    K = lqr_gain(T, q)
    closed = A - B @ K[None]
    assert np.linalg.eigvals(closed).real.max() < 0
    from scipy.linalg import solve_continuous_lyapunov
    price = lambda G: np.trace(solve_continuous_lyapunov((A - B @ G[None]).T, -(np.diag(q) + np.outer(G, G))))
    best = price(K)
    for _ in range(50):                                    # gain lain di sekitarnya selalu lebih mahal
        assert price(K * (1 + 0.05 * RNG.standard_normal(3))) >= best


def test_lqr_feeds_leader_velocity_forward():
    c = LQR({"model_T": 0.244, "q_e": 1.0, "q_v": 0.1, "q_i": 0.1}, 0.02, 0.5, 1)
    c.K = c.K * 0
    assert np.allclose(c.command(observation(leader_v=(0.3, 0)))[:, 0], [0.3, 0])


def test_apf_without_repulsion_equals_p():
    obs = observation((0.3, -0.2))
    a = APF({"k_att": 1.3, "k_rep": 0.1, "influence_radius": 0.8}, 0.02, 0.5, 1)
    assert np.allclose(a.command(obs), P({"kp": 1.3}, 0.02, 0.5, 1).command(obs))


def test_apf_pushes_away_from_close_drone():
    a = APF({"k_att": 1.0, "k_rep": 0.1, "influence_radius": 0.8}, 0.02, 0.5, 1)
    assert a.command(observation(other=(0.0, 0.4)))[1, 0] < 0
    assert a.command(observation(other=(0.0, -0.4)))[1, 0] > 0


def test_pv_is_p_plus_leader_velocity():
    obs = observation((0.1, -0.05), leader_v=(0.3, 0.1))
    assert np.allclose(PV({"kp": 1.3}, 0.02, 0.5, 1).command(obs) - P({"kp": 1.3}, 0.02, 0.5, 1).command(obs), obs.leader.velocity)


def test_smc_follows_leader_and_saturates():
    g = {"model_T": 0.25, "lam": 2.0, "eta": 1.5, "phi": 0.2}
    c = SMC(g, 0.02, 0.5, 1)
    still = observation((0.0, 0.0), leader_v=(0.3, 0.0))
    moving = replace(still, own_velocity=np.array([[0.3], [0.0]]))
    assert np.allclose(c.command(moving)[:, 0], [0.3, 0])                    # di posisi dan sekecepatan: perintah = v leader
    big = [c.command(observation((x, 0.0)))[0, 0] for x in (1.0, 2.0)]
    assert big == pytest.approx([0.25 * 1.5] * 2)                            # di luar lapisan batas: dorongan tetap
    assert c.command(observation((0.05, 0.0)))[0, 0] == pytest.approx(0.25 * 1.5 * 0.1 / 0.2)


def test_smc_reaching_law_on_design_model():
    """Pada model rancangan, s turun dengan laju eta di luar lapisan batas."""
    T, lam, eta, phi, dt, vl = 0.25, 2.0, 1.5, 0.05, 1e-4, 0.3
    c, p, v, s = SMC({"model_T": T, "lam": lam, "eta": eta, "phi": phi}, dt, 0.5, 1), -0.5, 0.0, []
    for k in range(3000):
        e = vl * k * dt - p
        obs = replace(observation((e, 0.0), leader_v=(vl, 0.0)), own_velocity=np.array([[v], [0.0]]))
        s.append(vl - v + lam * e)
        u = c.command(obs)[0, 0]
        p, v = p + v * dt, v + (u - v) / T * dt
    assert (s[0] - s[2000]) / (2000 * dt) == pytest.approx(eta, rel=0.01)


def test_pid_terms():
    c = PID({"kp": 0.0, "ki": 1.0, "kd": 0.0, "derivative_filter": 0.1}, 0.02, 0.5, 1)
    for _ in range(50):
        u = c.command(observation((0.1, 0)))
    assert u[0, 0] == pytest.approx(0.1 * 49 * 0.02)
    c = PID({"kp": 9.0, "ki": 1.0, "kd": 0.0, "derivative_filter": 0.1}, 0.02, 0.5, 1)
    for _ in range(50):
        c.command(observation((1.0, 0)))
    assert c.integral[0, 0] == 0                           # jenuh: integral tidak menumpuk
    c = PID({"kp": 0.0, "ki": 0.0, "kd": 1.0, "derivative_filter": 0.05}, 0.02, 0.5, 1)
    for k in range(100):
        u = c.command(observation((0.1 * k * 0.02, 0)))
    assert u[0, 0] == pytest.approx(0.1, rel=1e-6)


def test_longest_run():
    f = np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)[:, None]
    assert longest_run(f)[0] == 3
