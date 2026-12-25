"""Menjalankan banyak pengujian sekaligus: 1 leader + 2 follower tiap pengujian.

Semua pengujian dalam satu panggilan memakai lintasan dan jenis kontroler yang sama;
kondisi kanal, seed, dan gain boleh berbeda. Urutan tiap tick kontrol (20 ms):
  1. tiap drone mengukur posisinya lalu mengirim paket
  2. paket yang sudah sampai -> NeighborTracker
  3. Observation -> kontroler -> batas kecepatan -> failsafe
  4. empat langkah dinamika (5 ms) untuk semua drone, dengan angin yang sama
"""
import numpy as np

from .channel import LINKS, Channel, loss_pattern
from .controllers import CONTROLLERS
from .geometry import follower_offsets
from .leader import START, make_trajectory
from .perception import NeighborTracker, gps_error
from .plant import Drones
from .types import Observation
from .wind import Wind


def _random(seeds, K, K_gps):
    """Bilangan acak hanya bergantung pada seed: sama untuk semua kontroler dan semua kondisi."""
    B, L = len(seeds), len(LINKS)
    delay, loss = np.empty((K, B, L)), np.empty((K, B, L))
    drift, white = np.empty((K_gps, 2, B, 3)), np.empty((K_gps, 2, B, 3))
    phase = np.empty(B)
    for b, seed in enumerate(seeds):
        r = [np.random.default_rng([int(seed), i]) for i in range(5)]
        delay[:, b], loss[:, b] = r[0].standard_normal((K, L)), r[1].random((K, L))
        drift[:, :, b], white[:, :, b] = r[2].standard_normal((K_gps, 2, 3)), r[3].standard_normal((K_gps, 2, 3))
        phase[b] = r[4].random()
    return delay, loss, drift, white, phase


def run(cfg, trajectory, conditions, seeds, controller, gains=None):
    """conditions: daftar B dict (kunci seperti `nominal`). gains: menimpa config, angka atau array (B,)."""
    base, sc = cfg["base"], cfg["scenarios"]
    tm, fol, sen = base["timing"], base["follower"], base["sensor"]
    dt, tick = tm["dt_physics"], 1 / tm["control_hz"]
    sub = int(round(tick / dt))
    if tm["tx_hz"] != tm["control_hz"]:
        raise ValueError("simulator ini menganggap laju kirim sama dengan laju kontrol")
    alt = base["formation"]["altitude"]
    ref, duration, outage_at = make_trajectory(trajectory, sc["trajectories"][trajectory],
                                               base["leader"]["speed"], alt)
    B, N, K = len(seeds), 2 * len(seeds), int(round(duration / tick)) + 1
    cond = {k: np.array([c[k] for c in conditions], float) for k in sc["nominal"]}
    gps_every = int(round(tm["control_hz"] / sen["gps_hz"]))
    delay_n, loss_u, drift, white, phase = _random(seeds, K, K // gps_every + 1)
    t_ctrl = np.arange(K) * tick

    link = lambda name, scale=1.0: cond[name][:, None] * scale
    lost = loss_pattern(link("loss"), link("burst_mean_packets"), loss_u)
    channel = Channel(link("latency_ms", 1e-3), link("jitter_ms", 1e-3), lost, delay_n, t_ctrl,
                      (outage_at, link("outage_s")))
    gps = gps_error(cond["gps_std"][:, None], sen["gps_noise_std"], sen["gps_drift_tau"], 1 / sen["gps_hz"],
                    drift, white)
    g = sc["gust_model"]
    wind_of = lambda tile: Wind(np.tile(cond["wind_speed"], tile), np.tile(cond["gust"] * g["base"], tile),
                                np.tile(cond["gust"] * g["amplitude"], tile), 0.0, g["freq_hz"], g["period"],
                                g["active"], np.tile(cond["gust"] * phase * g["period"], tile))
    wind_l, wind_f = wind_of(1), wind_of(2)

    offset = follower_offsets(base["formation"]["side"], base["formation"]["half_angle_deg"])
    off = np.repeat(offset, B, axis=1)                           # (2, N): B kiri lalu B kanan
    integral = base["plant"]["velocity_integral"]
    leader = Drones(np.tile([[0.0], [0.0], [-alt]], B), integral, 0.0, dt)
    fleet = Drones(np.concatenate([off, np.full((1, N), -alt)]), integral, base["plant"]["extra_dead_time"], dt)

    all_gains = {**cfg["controllers"][controller], **(gains or {})}
    all_gains = {k: np.tile(v, 2) if np.ndim(v) else v for k, v in all_gains.items()}
    law = CONTROLLERS[controller](all_gains, tick, fol["v_max_axis"], N)

    sent = np.empty((K, 2, B, 3))                                # posisi terukur yang dikirim
    true = np.empty((K, 2, B, 3))
    commands, known = np.empty((K, 2, N)), np.empty((K, 2, N))
    max_tilt = np.zeros(B)
    rows, trackers, vmax = np.arange(B), None, fol["v_max_axis"]
    predict = np.tile(cond["predict"] > 0, 2)

    for k in range(K):
        t = k * tick
        true[k] = np.stack([leader.pos[:2], fleet.pos[:2, :B], fleet.pos[:2, B:]], axis=2)
        sent[k] = true[k] + gps[k // gps_every]
        newest = channel.receive(k)
        if trackers is None:
            start = [np.concatenate([sent[0, :, :, i], sent[0, :, :, j]], axis=1) for i, j in ((0, 0), (2, 1))]
            trackers = [NeighborTracker(p, fol["velocity_filter"], fol["velocity_timeout"], predict,
                                        fol["prediction_horizon"]) for p in start]
        for tracker, pair in zip(trackers, ((0, 1), (2, 3))):    # sambungan leader, lalu follower lain
            idx = [newest[:, l] for l in pair]
            got = np.concatenate([sent[i, :, rows, LINKS[l][0]].T for i, l in zip(idx, pair)], axis=1)
            tracker.update(got, t_ctrl[np.concatenate(idx)], t)
        lead, other = (tr.neighbor(t) for tr in trackers)
        own = np.concatenate([sent[k, :, :, 1], sent[k, :, :, 2]], axis=1)
        obs = Observation(t, own, fleet.vel[:2].copy(), lead, off, other)
        cmd = np.clip(law.command(obs), -vmax, vmax)
        cmd = np.where(lead.silence > base["failsafe"]["hover_after"], 0.0, cmd)
        commands[k], known[k] = cmd, lead.position
        for j in range(sub):
            ts = t + j * dt
            p_ref, v_ref = ref(ts)
            leader.step_position(p_ref, v_ref, wind_l, ts)
            fleet.step_velocity(cmd, -alt, wind_f, ts)
        tilt = fleet.tilt
        if t >= START:
            max_tilt = np.maximum(max_tilt, np.maximum(tilt[:B], tilt[B:]))
    if not np.isfinite(true).all():
        raise FloatingPointError("simulasi menghasilkan nilai tak hingga atau NaN")
    return {"t": t_ctrl, "dt": tick, "t_start": START, "position": true, "command": commands, "known_leader": known,
            "offset": offset, "max_tilt": max_tilt, "outage": (outage_at, cond["outage_s"])}
