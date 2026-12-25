"""Drone: dinamika nonlinear 6-DoF + inner loop JKSU, untuk banyak drone sekaligus.

Persamaan dan gain disalin dari vendor/jksu (kode asli, satu drone per objek) lalu ditulis ulang
supaya N drone dihitung bersamaan. Kesamaannya diperiksa di tests/test_plant.py.
Bedanya dengan kode asli:
- integrator RK4 langkah tetap (scipy `ode` di kode asli gagal pada SciPy 1.18),
- bobot yaw sama untuk semua drone (kode asli mengubah variabel global, jadi drone ke-2 dst. berbeda).

State (21, N): posisi NED, kuaternion, kecepatan NED, laju sudut badan, lalu [w, w'] tiap motor.
"""
import numpy as np

M, G, CD = 1.2, 9.81, 0.1
IX, IY, IZ, IR = 0.0123, 0.0123, 0.0224, 2.7e-5
ARM, KTH, KTO, TAU_MOTOR = 0.16, 1.076e-5, 1.632e-7, 0.015
W_MIN, W_MAX = 75.0, 925.0
THR_MIN, THR_MAX = 0.1 * 4, 9.18 * 4
W_HOVER = np.sqrt(M * G / 4 / KTH)

POS_P = 1.5
VEL_P, VEL_D, VEL_I = np.array([5.0, 5.0, 4.0]), 0.5, 5.0
ATT_P, YAW_W = 8.0, 1.5 / 8.0
RATE_P, RATE_D = np.array([1.5, 1.5, 1.0]), np.array([0.04, 0.04, 0.1])
RATE_MAX = np.deg2rad([200.0, 200.0, 150.0])
VEL_MAX, TILT_MAX = 5.0, np.deg2rad(50.0)

MIXER_INV = np.linalg.inv(np.array([
    [KTH, KTH, KTH, KTH],
    [ARM * KTH, -ARM * KTH, -ARM * KTH, ARM * KTH],
    [ARM * KTH, ARM * KTH, -ARM * KTH, -ARM * KTH],
    [-KTO, KTO, -KTO, KTO]]))


def derivative(s, w_cmd, wind):
    """Turunan state. wind (3, N): kecepatan angin NED yang dilihat model drag JKSU."""
    q0, q1, q2, q3 = s[3:7]
    vx, vy, vz, p, q, r = s[7:13]
    w, wd = s[13::2], s[14::2]
    wc = np.clip(w, W_MIN, W_MAX)
    th, to = KTH * wc * wc, KTO * wc * wc
    total = th[0] + th[1] + th[2] + th[3]
    gyro = IR * (w[0] - w[1] + w[2] - w[3])
    d = np.empty_like(s)
    d[0:3] = s[7:10]
    d[3] = 0.5 * (-p * q1 - q * q2 - q3 * r)
    d[4] = 0.5 * (p * q0 - q * q3 + q2 * r)
    d[5] = 0.5 * (p * q3 + q * q0 - q1 * r)
    d[6] = 0.5 * (-p * q2 + q * q1 + q0 * r)
    ax, ay, az = wind[0] - vx, wind[1] - vy, wind[2] + vz   # tanda sumbu z mengikuti kode asli
    d[7] = (CD * ax * np.abs(ax) - 2 * (q0 * q2 + q1 * q3) * total) / M
    d[8] = (CD * ay * np.abs(ay) + 2 * (q0 * q1 - q2 * q3) * total) / M
    d[9] = (-CD * az * np.abs(az) - total * (q0**2 - q1**2 - q2**2 + q3**2)) / M + G
    d[10] = ((IY - IZ) * q * r - gyro * q + (th[0] - th[1] - th[2] + th[3]) * ARM) / IX
    d[11] = ((IZ - IX) * p * r + gyro * p + (th[0] + th[1] - th[2] - th[3]) * ARM) / IY
    d[12] = ((IX - IY) * p * q - to[0] + to[1] - to[2] + to[3]) / IZ
    d[13::2] = wd
    d[14::2] = (-2 * TAU_MOTOR * wd - w + w_cmd) / TAU_MOTOR**2
    return d


def _normalize(v):
    return v / np.sqrt((v * v).sum(0))


def _cross(a, b):
    return np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _qmul(q, p):
    return np.stack([q[0] * p[0] - q[1] * p[1] - q[2] * p[2] - q[3] * p[3],
                     q[1] * p[0] + q[0] * p[1] - q[3] * p[2] + q[2] * p[3],
                     q[2] * p[0] + q[3] * p[1] + q[0] * p[2] - q[1] * p[3],
                     q[3] * p[0] - q[2] * p[1] + q[1] * p[2] + q[0] * p[3]])


def _qinv(q):
    return np.stack([q[0], -q[1], -q[2], -q[3]]) / np.sqrt((q * q).sum(0))


class Drones:
    """N drone yang tidak saling memengaruhi secara fisik."""

    def __init__(self, position, velocity_integral=True, dead_time=0.0, dt=0.005):
        """position (3, N) dalam NED; ketinggian h berarti z = -h."""
        position = np.asarray(position, float)
        n = position.shape[1]
        self.s = np.zeros((21, n))
        self.s[0:3] = position
        self.s[3] = 1.0
        self.s[13::2] = W_HOVER
        self.thr_int = np.zeros((3, n))
        self.vel_dot = np.zeros((3, n))
        self.omega_dot = np.zeros((3, n))
        self.ki = VEL_I if velocity_integral else 0.0
        self.dt = dt
        self._queue = [np.zeros((2, n))] * int(round(dead_time / dt))

    @property
    def pos(self):
        return self.s[0:3]

    @property
    def vel(self):
        return self.s[7:10]

    @property
    def tilt(self):
        """Sudut antara sumbu badan dan vertikal (rad)."""
        _, q1, q2, _ = self.s[3:7]
        return np.arccos(np.clip(1 - 2 * (q1**2 + q2**2), -1, 1))

    def step_velocity(self, v_cmd_xy, z_ref, wind, t):
        """Follower: perintah kecepatan horizontal, ketinggian ditahan (mode 'xy_vel_z_pos')."""
        if self._queue:
            self._queue.append(np.array(v_cmd_xy))
            v_cmd_xy = self._queue.pop(0)
        self._step(np.stack([v_cmd_xy[0], v_cmd_xy[1], POS_P * (z_ref - self.s[2])]), wind, t)

    def step_position(self, p_ref, v_ref, wind, t):
        """Leader: melacak posisi + kecepatan acuan (mode 'xyz_pos')."""
        self._step(v_ref + POS_P * (p_ref - self.s[0:3]), wind, t)

    def _step(self, vel_sp, wind, t):
        w_cmd = self._inner_loop(vel_sp)
        h, s = self.dt, self.s
        w0, w1, w2 = wind(t), wind(t + h / 2), wind(t + h)
        k1 = derivative(s, w_cmd, w0)
        k2 = derivative(s + h / 2 * k1, w_cmd, w1)
        k3 = derivative(s + h / 2 * k2, w_cmd, w1)
        k4 = derivative(s + h * k3, w_cmd, w2)
        new = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.vel_dot = (new[7:10] - s[7:10]) / h
        self.omega_dot = (new[10:13] - s[10:13]) / h
        self.s = new

    def _inner_loop(self, vel_sp):
        s, dt, ki = self.s, self.dt, self.ki
        speed = np.sqrt((vel_sp**2).sum(0))
        vel_sp = vel_sp * np.where(speed > VEL_MAX, VEL_MAX / np.maximum(speed, 1e-12), 1.0)
        err = vel_sp - s[7:10]

        # kecepatan -> gaya dorong; sumbu z dulu karena membatasi gaya horizontal
        tz = VEL_P[2] * err[2] - VEL_D * self.vel_dot[2] - M * G + self.thr_int[2]
        stop = ((tz >= -THR_MIN) & (err[2] >= 0)) | ((tz <= -THR_MAX) & (err[2] <= 0))
        self.thr_int[2] = np.clip(self.thr_int[2] + np.where(stop, 0.0, ki * err[2] * dt), -THR_MAX, THR_MAX)
        thrust = np.empty_like(err)
        thrust[2] = np.clip(tz, -THR_MAX, -THR_MIN)
        txy = VEL_P[0] * err[:2] - VEL_D * self.vel_dot[:2] + self.thr_int[:2]
        limit = np.minimum(np.sqrt(THR_MAX**2 - thrust[2]**2), np.abs(thrust[2]) * np.tan(TILT_MAX))
        mag = np.sqrt((txy**2).sum(0))
        thrust[:2] = txy * np.where(mag > limit, limit / np.maximum(mag, 1e-12), 1.0)
        self.thr_int[:2] += ki * dt * (err[:2] - (txy - thrust[:2]) * 2.0 / VEL_P[0])

        # gaya dorong -> sikap yang diinginkan (yaw = 0)
        bz = -_normalize(thrust)
        bx = _normalize(np.stack([bz[2], np.zeros_like(bz[0]), -bz[0]]))
        by = _cross(bz, bx)
        trace = bx[0] + by[1] + bz[2]
        if not np.all(trace > np.maximum(np.maximum(bx[0], by[1]), bz[2])):
            raise FloatingPointError("sikap yang diminta terlalu miring atau tidak valid")
        e0 = 0.5 * np.sqrt(1 + trace)
        qd_full = _normalize(np.stack([e0, (by[2] - bz[1]) / (4 * e0), (bz[0] - bx[2]) / (4 * e0),
                                       (bx[1] - by[0]) / (4 * e0)]))
        quat = s[3:7]
        q0, q1, q2, q3 = quat
        ez = np.stack([2 * (q1 * q3 + q0 * q2), 2 * (q2 * q3 - q0 * q1), q0**2 - q1**2 - q2**2 + q3**2])
        qe_red = _normalize(np.concatenate([((ez * bz).sum(0) + np.sqrt((ez**2).sum(0)))[None], _cross(ez, bz)]))
        qd_red = _qmul(qe_red, quat)
        mix = _qmul(_qinv(qd_red), qd_full)
        mix = mix * np.sign(mix[0])
        zero = np.zeros_like(q0)
        yaw = np.stack([np.cos(YAW_W * np.arccos(np.clip(mix[0], -1, 1))), zero, zero,
                        np.sin(YAW_W * np.arcsin(np.clip(mix[3], -1, 1)))])
        qe = _qmul(_qinv(quat), _qmul(qd_red, yaw))

        # sikap -> laju sudut -> momen -> motor
        rate_max = RATE_MAX[:, None]
        rate_sp = np.clip(2 * np.sign(qe[0]) * qe[1:4] * ATT_P, -rate_max, rate_max)
        moment = RATE_P[:, None] * (rate_sp - s[10:13]) - RATE_D[:, None] * self.omega_dot
        demand = np.concatenate([np.sqrt((thrust**2).sum(0))[None], moment])
        return np.sqrt(np.clip(MIXER_INV @ demand, W_MIN**2, W_MAX**2))
