"""Pengukuran posisi sendiri dan taksiran keadaan drone lain. Sama untuk semua kontroler."""
import numpy as np

from .types import Neighbor


def gps_error(std, noise, tau, dt, drift_normals, white_normals):
    """Galat posisi GPS (K, 2, B, 3 drone): simpangan lambat Gauss-Markov + noise kecil.

    Posisi yang dipakai drone = posisi sebenarnya + galat ini (EKF mengisi gerak di antara dua data GPS).
    """
    a = np.exp(-dt / tau)
    drift = np.empty_like(drift_normals)
    drift[0] = drift_normals[0]
    for k in range(1, len(drift)):
        drift[k] = a * drift[k - 1] + np.sqrt(1 - a * a) * drift_normals[k]
    return std * drift + noise * (std > 0) * white_normals


class NeighborTracker:
    """Menyimpan paket terakhir (hold-last-value) dan menaksir kecepatan dari selisih posisi."""

    def __init__(self, first_position, filter_time, timeout, predict, horizon):
        self.p = np.array(first_position)
        self.v = np.zeros_like(self.p)
        self.t_sent = np.zeros(self.p.shape[1:])
        self.t_received = np.zeros(self.p.shape[1:])
        self.tau, self.timeout, self.predict, self.horizon = filter_time, timeout, predict, horizon

    def update(self, position, t_sent, t):
        """position (2, N), t_sent (N): isi paket terbaru; diabaikan bila tidak ada yang baru."""
        gap = t_sent - self.t_sent
        new = gap > 1e-9
        gap = np.where(new, gap, 1.0)
        raw = (position - self.p) / gap
        self.v = np.where(new, self.v + (1 - np.exp(-gap / self.tau)) * (raw - self.v), self.v)
        self.p = np.where(new, position, self.p)
        self.t_sent = np.where(new, t_sent, self.t_sent)
        self.t_received = np.where(new, t, self.t_received)

    def neighbor(self, t):
        age, silence = t - self.t_sent, t - self.t_received
        v = np.where(silence > self.timeout, 0.0, self.v)  # komunikasi putus: anggap diam
        ahead = np.where(self.predict, np.minimum(age, self.horizon), 0.0)
        return Neighbor(self.p + v * ahead, v, age, silence)
