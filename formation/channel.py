"""Kanal ESP-NOW untuk B pengujian x 4 sambungan: latency + jitter, paket hilang acak/burst, outage."""
import numpy as np

# sambungan: (pengirim, penerima) dengan 0 = leader, 1 = follower kiri, 2 = follower kanan
LINKS = ((0, 1), (0, 2), (2, 1), (1, 2))


def loss_pattern(loss, burst_mean, uniforms):
    """Paket hilang (K, B, L). burst_mean = 1 → acak; > 1 → Gilbert-Elliott dua keadaan.

    Keadaan 'buruk' menghilangkan semua paket dan rata-rata bertahan burst_mean paket.
    """
    lost = np.empty(uniforms.shape, bool)
    lost[0] = uniforms[0] < loss
    random = burst_mean <= 1
    leave = 1.0 / burst_mean
    enter = np.where(loss < 1, loss * leave / np.maximum(1 - loss, 1e-12), 1.0)
    if np.any((enter > 1) & ~random):
        raise ValueError("loss terlalu besar untuk panjang burst ini")
    for k in range(1, len(uniforms)):
        threshold = np.where(random, loss, np.where(lost[k - 1], 1 - leave, enter))
        lost[k] = uniforms[k] < threshold
    return lost


class Channel:
    """Paket dikirim serentak tiap tick 1/tx_hz. Yang disimpan penerima hanya paket TERBARU."""

    def __init__(self, latency, jitter, lost, normals, t_tx, outage):
        """latency, jitter (B,1) detik; lost, normals (K,B,L); outage = (mulai, lama (B,1))."""
        delay = np.maximum(latency + jitter * normals, 0.0)
        t_tx = t_tx[:, None, None]
        start, length = outage
        dead = (t_tx >= start) & (t_tx < start + length)
        self.t_tx = t_tx
        self.arrival = np.where(lost | dead, np.inf, t_tx + delay)
        self.last = np.zeros(lost.shape[1:], int)          # paket ke-0 (posisi awal) dianggap diterima
        self.window = int(np.ceil(np.max(delay) / max(t_tx[1, 0, 0] - t_tx[0, 0, 0], 1e-9))) + 2

    def receive(self, k):
        """Nomor paket terbaru yang sudah sampai pada tick ke-k, per (B, L)."""
        t = self.t_tx[k, 0, 0] + 1e-9
        lo = max(0, k - self.window)
        ok = self.arrival[lo:k + 1] <= t
        newest = k - np.argmax(ok[::-1], axis=0)
        self.last = np.where(ok.any(0), np.maximum(newest, self.last), self.last)
        return self.last
