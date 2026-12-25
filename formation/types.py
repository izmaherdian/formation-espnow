"""Data yang mengalir antar-modul. Kerangka acuan NED; posisi horizontal = [utara, timur].

Semua array punya dimensi batch: (2, N) dengan N = jumlah follower di semua pengujian yang
dihitung bersamaan. Follower dengan nomor berbeda tidak pernah saling melihat datanya,
kecuali lewat `others`.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Neighbor:
    """Yang diketahui follower tentang drone lain, dari paket terakhir yang diterima."""
    position: np.ndarray      # hold-last-value, atau hasil prediksi bila diaktifkan
    velocity: np.ndarray      # taksiran dari posisi yang diterima, bukan kecepatan sebenarnya
    age: np.ndarray           # s sejak paket terakhir DIKIRIM (perlu jam yang sinkron, mis. waktu GPS)
    silence: np.ndarray       # s sejak paket terakhir DITERIMA


@dataclass(frozen=True)
class Observation:
    """SATU-SATUNYA masukan kontroler. Posisi sebenarnya drone lain tidak pernah masuk ke sini."""
    t: float
    own_position: np.ndarray
    own_velocity: np.ndarray
    leader: Neighbor
    offset: np.ndarray        # posisi yang diinginkan relatif terhadap leader
    other: Neighbor           # follower yang satunya

    @property
    def error(self):
        return self.leader.position + self.offset - self.own_position
