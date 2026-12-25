from abc import ABC, abstractmethod

import numpy as np


class Controller(ABC):
    """Observation -> perintah kecepatan horizontal (2, N) [utara, timur] dalam m/s.

    Batas v_max_axis diterapkan simulator sesudahnya, jadi sama untuk semua kontroler.
    Tiap gain boleh berupa angka atau array (N,), supaya banyak kandidat bisa ditala sekaligus.
    """
    params = ()               # nama gain yang ditala

    def __init__(self, gains, dt, v_max_axis, n):
        self.g = {k: np.asarray(v, float) for k, v in gains.items()}
        self.dt, self.v_max = dt, v_max_axis
        self.integral = np.zeros((2, n))
        self.setup(n)

    def setup(self, n):
        pass

    @abstractmethod
    def command(self, obs):
        ...

    def integrate(self, error, unsaturated):
        """Anti-windup: integral berhenti bila perintah jenuh dan error memperparahnya."""
        push = (np.abs(unsaturated) >= self.v_max) & (unsaturated * error > 0)
        self.integral = self.integral + np.where(push, 0.0, error * self.dt)
