import numpy as np

from .base import Controller


class APF(Controller):
    """Tarikan ke posisi formasi + tolakan dari drone lain (Khatib). Tanpa tolakan aktif, setara P."""
    params = ("k_att", "k_rep", "influence_radius")

    def repulsion(self, obs, other):
        away = obs.own_position - other.position
        d = np.maximum(np.sqrt((away**2).sum(0)), 0.1)
        r0 = self.g["influence_radius"]
        push = np.where(d < r0, self.g["k_rep"] * (1 / d - 1 / r0) / d**2, 0.0)
        return push * away / d

    def command(self, obs):
        return self.g["k_att"] * obs.error + self.repulsion(obs, obs.leader) + self.repulsion(obs, obs.other)
