import numpy as np
from scipy.linalg import solve_continuous_are

from .base import Controller


def model(T):
    """Error per sumbu x = [e, e', integral e], leader berkecepatan tetap, masukan v_cmd - v_leader."""
    A = np.array([[0.0, 1, 0], [0, -1 / T, 0], [1, 0, 0]])
    B = np.array([[0.0], [-1 / T], [0]])
    return A, B


def lqr_gain(T, q, r=1.0):
    """Gain optimal K untuk u = -K x."""
    A, B = model(T)
    X = solve_continuous_are(A, B, np.diag(q), [[r]])
    return (B.T @ X / r)[0]


class LQR(Controller):
    """v = v_leader(taksiran) - K [e, e', integral e]. K dihitung sekali dari persamaan Riccati."""
    params = ("q_e", "q_v", "q_i")

    def setup(self, n):
        qs = np.broadcast_arrays(*(self.g[k] for k in self.params))
        T = float(self.g["model_T"])
        rows = np.stack([q.ravel() for q in qs], axis=1)
        unique, back = np.unique(rows, axis=0, return_inverse=True)
        K = np.array([lqr_gain(T, q) for q in unique])[back.ravel()]
        self.K = K.T[:, None, :]                            # (3, 1, N) atau (3, 1, 1)

    def command(self, obs):
        e, ev = obs.error, obs.leader.velocity - obs.own_velocity
        u = obs.leader.velocity - (self.K[0] * e + self.K[1] * ev + self.K[2] * self.integral)
        self.integrate(e, u)
        return u
