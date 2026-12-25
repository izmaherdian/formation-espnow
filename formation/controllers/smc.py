import numpy as np

from .base import Controller


class SMC(Controller):
    """Sliding mode orde satu dengan lapisan batas, per sumbu (nonlinear).

    Model sama dengan LQR: v' = (v_cmd - v) / T. Permukaan luncur s = e' + lam * e.
    Dipilih s' = -eta * sat(s / phi), sehingga v_cmd = v + T * (lam * e' + eta * sat(s / phi)).
    sat() menggantikan sign() supaya perintah tidak bergetar di dekat s = 0.
    """
    params = ("lam", "eta", "phi")

    def command(self, obs):
        g = self.g
        ev = obs.leader.velocity - obs.own_velocity
        s = ev + g["lam"] * obs.error
        return obs.own_velocity + g["model_T"] * (g["lam"] * ev + g["eta"] * np.clip(s / g["phi"], -1, 1))
