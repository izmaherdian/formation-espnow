import numpy as np

from .base import Controller


class PID(Controller):
    """v = kp*e + ki*integral(e) + kd*turunan(e), dengan filter turunan dan anti-windup."""
    params = ("kp", "ki", "kd")

    def setup(self, n):
        self.prev, self.d = None, np.zeros((2, n))
        self.alpha = 1 - np.exp(-self.dt / self.g["derivative_filter"])

    def command(self, obs):
        e = obs.error
        if self.prev is not None:
            self.d = self.d + self.alpha * ((e - self.prev) / self.dt - self.d)
        self.prev = e
        u = self.g["kp"] * e + self.g["ki"] * self.integral + self.g["kd"] * self.d
        self.integrate(e, u)
        return u
