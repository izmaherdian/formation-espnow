from .base import Controller


class P(Controller):
    """v = kp * e, dengan e = leader + offset - posisi sendiri. Kontroler yang diterbangkan di tesis."""
    params = ("kp",)

    def command(self, obs):
        return self.g["kp"] * obs.error
