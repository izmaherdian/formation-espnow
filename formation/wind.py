"""Angin untuk N pengujian sekaligus, mengikuti environment/wind.py di repo JKSU."""
import numpy as np


class Wind:
    """Angin bertiup ke arah -utara (arah 180 derajat di JKSU), berlawanan dengan gerak maju leader."""

    def __init__(self, speed=0.0, base=0.0, amplitude=0.0, elevation_deg=0.0, freq_hz=0.25,
                 period=10.0, active=4.0, phase=0.0):
        """speed: bagian konstan. base/amplitude: gust. phase (s): kapan gust mulai, boleh array (N,)."""
        self.speed, self.base, self.amplitude = map(np.asarray, (speed, base, amplitude))
        self.freq, self.period, self.active, self.phase = freq_hz, period, active, np.asarray(phase)
        el = np.deg2rad(np.asarray(elevation_deg, float))
        d = np.stack(np.broadcast_arrays(-np.cos(el), np.cos(el) * np.sin(np.pi), np.sin(el)))
        self.direction = d.reshape(3, -1)

    def magnitude(self, t):
        t = t + self.phase
        on = (t % self.period) < self.active
        gust = self.base + self.amplitude * np.abs(np.sin(2 * np.pi * self.freq * t))
        return self.speed + np.where(on, gust, 0.0)

    def __call__(self, t):
        return self.direction * self.magnitude(t)


def no_wind(t):
    return np.zeros((3, 1))
