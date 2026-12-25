"""Lintasan referensi leader. Dilacak dengan cascaded PID JKSU, sama di semua pengujian."""
import numpy as np

START = 6.0      # s melayang di tempat sebelum bergerak, supaya pengaruh awal angin mereda
SETTLE = 6.0     # s setelah berhenti
RAMP = 1.0       # s percepatan dan perlambatan halus (lurus dan persegi)


def _leg(t, length, speed, ramp):
    """Jarak dan laju pada satu ruas dengan profil trapesium."""
    T = length / speed + ramp
    t = np.clip(t, 0, T)
    if ramp == 0:
        return speed * t, speed * float(t < T)
    v = speed * min(1.0, t / ramp, (T - t) / ramp)
    if t < ramp:
        s = speed * t * t / (2 * ramp)
    elif t < T - ramp:
        s = speed * (t - ramp / 2)
    else:
        s = length - speed * (T - t)**2 / (2 * ramp)
    return s, v


def make_trajectory(name, cfg, speed, altitude):
    """(reference(t) -> (posisi (3,1), kecepatan (3,1)), durasi, waktu saat outage dimulai)."""
    if name == "sudden_stop":
        T = cfg["stop_at"] / speed

        def ref(t):
            t = t - START
            s, v = speed * np.clip(t, 0, T), speed * float(0 <= t < T)
            return np.array([[s], [0], [-altitude]]), np.array([[v], [0], [0]])
        return ref, START + T + SETTLE, START + T - 0.5

    dirs = {"straight": [(1, 0)], "square": [(1, 0), (0, 1), (-1, 0), (0, -1)]}[name]
    length = cfg["length"] if name == "straight" else cfg["side"]
    T = length / speed + RAMP

    def ref(t):
        t = t - START
        n = min(int(max(t, 0) // T), len(dirs) - 1)
        s, v = _leg(t - n * T, length, speed, RAMP)
        p = sum((length * np.array(d, float) for d in dirs[:n]), np.zeros(2)) + s * np.array(dirs[n], float)
        vel = v * np.array(dirs[n], float)
        return np.array([[p[0]], [p[1]], [-altitude]]), np.array([[vel[0]], [vel[1]], [0]])
    total = START + len(dirs) * T
    return ref, total + SETTLE, START + 0.5 * (total - START)
