"""Geometri formasi segitiga."""
import numpy as np


def follower_offsets(side, half_angle_deg):
    """Offset horizontal (2, 2) tiap follower terhadap leader: kolom 0 kiri, kolom 1 kanan.
    Tetap di NED, tidak ikut berputar."""
    a = np.deg2rad(half_angle_deg)
    return side * np.array([[-np.cos(a), -np.cos(a)], [-np.sin(a), np.sin(a)]])


def shape(leader, left, right):
    """Tiga sisi, tiga sudut dalam, dan dua sudut leader-follower (derajat). Masukan (2, ...)."""
    a, b, c = left - leader, right - leader, right - left
    la, lb, lc = (np.sqrt((v**2).sum(0)) for v in (a, b, c))
    ang = lambda u, v, lu, lv: np.degrees(np.arccos(np.clip((u * v).sum(0) / np.maximum(lu * lv, 1e-9), -1, 1)))
    inner = np.stack([ang(a, b, la, lb), ang(-a, c, la, lc), ang(-b, -c, lb, lc)])
    bearing = np.degrees(np.stack([np.arctan2(-a[1], -a[0]), np.arctan2(b[1], -b[0])]))
    return np.stack([la, lb, lc]), inner, bearing
