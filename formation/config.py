"""Membaca konfigurasi, menyusun daftar kasus, dan mendata nilai yang belum ditentukan."""
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
FILES = ("base", "controllers", "scenarios")


@dataclass(frozen=True)
class Case:
    """Satu kondisi uji. Belum termasuk kontroler dan seed."""
    scenario: str
    trajectory: str
    conditions: dict      # nominal + perubahan dari skenario
    seeds: int


def load(config_dir=CONFIG_DIR):
    return {name: yaml.safe_load((Path(config_dir) / f"{name}.yaml").read_text()) for name in FILES}


def undecided(node, path=""):
    """Alamat semua nilai null, misalnya 'controllers.PID.kp'."""
    if node is None:
        return [path]
    if isinstance(node, dict):
        return [p for k, v in node.items() for p in undecided(v, f"{path}.{k}" if path else str(k))]
    return []


def expand_cases(scenarios):
    cases = []
    for name, sc in scenarios["scenarios"].items():
        fixed = {**scenarios["nominal"], **sc.get("set", {})}
        sweep = sc.get("sweep", {})
        if len(sweep) > 1:
            raise ValueError(f"{name}: hanya satu besaran yang boleh di-sweep")
        points = [{k: v} for k, vals in sweep.items() for v in vals] or [{}]
        for changed in (fixed, *points):
            unknown = set(changed) - set(scenarios["nominal"])
            if unknown:
                raise ValueError(f"{name}: tidak dikenal di 'nominal': {sorted(unknown)}")
        seeds = 1 if sc.get("deterministic") else sc.get("seeds", scenarios["seeds"])
        for traj in sc["trajectories"]:
            if traj not in scenarios["trajectories"]:
                raise ValueError(f"{name}: lintasan '{traj}' tidak ada")
            cases += [Case(name, traj, {**fixed, **p}, seeds) for p in points]
    return cases
