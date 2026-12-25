"""Memeriksa kerangka: konfigurasi konsisten dan semua modul tersambung."""
import importlib
import pkgutil

import pytest

import formation
from formation.config import expand_cases, load, undecided
from formation.controllers import CONTROLLERS, Controller

cfg = load()


def test_all_modules_import():
    for m in pkgutil.walk_packages(formation.__path__, "formation."):
        importlib.import_module(m.name)


def test_controllers_match_config():
    assert set(CONTROLLERS) == set(cfg["controllers"])
    assert all(issubclass(c, Controller) for c in CONTROLLERS.values())


def test_timing_divides_evenly():
    t = cfg["base"]["timing"]
    for hz in (t["control_hz"], t["tx_hz"], cfg["base"]["sensor"]["gps_hz"]):
        steps = 1 / hz / t["dt_physics"]
        assert steps == pytest.approx(round(steps)) and steps >= 1


def test_leader_slower_than_follower_limit():
    assert cfg["base"]["leader"]["speed"] < cfg["base"]["follower"]["v_max_axis"]


def test_outages_shorter_than_failsafe():
    longest = max(c.conditions["outage_s"] for c in expand_cases(cfg["scenarios"]))
    assert longest < cfg["base"]["failsafe"]["hover_after"]


def test_nothing_left_undecided():
    assert undecided(cfg) == []


def test_apf_repulsion_is_off_in_normal_formation():
    assert cfg["controllers"]["APF"]["influence_radius"] < cfg["base"]["formation"]["side"]


def test_test_seeds_and_tuning_seeds_are_separate():
    sc = cfg["scenarios"]
    assert sc["first_seed"] + sc["seeds"] <= 1000


def test_cases():
    cases = expand_cases(cfg["scenarios"])
    assert {c.scenario for c in cases} == set(cfg["scenarios"]["scenarios"])
    keys = [(c.scenario, c.trajectory, tuple(c.conditions.items())) for c in cases]
    assert len(keys) == len(set(keys))


def test_unknown_condition_is_rejected():
    bad = {**cfg["scenarios"], "scenarios": {"x": {"sweep": {"latncy_ms": [1]}, "trajectories": ["straight"]}}}
    with pytest.raises(ValueError):
        expand_cases(bad)


def test_undecided_finds_nested_null():
    assert undecided({"a": {"b": None, "c": 0}, "d": False}) == ["a.b"]
