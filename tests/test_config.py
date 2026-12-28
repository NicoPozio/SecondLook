"""Test di fusion/config.py: le soglie salvate devono dare le stesse decisioni."""

import numpy as np

from secondlook.fusion.config import TAU, LoginConfig
from secondlook.fusion.normalize import Normalizer
from secondlook.fusion.stepup import StepupPolicy, decide
from secondlook.reliability.srr import srr


def config() -> LoginConfig:
    return LoginConfig(0.25, StepupPolicy(TAU, 0.60, 0.40, 0.5, Normalizer("minmax", 0.2, 1.0),
                                          Normalizer("minmax", 10.0, 100.0)), {"persone": 2})


def test_save_and_load(tmp_path):
    config().save(tmp_path / "demo" / "thresholds.json")
    assert LoginConfig.load(tmp_path / "demo" / "thresholds.json") == config()


def test_step_up_only_when_phi_is_not_above_the_limit():
    c = config()
    phi = np.array([0.249, 0.25, 0.251])                   # sotto, uguale, sopra
    _, stepped = decide(["s01"] * 3, [0.3] * 3, srr(phi, c.phi_bar), [20.0] * 3, c.policy)
    assert stepped.tolist() == [True, True, False]


def test_the_four_outcomes():
    c = config()
    #       volto sicuro e vicino   sicuro ma lontano   dubbio, scrive bene        dubbio, scrive male
    d1, phi, key = [0.35, 0.68, 0.58, 0.55], [0.6, 0.6, 0.1, 0.1], [np.nan, np.nan, 30.0, 80.0]
    entered, _ = decide(["s01"] * 4, d1, srr(np.array(phi), c.phi_bar), key, c.policy)
    assert entered.tolist() == ["s01", None, "s01", None]  # S_fuso = 0.349 e 0.608, soglia 0.40
