"""Test di fusion/normalize.py: min-max, z-score e tanh."""

import numpy as np
import pytest

from secondlook.fusion.normalize import Normalizer, fit


def test_guide_example_minmax():
    # l'esempio della guida del progetto
    face = fit("minmax", [0.20, 0.45, 1.00])
    key = fit("minmax", [2.0, 12.0, 30.0])
    assert face(0.45) == pytest.approx(0.25 / 0.80)          # 0.31
    assert key(12.0) == pytest.approx(10 / 28)               # 0.36
    fused = 0.5 * face(0.45) + 0.5 * key(12.0)
    # con tutte le cifre: 0.5 * 0.3125 + 0.5 * 0.3571 = 0.3348; la guida arrotonda prima
    # (0.31 e 0.36 -> 0.155 + 0.180 = 0.335) e scrive 0.34
    assert fused == pytest.approx(0.3348, abs=0.0001)


def test_fit_by_hand():
    s = [0.2, 0.4, 0.6, 1.0]
    g = [True, True, False, False]
    assert (fit("minmax", s).a, fit("minmax", s).b) == (0.2, 1.0)
    z = fit("zscore", s)
    assert z.a == pytest.approx(0.55) and z.b == pytest.approx(np.std(s))
    t = fit("tanh", s, genuine=g)
    assert t.a == pytest.approx(0.3) and t.b == pytest.approx(0.1)   # solo 0.2 e 0.4


def test_apply_by_hand():
    assert Normalizer("zscore", 0.60, 0.20)(0.45) == pytest.approx(-0.75)
    assert Normalizer("tanh", 0.35, 0.10)(0.45) == pytest.approx(0.5 * (np.tanh(0.01) + 1))   # 0.505
    # tanh resta tra 0 e 1 anche lontano dai genuini (10 e' 96 deviazioni sopra la media)
    out = Normalizer("tanh", 0.35, 0.10)(np.array([-10.0, 0.0, 10.0]))
    assert ((out > 0) & (out < 1)).all() and out[2] == pytest.approx(0.873, abs=0.001)


def test_order_is_preserved():
    # una distanza piu' piccola resta piu' piccola: "piu' basso = piu' simile" vale ancora
    s = np.array([0.3, 0.1, 0.8, 0.5])
    for n in (fit("minmax", s), fit("zscore", s), fit("tanh", s, genuine=s < 0.4)):
        assert (np.argsort(n(s)) == np.argsort(s)).all()


def test_test_values_can_leave_minmax_range():
    n = fit("minmax", [0.2, 1.0])                   # stimato sul tuning
    assert n(1.2) == pytest.approx(1.25)            # un valore del test oltre il massimo: non si taglia


def test_errors():
    with pytest.raises(ValueError, match="sconosciuto"):
        fit("sigmoide", [1, 2])
    with pytest.raises(ValueError, match="genuini"):
        fit("tanh", [1, 2])
    with pytest.raises(ValueError, match="tutti uguali"):
        fit("minmax", [3.0, 3.0])
