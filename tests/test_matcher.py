"""Test di keystroke/matcher.py: template e distanza di Manhattan scalata."""

import numpy as np
import pytest

from secondlook.keystroke.matcher import MIN_SCALE, make_template, score, scores

# dati veri del CMU, persona s002, colonne H.period, UD.period.t, H.t (in ms)
ENROLL = np.array([[149.1, 248.8, 106.9],
                   [111.1, 234.0, 69.4],
                   [132.8, 74.4, 73.1],
                   [129.1, 122.4, 105.9],
                   [124.9, 106.8, 89.5]])
GENUINE = np.array([139.4, 94.9, 81.3])      # 6a ripetizione di s002
IMPOSTOR = np.array([133.3, 130.3, 124.6])   # 1a ripetizione di s003


def test_template_by_hand():
    t = make_template(ENROLL)
    assert t.n == 5
    assert t.mean == pytest.approx([129.4, 157.28, 88.96], abs=0.01)
    # H.period: (19.7 + 18.3 + 3.4 + 0.3 + 4.5) / 5 = 9.24
    assert t.scale == pytest.approx([9.24, 67.30, 14.17], abs=0.01)


def test_scores_by_hand():
    t = make_template(ENROLL)
    assert score(GENUINE, t) == pytest.approx(2.55, abs=0.01)    # 1.08 + 0.93 + 0.54
    assert score(IMPOSTOR, t) == pytest.approx(3.34, abs=0.01)   # 0.42 + 0.40 + 2.52
    assert score(GENUINE, t) < score(IMPOSTOR, t)                # la persona giusta e' piu' vicina
    assert scores(np.vstack([GENUINE, IMPOSTOR]), t) == pytest.approx([score(GENUINE, t), score(IMPOSTOR, t)])


def test_template_itself_is_close():
    t = make_template(ENROLL)
    assert score(t.mean, t) == 0.0                               # la media e' a distanza 0


def test_zero_variability_does_not_divide_by_zero():
    rows = np.array([[100.0, 50.0], [100.0, 70.0]])             # prima colonna sempre uguale
    t = make_template(rows)
    assert t.scale[0] == MIN_SCALE
    assert np.isfinite(score(np.array([103.0, 60.0]), t))        # |103 - 100| / 1 + 0 / 10 = 3
    assert score(np.array([103.0, 60.0]), t) == pytest.approx(3.0)


def test_errors():
    with pytest.raises(ValueError, match="almeno 2"):
        make_template(ENROLL[:1])                                # una sola ripetizione
    with pytest.raises(ValueError, match="tempi"):
        score(np.array([1.0, 2.0]), make_template(ENROLL))       # colonne diverse
