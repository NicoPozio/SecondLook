"""Test di fusion/stepup.py: politica di step-up, fusione e conteggio degli errori."""

import numpy as np
import pytest

from secondlook.fusion.normalize import Normalizer
from secondlook.fusion.stepup import StepupPolicy, decide, fused_scores, outcomes

POLICY = StepupPolicy(tau=0.0, t_face=0.60, t_fused=0.40, w=0.5,
                      norm_face=Normalizer("minmax", 0.20, 1.00), norm_key=Normalizer("minmax", 10.0, 100.0))

# i quattro login dell'esempio:     A             B (sconosciuto)   C               D (Mario scambiato)
CANDIDATES = ["Tony_Blair", "Gordon_Brown", "Adrien_Brody", "Luigi"]
D1 = [0.35, 0.55, 0.58, 0.50]
SRR = [0.6, -0.3, -0.1, 0.2]
S_KEY = [np.nan, 80.0, 30.0, np.nan]          # il keystroke c'e' solo dove scatta lo step-up
TRUE = ["Tony_Blair", None, "Adrien_Brody", "Mario"]


def test_fused_by_hand():
    assert fused_scores(0.55, 80.0, POLICY) == pytest.approx(0.5 * 0.4375 + 0.5 * 70 / 90)   # 0.6076
    assert fused_scores(0.58, 30.0, POLICY) == pytest.approx(0.5 * 0.475 + 0.5 * 20 / 90)    # 0.3486


def test_the_four_logins():
    accepted, stepped = decide(CANDIDATES, D1, SRR, S_KEY, POLICY)
    assert stepped.tolist() == [False, True, True, False]
    assert accepted.tolist() == ["Tony_Blair", None, "Adrien_Brody", "Luigi"]
    r = outcomes(accepted, TRUE, stepped)
    assert (r["false_rejects"], r["swaps_accepted"], r["false_accepts"]) == (1, 1, 0)
    assert r["FRR"] == pytest.approx(1 / 3) and r["FAR"] == 0.0
    assert r["step_up_rate"] == 0.5 and r["step_up_rate_unknown"] == 1.0


def test_step_up_saves_login_b():
    # solo volto (tau = -inf): lo sconosciuto B entra, perche' 0.55 <= 0.60
    face_only = StepupPolicy(**{**POLICY.__dict__, "tau": -np.inf})
    accepted, stepped = decide(CANDIDATES, D1, SRR, S_KEY, face_only)
    assert not stepped.any() and accepted[1] == "Gordon_Brown"
    assert outcomes(accepted, TRUE, stepped)["FAR"] == 1.0


def test_always_both():
    always = StepupPolicy(**{**POLICY.__dict__, "tau": np.inf})
    s_key = [20.0, 80.0, 30.0, 95.0]           # Mario digita col suo ritmo: lontano dal template di Luigi
    accepted, stepped = decide(CANDIDATES, D1, SRR, s_key, always)
    assert stepped.all()
    assert accepted.tolist() == ["Tony_Blair", None, "Adrien_Brody", None]   # lo scambio di Mario e' fermato
    r = outcomes(accepted, TRUE, stepped)
    assert r["swaps_accepted"] == 0 and r["false_rejects"] == 1             # Mario resta fuori, ma non entra come Luigi


def test_rejected_genuine_is_a_false_reject_not_a_swap():
    r = outcomes([None], ["Tony_Blair"], [False])
    assert (r["false_rejects"], r["swaps_accepted"], r["FRR"]) == (1, 0, 1.0)
