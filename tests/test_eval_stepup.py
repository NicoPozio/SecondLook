"""Test di scripts/eval_stepup.py: soglie a parita' di FAR e degradazione delle foto."""

import sys
from pathlib import Path

import numpy as np
import pytest

from secondlook.eval.simulated import degrade
from secondlook.fusion.normalize import Normalizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_stepup import average, threshold_at_far, threshold_for_count, tune_policy  # noqa: E402


def test_threshold_for_count_by_hand():
    v = [0.60, 0.48, 0.55, 0.51, 0.53]
    assert threshold_for_count(v, 2) == 0.51                  # passano 0.48 e 0.51
    assert threshold_for_count([0.48, 0.51, 0.51, 0.55], 2) == 0.48   # pareggio: con 0.51 ne passerebbero 3
    assert threshold_for_count(v, 0) < 0.48                   # non passa nessuno
    assert threshold_for_count(v, 5) == np.inf                # passano tutti


def test_threshold_at_far():
    unknown = np.linspace(0.40, 0.99, 120)                    # 120 sconosciuti
    t = threshold_at_far(unknown, 0.05)                       # ne possono entrare 6
    assert (unknown <= t).sum() == 6


def test_tune_policy_keeps_far():
    # 10 sconosciuti di tuning, FAR 20% -> ne possono entrare 2
    d1 = np.array([0.50, 0.55, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99])
    rel = np.array([5, -5, -5, -5, -5, -5, 5, 5, 5, 5], dtype=float)   # i primi 6 hanno affidabilita' bassa (tranne il 1o)
    s_key = np.array([90, 20, 30, 95, 95, 95, 95, 95, 95, 95], dtype=float)
    unknown = np.ones(10, bool)
    pol = tune_policy(0.0, d1, s_key, rel, unknown, t_face=0.52,
                      norm_face=Normalizer("minmax", 0.4, 1.0), norm_key=Normalizer("minmax", 10, 100),
                      w=0.5, target=0.2)
    # senza step-up entra gia' il primo (0.50 <= 0.52): resta posto per 1 sola fusione
    stepped = rel < 0.0
    fused = 0.5 * (d1 - 0.4) / 0.6 + 0.5 * (s_key - 10) / 90
    entered = (~stepped & (d1 <= 0.52)).sum() + (stepped & (fused <= pol.t_fused)).sum()
    assert entered == 2


def test_degrade_keeps_size_and_removes_detail():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (250, 250, 3), dtype=np.uint8)   # rumore: tutto dettaglio fine
    out = degrade(img, 8)
    assert out.shape == img.shape and out.dtype == img.dtype
    assert out.std() < img.std() / 3                            # il dettaglio fine sparisce
    assert degrade(img, 1) is img                               # fattore 1: nessuna degradazione


def test_average_over_seeds():
    def run(frr):
        point = {"target_rate": 0.2, "step_up_rate": 0.2, "FRR": frr, "FAR": 0.05, "swaps_accepted": 0}
        return {"curves": {"relative": [point]}, "references": {"face_only": point}}
    m = average([run(f) for f in (0.153, 0.161, 0.127, 0.144, 0.169)])
    p = m["curves"]["relative"][0]
    assert m["n_seeds"] == 5
    assert p["FRR"] == pytest.approx(0.1508)                       # media
    assert p["FRR_sd"] == pytest.approx(np.std([0.153, 0.161, 0.127, 0.144, 0.169], ddof=1))
