"""Test di scripts/eval_keystroke.py: il protocollo del benchmark CMU."""

import sys
from pathlib import Path

import numpy as np
import pytest

from secondlook.eval.datasets import CMU_FILE, KeystrokeSet

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_keystroke import PUBLISHED, distances, evaluate, subject_scores  # noqa: E402


def test_distances_by_hand():
    enroll = np.array([[100.0, 50.0], [110.0, 70.0]])        # mu = (105, 60), a = (5, 10)
    probe = np.array([[115.0, 40.0]])
    assert distances(probe, enroll, "scaled") == pytest.approx([4.0])        # 10/5 + 20/10
    assert distances(probe, enroll, "manhattan") == pytest.approx([30.0])    # 10 + 20
    assert distances(probe, enroll, "euclidean") == pytest.approx([np.sqrt(500)])   # radice(100 + 400)
    with pytest.raises(ValueError):
        distances(probe, enroll, "coseno")


def _mini():
    """3 persone x 4 ripetizioni, 1 tempo: A scrive intorno a 100, B a 200, C a 300."""
    X = np.array([[100.0], [102.0], [101.0], [99.0],
                  [200.0], [205.0], [201.0], [199.0],
                  [300.0], [310.0], [305.0], [295.0]])
    subject = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 4)
    return KeystrokeSet(X=X, subject=subject, session=np.ones(12, int),
                        rep=np.tile(np.arange(1, 5), 3), features=["H.x"])


def test_protocol_split_by_hand():
    data = _mini()
    # n_train 2: template di A da 100 e 102 (mu 101, a 1); genuine 101 e 99;
    # impostori: la prima di B (200) e la prima di C (300)
    genuine, impostor = subject_scores(data, "A", "manhattan", n_train=2, n_impostor=1)
    assert genuine == pytest.approx([0.0, 2.0])        # |101 - 101|, |99 - 101|
    assert impostor == pytest.approx([99.0, 199.0])    # |200 - 101|, |300 - 101|


def test_well_separated_people_have_zero_eer():
    r = evaluate(_mini(), "scaled", n_train=2, n_impostor=1)
    assert set(r["per_subject"]) == {"A", "B", "C"}
    assert r["eer_mean"] == pytest.approx(0.0)          # ognuno scrive lontanissimo dagli altri


def test_reproduces_published_benchmark():
    path = Path("data/keystroke/cmu") / CMU_FILE
    if not path.exists():
        pytest.skip("benchmark CMU non scaricato")
    from secondlook.eval.datasets import cmu_keystroke

    data = cmu_keystroke(path)
    for method, (mean, sd) in PUBLISHED.items():
        r = evaluate(data, method)
        assert r["eer_mean"] == pytest.approx(mean, abs=0.001)   # i numeri dell'articolo
        assert r["eer_sd"] == pytest.approx(sd, abs=0.001)
