"""Test di eval/datasets.cmu_keystroke: il benchmark di keystroke della CMU."""

from pathlib import Path

import numpy as np
import pytest

from secondlook.eval.datasets import CMU_FILE, cmu_keystroke

# mini file finto con la stessa struttura: 2 tasti ("a", Invio) -> H.a, DD.a.Return, UD.a.Return, H.Return
FAKE = """subject,sessionIndex,rep,H.a,DD.a.Return,UD.a.Return,H.Return
s002,1,1,0.1000,0.2500,0.1500,0.0800
s002,1,2,0.1200,0.2000,0.0800,0.0900
s003,2,1,0.0900,0.0700,-0.0200,0.1000
"""


def test_fake_file_by_hand(tmp_path):
    path = tmp_path / "fake.csv"
    path.write_text(FAKE)
    k = cmu_keystroke(path, check_md5=False)
    assert k.X.shape == (3, 4)
    assert k.features == ["H.a", "DD.a.Return", "UD.a.Return", "H.Return"]
    assert k.X[0] == pytest.approx([100.0, 250.0, 150.0, 80.0])     # secondi -> millisecondi
    assert k.X[2, 2] == pytest.approx(-20.0)                         # up-down negativo: tasti sovrapposti
    assert k.subject.tolist() == ["s002", "s002", "s003"]
    assert k.session.tolist() == [1, 1, 2] and k.rep.tolist() == [1, 2, 1]
    # DD = H del primo tasto + UD verso il secondo (0.10 + 0.15 = 0.25 s)
    assert k.X[0, 1] == pytest.approx(k.X[0, 0] + k.X[0, 2])


def test_wrong_md5_is_refused(tmp_path):
    path = tmp_path / "fake.csv"
    path.write_text(FAKE)
    with pytest.raises(ValueError, match="non e' il file ufficiale"):
        cmu_keystroke(path)


def test_real_benchmark():
    path = Path("data/keystroke/cmu") / CMU_FILE
    if not path.exists():
        pytest.skip("benchmark CMU non scaricato (vedi README)")
    k = cmu_keystroke(path)
    assert k.X.shape == (20400, 31)
    subjects, counts = np.unique(k.subject, return_counts=True)
    assert len(subjects) == 51 and set(counts) == {400}               # 51 persone x 400 ripetizioni
    assert set(k.session) == set(range(1, 9))                         # 8 sessioni
    assert k.features[0] == "H.period" and k.features[-1] == "H.Return"
