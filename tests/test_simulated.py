"""Test di eval/simulated.py: il dataset di login provvisorio LFW + CMU."""

import numpy as np
import pytest

from secondlook.eval.datasets import KeystrokeSet
from secondlook.eval.simulated import lfw_cmu_logins, summary


def fake_lfw():
    """6 persone con 5 foto (A..F) e 10 persone con 1 foto (u0..u9)."""
    rows = [{"subject_id": p, "sample_id": f"{p}_{i:04d}"} for p in "ABCDEF" for i in range(1, 6)]
    rows += [{"subject_id": f"u{k}", "sample_id": f"u{k}_0001"} for k in range(10)]
    return rows


def fake_cmu():
    """7 dattilografi x 2 sessioni x 12 ripetizioni, 2 tempi; il valore codifica chi/sessione/rip."""
    X, subject, session, rep = [], [], [], []
    for t in range(7):
        for sess in (1, 2):
            for r in range(1, 13):
                X.append([100 * t + 10 * sess + r, 50.0 + r])
                subject.append(f"s{t:03d}"), session.append(sess), rep.append(r)
    return KeystrokeSet(np.array(X, float), np.array(subject), np.array(session), np.array(rep), ["H.a", "H.b"])


def build(seed=0):
    return lfw_cmu_logins(fake_lfw(), fake_cmu(), seed=seed, n_registered=4, n_unknown=6,
                          max_probes=3, key_enroll=5)


def test_structure_and_counts():
    ds = build()
    assert len(ds.gallery_ids) == 4 and len(ds.gallery_faces) == 4
    assert all(f.endswith("_0001") for f in ds.gallery_faces)          # la prima foto e' il template
    s = summary(ds)
    assert s["tuning"]["genuine"] + s["test"]["genuine"] == 4 * 3        # 3 tentativi per registrato
    assert s["tuning"]["unknown"] == 3 and s["test"]["unknown"] == 3


def test_one_to_one_and_no_reuse():
    ds = build()
    assert len(set(ds.key_map.values())) == 4                         # ogni dattilografo a un solo utente
    sources = [a.typist for a in ds.attempts]
    assert len(sources) == len(set(sources))                          # ogni ripetizione usata una volta
    for a in ds.attempts:
        assert int(a.typist.split("/")[1]) >= 2                       # login solo dalle sessioni >= 2
        if a.true_id is not None:
            assert a.typist.startswith(ds.key_map[a.true_id])        # il registrato digita col "suo" ritmo
            assert a.face not in ds.gallery_faces                    # mai la foto del template
        else:
            assert a.typist.split("/")[0] not in ds.key_map.values()  # sconosciuti: dattilografi liberi
            assert a.person not in ds.gallery_ids


def test_templates_from_session_one():
    ds = build()
    for user, t in ds.key_templates.items():
        typist = int(ds.key_map[user][1:])
        # sessione 1, ripetizioni 1..5: H.a = 100*t + 10 + r -> media 100*t + 13
        assert t.mean[0] == pytest.approx(100 * typist + 13) and t.n == 5


def test_split_by_person():
    ds = build()
    by_person = {}
    for a in ds.attempts:
        by_person.setdefault(a.person, set()).add(a.split)
    assert all(len(v) == 1 for v in by_person.values())               # nessuna persona in tutti e due
    spare = {split: {a.typist.split("/")[0] for a in ds.attempts if a.true_id is None and a.split == split}
             for split in ("tuning", "test")}
    assert not spare["tuning"] & spare["test"]                         # dattilografi impostori separati


def test_reproducible_and_errors():
    a, b = build(seed=3), build(seed=3)
    assert a.key_map == b.key_map and [t.face for t in a.attempts] == [t.face for t in b.attempts]
    with pytest.raises(ValueError, match="persone con almeno"):
        lfw_cmu_logins(fake_lfw(), fake_cmu(), n_registered=7, n_unknown=2)
