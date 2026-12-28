"""Test di scripts/eval_own.py ed embed_own.py su una raccolta finta (nessun modello, nessuna foto)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_own as eo  # noqa: E402
from embed_own import degrade_factor  # noqa: E402

from secondlook.eval.simulated import LOGIN_VECTOR_SIZE, PARTS  # noqa: E402


def fake(noise=0.3, n=14, seed=0):
    """n persone: ogni volto e' un punto a caso piu' rumore, ogni ritmo una media a caso piu' rumore."""
    rng = np.random.default_rng(seed)
    people = [f"s{i:02d}" for i in range(1, n + 1)]
    own = eo.Own(people, {p: "pc_leo" if i < n // 2 else "pc_b" for i, p in enumerate(people)}, {})
    face = {}
    for p in people:
        centre, rhythm = rng.normal(size=512), rng.uniform(80, 200, 91)
        for s in (1, 2):
            v = np.zeros((5, LOGIN_VECTOR_SIZE))
            v[:, :512] = centre + noise * rng.normal(size=(5, 512))
            v[:, 512:3403] = np.abs(rng.normal(size=(5, 2891)))
            v[:, 3403:3408] = rng.uniform(0.2, 0.9, (5, 5))
            v[:, 3408] = rng.uniform(20, 34, 5)
            face[p, s] = v
            own.key[p, s] = rhythm + rng.normal(0, 10, (10, 91))
    own.face = {None: face, 9: {(p, 2): face[p, 2] for p in people}}
    return own


@pytest.fixture(autouse=True)
def few_splits(monkeypatch):
    monkeypatch.setattr(eo, "N_SPLITS", 4)
    monkeypatch.setattr(eo, "splits", lambda people, n=4: [
        set(np.random.default_rng(s).permutation(people)[: len(people) // 2].tolist()) for s in range(n)])


def test_degrade_factor():
    assert degrade_factor(250, 13) == 19
    assert degrade_factor(10, 13) == 1


def test_per_person_keeps_the_nearest_photo():
    dist = np.array([[0.31, 0.25, 0.9, 0.8]])
    gid = np.array(["a", "a", "b", "b"])
    assert eo.per_person(dist, gid, ["a", "b"]).tolist() == [[0.25, 0.8]]


def test_unknown_never_gets_himself():
    s1 = eo.first_stage(fake(), "arcface", None)
    assert len(s1["person"]) == 2 * 14 * 5
    assert (s1["candidate"][s1["unknown"]] != s1["person"][s1["unknown"]]).all()
    assert (s1["candidate"][~s1["unknown"]] == s1["person"][~s1["unknown"]]).all()
    # stessa foto: togliendo la persona la distanza del primo puo' solo crescere
    assert (s1["d1"][s1["unknown"]] > s1["d1"][~s1["unknown"]]).all()


def test_missing_face_is_the_least_reliable():
    own = fake()
    a, b = PARTS["arcface"]
    own.face[None]["s01", 2][0, a:b] = np.nan
    s1 = eo.first_stage(own, "arcface", None)
    assert s1["candidate"][0] is None and s1["d1"][0] == np.inf and s1["rel"]["relative"][0] == -np.inf
    assert eo.phase2(own)["arcface_originali"]["faces_not_found"] == 1


def test_logins_use_the_candidate_template():
    own = fake()
    lg = eo.logins(own, "arcface", None)
    assert len(lg["person"]) == 2 * 14 * 10
    n = 14 * 10 + 6                                    # sconosciuto s01, ripetizione 6
    want = eo.scores(own.key["s01", 2][6], eo.make_template(own.key[lg["candidate"][n], 1]))[0]
    assert lg["person"][n] == "s01" and lg["true"][n] is None and lg["s_key"][n] == pytest.approx(want)
    assert (lg["idx"][6], lg["idx"][n]) == (1, 1 + 14 * 5)


def test_all_phases_on_easy_data():
    own = fake()
    r2, r5, r6a, r6b, r7 = (f(own) for f in (eo.phase2, eo.phase5, eo.phase6a, eo.phase6b, eo.phase7))
    assert r2["arcface_originali"]["rr"] == 1 and r2["arcface_originali"]["eer"] == 0
    crit = r5["arcface_originali"]["criteria"]
    assert crit["relative"]["prr"] > 0.95
    # la qualita' e' identica per la risposta giusta e per quella sbagliata della stessa foto
    assert crit["magface"]["auroc"] == pytest.approx(0.5)
    assert r6a["scaled"]["eer_per_person"] < 0.05
    assert r6b["arcface_originali"]["face_only"]["FRR"] < 0.05
    assert len(r7["keystroke"]["goats"]) == 4
    for name, r in (("2", r2), ("5", r5), ("6a", r6a), ("6b", r6b), ("7", r7)):
        eo.show(name, r)
