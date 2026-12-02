"""Test di eval/zoo.py: lo zoo di Doddington e le classi di Yager e Dunstone."""

import numpy as np
import pytest

from secondlook.eval.zoo import doddington, user_stats, yager_dunstone

USERS = ["Anna", "Bruno", "Carla"]
# righe = prova di, colonne = template di
D = [[0.30, 0.99, 0.79],
     [0.95, 0.55, 0.45],
     [0.85, 0.77, 0.32]]


def test_user_stats_by_hand():
    s = user_stats(D, USERS, USERS)
    assert s.genuine == pytest.approx([0.30, 0.55, 0.32])
    assert s.target == pytest.approx([0.90, 0.88, 0.62])      # Carla: (0.79 + 0.45) / 2
    assert s.attacker == pytest.approx([0.89, 0.70, 0.81])    # Bruno: (0.95 + 0.45) / 2
    assert s.impostor == pytest.approx([0.895, 0.79, 0.715])  # media di bersaglio e attaccante


def test_doddington_by_hand():
    z = doddington(user_stats(D, USERS, USERS))
    assert z == {"goats": ["Bruno"], "lambs": ["Carla"], "wolves": ["Bruno"], "sheep": ["Anna"]}


def test_yager_dunstone_by_hand():
    z = yager_dunstone(user_stats(D, USERS, USERS))
    assert z["doves"] == ["Anna"]                              # vicina a se', lontana dagli altri
    assert z["worms"] == [] and z["chameleons"] == [] and z["phantoms"] == []


def test_several_probes_and_templates_per_user():
    # due prove di Anna e due template di Bruno: le medie usano tutte le celle giuste
    d = np.array([[0.2, 0.8, 0.6],
                  [0.4, 0.9, 0.7],
                  [0.9, 0.1, 0.3]])
    s = user_stats(d, ["Anna", "Anna", "Bruno"], ["Anna", "Bruno", "Bruno"])
    assert s.users == ["Anna", "Bruno"]
    assert s.genuine == pytest.approx([0.3, 0.2])              # Anna (0.2 + 0.4) / 2; Bruno (0.1 + 0.3) / 2
    assert s.target == pytest.approx([0.9, 0.75])              # Bruno: le prove di Anna sui suoi 2 template
    assert s.attacker == pytest.approx([0.75, 0.9])


def test_user_without_probes_is_skipped():
    s = user_stats([[0.1, 0.5]], ["Anna"], ["Anna", "Bruno"])  # Bruno ha solo il template
    assert s.users == ["Anna"]
    assert np.isnan(s.target[0])                               # nessun impostore: non definito
