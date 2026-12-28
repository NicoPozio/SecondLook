"""Test di gallery.py, con volti e tempi finti."""

import numpy as np
import pytest

from secondlook.gallery import Gallery


def small() -> Gallery:
    """Due persone: volti di 2 numeri, tastiera di 2 tempi."""
    g = Gallery({}, {})
    g.add("s02", [[0.0, 1.0], [0.0, 5.0]], [[200, 50], [220, 70]])
    g.add("s01", [[1.0, 0.0], [3.0, 4.0]], [[90, 100], [110, 140]])
    return g


def test_rank_keeps_the_closest_photo_of_each_person():
    names, d = small().rank([4.0, 3.0])
    # s01: 1 - 0.80 = 0.20 e 1 - 0.96 = 0.04 -> 0.04;   s02: 1 - 0.60 = 0.40
    assert names == ["s01", "s02"]
    assert d == pytest.approx([0.04, 0.40])


def test_key_distance_by_hand():
    # s01: medie 100 e 120, variabilita' 10 e 20 -> |120-100|/10 + |130-120|/20 = 2.5
    assert small().key_distance("s01", [120, 130]) == pytest.approx(2.5)


def test_without_removes_only_from_the_copy():
    g = small()
    assert g.without("s01").rank([1.0, 0.0])[0] == ["s02"]
    assert g.people == ["s01", "s02"]


def test_add_again_replaces_the_old_registration():
    g = small()
    g.add("s01", [[0.0, 1.0]], [[1, 1], [3, 3]])
    assert g.people == ["s01", "s02"] and len(g.faces["s01"]) == 1 and g.keys["s01"].n == 2


def test_missing_face_is_refused_and_nothing_changes():
    g = small()
    with pytest.raises(ValueError):
        g.add("s03", [[np.nan, np.nan]], [[1, 1], [3, 3]])
    with pytest.raises(ValueError):
        g.add("s03", [[1.0, 0.0]], [[1, 1]])                     # una sola ripetizione
    assert g.people == ["s01", "s02"] and set(g.keys) == {"s01", "s02"}


def test_save_and_load(tmp_path):
    g = small()
    g.save(tmp_path / "demo" / "gallery.npz")
    h = Gallery.load(tmp_path / "demo" / "gallery.npz")
    assert h.people == g.people
    assert h.rank([4.0, 3.0])[1] == pytest.approx(g.rank([4.0, 3.0])[1])
    assert h.key_distance("s02", [205, 61]) == pytest.approx(g.key_distance("s02", [205, 61]))
