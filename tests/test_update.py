"""Test di fusion/update.py: le politiche, la finestra del keystroke, il passo del volto."""
import numpy as np
import pytest

from secondlook.fusion.update import KeystrokeWindow, should_update, update_face


def test_politiche():
    # never non aggiorna mai; naive se accettato; cautious se accettato E sicuro
    assert not should_update("never", True, True)
    assert should_update("naive", True, False)
    assert not should_update("naive", False, True)
    assert should_update("cautious", True, True)
    assert not should_update("cautious", True, False)
    # anchor: serve anche essere vicini al template originale
    assert should_update("anchor", True, True, anchored=True)
    assert not should_update("anchor", True, True, anchored=False)
    assert not should_update("anchor", True, False, anchored=True)
    with pytest.raises(ValueError):
        should_update("boh", True, True)


def test_finestra_esempio_del_docstring():
    # una colonna, finestra da 3: [100, 102, 98] + 90 -> [102, 98, 90], media 96.7
    w = KeystrokeWindow(np.array([[100.0], [102.0], [98.0]]), size=3)
    assert w.template.mean[0] == pytest.approx(100.0)
    w.add(np.array([90.0]))
    assert list(np.array(w.rows)[:, 0]) == [102.0, 98.0, 90.0]
    assert w.template.mean[0] == pytest.approx(96.667, abs=1e-3)


def test_contaminazione_e_deriva():
    w = KeystrokeWindow(np.array([[100.0], [102.0], [98.0]]), size=3)
    assert w.contamination() == 0.0 and w.drift() == 0.0
    w.add(np.array([130.0]), is_impostor=True)          # un impostore entra
    assert w.contamination() == pytest.approx(1 / 3)
    # media iniziale 100, scala iniziale (0 + 2 + 2) / 3 = 1.333
    # nuova finestra [102, 98, 130] -> media 110, deriva |110 - 100| / 1.333 = 7.5
    assert w.drift() == pytest.approx(7.5)
    # il template originale non cambia: 130 dista 30 / 1.333 = 22.5 dalla media iniziale 100
    assert w.score_initial(np.array([130.0])) == pytest.approx(22.5)
    for _ in range(3):                                   # tre genuini lo spingono fuori
        w.add(np.array([100.0]))
    assert w.contamination() == 0.0


def test_scala_fissa_o_ricalcolata():
    # finestra [100, 102, 98]: scala iniziale (0 + 2 + 2) / 3 = 1.333
    # tre ripetizioni identiche (100): media 100, scala ricalcolata 0 -> MIN_SCALE = 1
    fixed = KeystrokeWindow(np.array([[100.0], [102.0], [98.0]]), size=3)
    moving = KeystrokeWindow(np.array([[100.0], [102.0], [98.0]]), size=3, update_scale=True)
    for _ in range(3):
        fixed.add(np.array([100.0]))
        moving.add(np.array([100.0]))
    assert fixed.template.scale[0] == pytest.approx(4 / 3)
    assert moving.template.scale[0] == pytest.approx(1.0)
    # la stessa prova a 104 e' piu' lontana con la scala ristretta
    assert moving.score(np.array([104.0])) > fixed.score(np.array([104.0]))


def test_finestra_troppo_corta():
    with pytest.raises(ValueError):
        KeystrokeWindow(np.ones((5, 2)), size=20)


def test_passo_volto_esempio_del_docstring():
    t = update_face(np.array([1.0, 0.0]), np.array([0.6, 0.8]), alpha=0.2)
    assert t == pytest.approx([0.985, 0.171], abs=1e-3)
    assert np.linalg.norm(t) == pytest.approx(1.0)
    # alpha = 0 lascia il template com'era
    assert update_face(np.array([1.0, 0.0]), np.array([0.0, 1.0]), alpha=0.0) == pytest.approx([1.0, 0.0])
    with pytest.raises(ValueError):
        update_face(np.array([1.0, 0.0]), np.array([0.0, 1.0]), alpha=1.5)
