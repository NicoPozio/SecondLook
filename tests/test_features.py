"""Test di keystroke/features.py: dagli eventi dell'app ai tempi."""

import json

import numpy as np
import pytest

from secondlook.keystroke.features import (PHRASE, InvalidRepetition, extract_features,
                                           feature_names, keystrokes, load_keystroke_set)


def ev(kind, key, t, code=None):
    """Un evento come lo salva l'app."""
    code = code or {" ": "Space", "Enter": "Enter", "Backspace": "Backspace"}.get(key, f"Key{key.upper()}")
    return {"type": kind, "key": key, "code": code, "t": t}


# "ogn" + Invio, con la n premuta prima che la g sia rilasciata
OGN = [ev("down", "o", 0), ev("up", "o", 90),
       ev("down", "g", 150), ev("down", "n", 210), ev("up", "g", 230), ev("up", "n", 300),
       ev("down", "Enter", 400), ev("up", "Enter", 480)]


def typed(text, start=0.0, hold=80.0, gap=150.0):
    """Eventi finti di una frase digitata con ritmo regolare (+ Invio)."""
    events, t = [], start
    for k in list(text) + ["Enter"]:
        events += [ev("down", k, t), ev("up", k, t + hold)]
        t += gap
    return events


def test_pairs_overlapping_keys():
    ks = keystrokes(OGN)
    assert [(k.key, k.down, k.up) for k in ks] == [("o", 0, 90), ("g", 150, 230),
                                                   ("n", 210, 300), ("Enter", 400, 480)]


def test_ogn_by_hand():
    x = extract_features(OGN, phrase="ogn")
    #                  H.o DD.o.g UD.o.g H.g DD.g.n UD.g.n H.n DD.n.R UD.n.R H.Return
    assert x.tolist() == [90, 150, 60, 80, 60, -20, 90, 190, 100, 80]
    assert feature_names("ogn")[:7] == ["H.00.o", "DD.00.o.01.g", "UD.00.o.01.g", "H.01.g",
                                        "DD.01.g.02.n", "UD.01.g.02.n", "H.02.n"]
    assert feature_names("ogn")[-1] == "H.03.Return"


def test_full_phrase_has_91_times():
    x = extract_features(typed(PHRASE))
    assert x.shape == (91,) and len(feature_names()) == 91
    assert feature_names()[1] == "DD.00.o.01.g" and "H.04.space" in feature_names()
    assert set(x[0::3]) == {80.0}                       # tutti gli H: ritmo regolare, 80 ms


def test_auto_repeat_is_ignored():
    events = OGN[:1] + [ev("down", "o", 40)] + OGN[1:]   # tasto tenuto giu': down ripetuto
    assert extract_features(events, phrase="ogn").tolist()[:3] == [90, 150, 60]


def test_invalid_repetitions_are_refused():
    with pytest.raises(InvalidRepetition, match="atteso 'g', premuto 'h'"):
        extract_features(typed("ohn"), phrase="ogn")                       # errore di battitura
    # "og", poi Backspace, poi di nuovo "g" e "n": corretta a mano, quindi non vale
    backspace = typed("og")[:4] + [ev("down", "Backspace", 300), ev("up", "Backspace", 350)]
    with pytest.raises(InvalidRepetition, match="atteso 'n', premuto 'Backspace'"):
        extract_features(backspace + typed("gn", start=450), phrase="ogn")
    with pytest.raises(InvalidRepetition, match="mai rilasciati"):
        extract_features(OGN[:-1], phrase="ogn")                            # Invio mai rilasciato
    extra = typed("ogn") + [ev("down", "x", 900), ev("up", "x", 950)]      # un tasto dopo l'Invio
    with pytest.raises(InvalidRepetition, match="premuti 5 tasti, attesi 4"):
        extract_features(extra, phrase="ogn")


def test_load_keystroke_set(tmp_path):
    rows = []
    for i, (events, valid) in enumerate([(typed(PHRASE), True), (typed(PHRASE, gap=170), True),
                                         (typed("ogni persona scrive a mdoo suo"), True),
                                         (typed(PHRASE), False)], start=1):
        path = tmp_path / f"key_{i:02d}.json"
        path.write_text(json.dumps({"subject_id": "s07", "session": 1, "repetition": i,
                                    "phrase": PHRASE, "valid": valid, "events": events}))
        rows.append({"subject_id": "s07", "source": "own", "session": "1", "trait": "keystroke",
                     "sample_id": f"s07_1_key_{i:02d}", "path": str(path), "split": ""})
    rows.append({"subject_id": "s07", "trait": "face", "sample_id": "s07_1_face_01", "path": "x.jpg"})
    k, skipped = load_keystroke_set(rows)
    assert k.X.shape == (2, 91)                          # 2 valide su 4 ripetizioni (la foto si ignora)
    assert k.subject.tolist() == ["s07", "s07"] and k.rep.tolist() == [1, 2] and k.session.tolist() == [1, 1]
    assert k.X[1, 1] == pytest.approx(170.0)             # DD con passo 170 ms
    assert set(skipped) == {"s07_1_key_03", "s07_1_key_04"}
    assert "atteso 'o', premuto 'd'" in skipped["s07_1_key_03"]
    assert skipped["s07_1_key_04"] == "segnata non valida dall'app"
