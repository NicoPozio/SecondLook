"""Test dell'app di acquisizione (app/api.py e app/storage.py).

Ogni test lavora in una cartella temporanea: data/ del repository non viene toccata.
Il detector del volto e' sostituito da una funzione finta, tranne nell'ultimo test,
che usa SCRFD vero e si salta se il modello non e' stato scaricato.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from secondlook.app import api, storage
from secondlook.eval.datasets import read_manifest, write_manifest
from secondlook.keystroke.features import PHRASE, load_keystroke_set


def typed(text, start=1000.0, hold=80.0, gap=150.0, extra=()):
    """Eventi come li manda capture.js per una frase + Invio; extra = (key, code) premuti a meta'."""
    keys = [(k, {" ": "Space"}.get(k, f"Key{k.upper()}")) for k in text]
    keys = keys[:5] + list(extra) + keys[5:] + [("Enter", "Enter")]
    events, t = [], start
    for key, code in keys:
        events += [{"type": "down", "key": key, "code": code, "t": t},
                   {"type": "up", "key": key, "code": code, "t": t + hold}]
        t += gap
    return sorted(events, key=lambda e: e["t"])


def rep(events, subject="s07", valid=True):
    return {"subject_id": subject, "session": 1, "phrase": PHRASE, "typed_text": PHRASE,
            "valid": valid, "browser": "Chrome 157", "events": events}


def jpeg(h=240, w=320):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))
    return buf.tobytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    # monkeypatch rimette i percorsi del repository alla fine del test, senza creare cartelle
    for name in ("ROOT", "DATA", "OWN", "DB_PATH", "MANIFEST", "STATION_FILE", "STATION"):
        monkeypatch.setattr(storage, name, getattr(storage, name))
    (tmp_path / "data").mkdir()
    (tmp_path / "data/station.json").write_text('{"station": "pc_test", "first": 1, "last": 10}')
    storage.init(tmp_path)
    monkeypatch.setattr(api, "check_face", lambda img: None)   # ogni foto ha un volto, salvo dove il test dice altro
    return TestClient(api.app)


def test_health(client):
    r = client.get("/api/health")
    assert r.json() == {"ok": True, "phrase": PHRASE, "station": "pc_test"}
    assert client.get("/").status_code == 200
    assert client.get("/static/capture.js").status_code == 200


def test_keystroke_saved(client, tmp_path):
    out = client.post("/api/keystroke", json=rep(typed(PHRASE))).json()
    assert out == {"repetition": 1, "sample_id": "s07_1_key_01", "valid": True, "reason": None}
    saved = json.loads((tmp_path / "data/own/s07/1/key_01.json").read_text(encoding="utf-8"))
    assert saved["valid"] is True and saved["invalid_reason"] is None and len(saved["events"]) == 62
    assert saved["station"] == "pc_test"
    rows = read_manifest(tmp_path / "data/manifest.csv")
    assert rows[0]["path"] == "data/own/s07/1/key_01.json" and rows[0]["station"] == "pc_test"


def test_shift_invalid(client):
    # Il testo e' giusto e il browser vecchio l'avrebbe contata, ma c'e' uno Shift in mezzo
    out = client.post("/api/keystroke", json=rep(typed(PHRASE, extra=[("Shift", "ShiftLeft")]))).json()
    assert out["valid"] is False
    assert "Shift" in out["reason"]


def test_browser_invalid(client):
    out = client.post("/api/keystroke", json=rep(typed(PHRASE), valid=False)).json()
    assert out["valid"] is False and "browser" in out["reason"]


def test_subject_codes(client):
    assert client.get("/api/subject/s07").json() == {"ok": True, "station": "pc_test"}
    r = client.get("/api/subject/s15")                       # fuori dal blocco s01-s10
    assert r.status_code == 422 and "pc_test" in r.json()["detail"]
    for bad in ("S07", "s7", "s007", "x"):
        assert client.get(f"/api/subject/{bad}").status_code == 422
    assert "scrivi il codice" in storage.check_subject("")


def test_missing_station(tmp_path, monkeypatch):
    # Senza station.json il server non parte, ma l'app si importa (lo fa gia' questo file)
    for name in ("ROOT", "DATA", "OWN", "DB_PATH", "MANIFEST", "STATION_FILE", "STATION"):
        monkeypatch.setattr(storage, name, getattr(storage, name))
    with pytest.raises(RuntimeError, match="station.json"):
        storage.init(tmp_path)


def test_old_manifest(client, tmp_path):
    # Un manifest senza la colonna station ferma l'avvio invece di mescolare formati
    (tmp_path / "data/manifest.csv").write_text("subject_id,source,session,trait,sample_id,path,split\n")
    with pytest.raises(RuntimeError, match="colonne diverse"):
        storage.init(tmp_path)


def test_manifest_rewrite(client, tmp_path):
    # read_manifest + write_manifest (come per lo split della Fase 4b) non perde la postazione
    client.post("/api/keystroke", json=rep(typed(PHRASE)))
    path = tmp_path / "data/manifest.csv"
    rows = read_manifest(path)
    rows[0]["split"] = "test"
    write_manifest(rows, path)
    again = read_manifest(path)
    assert again[0]["split"] == "test" and again[0]["station"] == "pc_test"


def test_bad_requests(client, tmp_path):
    assert client.post("/api/keystroke", json=rep(typed(PHRASE), subject="../x")).status_code == 422
    assert client.post("/api/keystroke", json=rep(typed(PHRASE)) | {"phrase": "altra"}).status_code == 422
    assert client.post("/api/keystroke", json=rep(typed(PHRASE)) | {"session": 3}).status_code == 422
    assert client.post("/api/keystroke", json=rep(typed(PHRASE), subject="s15")).status_code == 422
    assert not (tmp_path / "data/own/x").exists() and not (tmp_path / "data/own/s15").exists()


def test_numbering_gaps(client, tmp_path):
    # Se un file viene tolto a mano non si deve riusare il suo numero
    folder = tmp_path / "data/own/s07/1"
    folder.mkdir(parents=True)
    (folder / "key_01.json").write_text("{}")
    (folder / "key_03.json").write_text("{}")
    out = client.post("/api/keystroke", json=rep(typed(PHRASE))).json()
    assert out["repetition"] == 4
    assert (folder / "key_03.json").read_text() == "{}"


def test_photo_saved(client, tmp_path):
    r = client.post("/api/photo", data={"subject_id": "s07", "session": 2},
                    files={"file": ("f.jpg", jpeg(), "image/jpeg")})
    assert r.json() == {"index": 1, "sample_id": "s07_2_face_01"}
    assert (tmp_path / "data/own/s07/2/face_01.jpg").read_bytes() == jpeg()


def test_photo_not_jpeg(client, tmp_path):
    r = client.post("/api/photo", data={"subject_id": "s07", "session": 1},
                    files={"file": ("f.jpg", b"\xff\xd8 non e' un jpeg", "image/jpeg")})
    assert r.status_code == 422
    assert not (tmp_path / "data/own/s07").exists()


@pytest.mark.skip(reason="controllo del volto disattivato in api.photo (15 dicembre): riattivarlo insieme a check_face")
def test_photo_no_face(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "check_face", lambda img: "Nessun volto trovato.")
    r = client.post("/api/photo", data={"subject_id": "s07", "session": 1},
                    files={"file": ("f.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 422 and r.json()["detail"] == "Nessun volto trovato."
    assert not list((tmp_path / "data").rglob("*.jpg"))
    assert not (tmp_path / "data/manifest.csv").exists()


def test_face_rule():
    # Il volto piu' grande decide; i volti piccoli sullo sfondo (un quadro) si ignorano
    me = [100, 100, 400, 420]                                # lato 300
    painting = [600, 50, 660, 120]                           # lato 60
    friend = [450, 120, 700, 400]                            # lato 250
    assert api.face_problem([me]) is None
    assert api.face_problem([me, painting]) is None
    assert "altra persona" in api.face_problem([me, friend])
    assert api.face_problem([]).startswith("Nessun volto")
    assert "piccolo" in api.face_problem([[0, 0, 80, 90]])


def test_delete_subject(client, tmp_path):
    for subject in ("s07", "s08"):
        client.post("/api/keystroke", json=rep(typed(PHRASE), subject=subject))
        client.post("/api/photo", data={"subject_id": subject, "session": 1},
                    files={"file": ("f.jpg", jpeg(), "image/jpeg")})
    assert storage.delete_subject("s07") == 2
    assert not (tmp_path / "data/own/s07").exists()
    assert {r["subject_id"] for r in read_manifest(tmp_path / "data/manifest.csv")} == {"s08"}
    # dopo la cancellazione lo stesso codice riparte da 1 senza errori del database
    assert client.post("/api/keystroke", json=rep(typed(PHRASE))).json()["repetition"] == 1


def test_loader_any_cwd(client, tmp_path, monkeypatch):
    # I file scritti dall'app si leggono con load_keystroke_set anche lanciando da un'altra cartella
    client.post("/api/keystroke", json=rep(typed(PHRASE)))
    client.post("/api/keystroke", json=rep(typed(PHRASE, extra=[("Shift", "ShiftLeft")])))
    elsewhere = tmp_path / "altrove"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    ks, skipped = load_keystroke_set(read_manifest(tmp_path / "data/manifest.csv"), root=tmp_path)
    assert ks.X.shape == (1, 91)
    assert "Shift" in skipped["s07_1_key_02"]


def test_check_face_real():
    model = Path.home() / ".insightface/models/buffalo_l/det_10g.onnx"
    if not model.exists():
        pytest.skip("modello buffalo_l non scaricato")
    blank = np.full((480, 640, 3), 128, np.uint8)
    assert api.check_face(blank).startswith("Nessun volto")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))