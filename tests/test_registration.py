"""Test della registrazione dal vivo (registration.py e le richieste in app/demo.py), con volti finti."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from secondlook.app import demo
from secondlook.keystroke.features import InvalidRepetition
from secondlook.registration import N_PHOTOS, N_PHRASES, DifferentPerson, Registration, Users
from test_login import make_login, typed

S01, NEW, OTHER = [1.0, 0.05, 0.0], [-1.0, 0.2, 0.1], [0.0, 0.0, -1.0]


def filled(face, replaces="", hold=80.0) -> Registration:
    r = Registration(replaces=replaces)
    g = make_login().gallery
    for _ in range(N_PHOTOS):
        r.add_photo(face, g, 0.4)
    for k in range(N_PHRASES):
        r.add_phrase(typed(hold + k, 150))
    return r


def test_similar_person_is_reported_once():
    r, g = Registration(), make_login().gallery
    assert r.add_photo(S01, g, 0.4) == "s01"
    assert r.add_photo(S01, g, 0.4) == ""
    assert Registration().add_photo(NEW, g, 0.4) == ""


def test_photo_of_someone_else_is_refused():
    r, g = Registration(), make_login().gallery
    r.add_photo(NEW, g, 0.4)
    with pytest.raises(DifferentPerson):
        r.add_photo(OTHER, g, 0.4)
    assert len(r.faces) == 1


def test_wrong_phrase_does_not_count():
    r = Registration()
    with pytest.raises(InvalidRepetition):
        r.add_phrase(typed(text="ogni persona"))
    assert r.times == []


def test_save_adds_and_delete_removes(tmp_path):
    base = make_login().gallery
    users = Users(tmp_path / "users", base)
    assert users.gallery().people == ["s01", "s02", "s03"]
    assert users.save(filled(NEW)) == "d01"
    assert users.gallery().people == ["d01", "s01", "s02", "s03"]
    assert users.gallery().rank(NEW)[0][0] == "d01"
    assert base.people == ["s01", "s02", "s03"]                  # i 18 non si toccano
    assert users.delete("d01") and users.list() == []
    assert not users.delete("s01") and not users.delete("../gallery")


def test_new_code_takes_the_place_of_the_old_one(tmp_path):
    users = Users(tmp_path / "users", make_login().gallery)
    users.save(filled(S01, replaces="s01"))
    assert users.gallery().people == ["d01", "s02", "s03"]
    users.save(filled(S01, replaces="d01"))                      # si registra ancora: resta solo l'ultimo
    assert users.gallery().people == ["d02", "s02", "s03"]
    users.delete("d01")
    assert users.gallery().people == ["d02", "s02", "s03"]       # s01 resta sostituito: niente doppio
    users.delete("d02")
    assert users.gallery().people == ["s01", "s02", "s03"]       # il vecchio codice torna


def test_incomplete_registration_is_not_saved(tmp_path):
    with pytest.raises(ValueError):
        Users(tmp_path / "users", make_login().gallery).save(Registration())
    assert not (tmp_path / "users").exists()


class FakeEmbedder:
    """Foto chiara = s01, foto grigia = persona nuova, foto nera = nessun volto."""

    def embed(self, img, select):
        level = int(img.mean())
        if level < 10:
            raise ValueError("No face detected")
        return type("Sample", (), {"embedding": np.array(S01 if level > 150 else NEW)})


@pytest.fixture
def client(monkeypatch, tmp_path):
    login = make_login()
    monkeypatch.setattr(demo, "load_login", lambda: (login, Users(tmp_path / "users", login.gallery)))
    monkeypatch.setattr(demo, "load_embedder", FakeEmbedder)
    with TestClient(demo.app) as c:
        yield c


def photo(level):
    ok, buf = cv2.imencode(".jpg", np.full((40, 40, 3), level, np.uint8))
    return {"file": ("face.jpg", buf.tobytes(), "image/jpeg")}


def register(client, level, same=False):
    url = "/api/demo/register/" + client.post("/api/demo/register", json={"consent": True}).json()["id"]
    first = client.post(url + "/photo", files=photo(level)).json()
    if same:
        client.post(url + "/replaces")
    for _ in range(N_PHOTOS - 1):
        assert client.post(url + "/photo", files=photo(level)).status_code == 200
    for k in range(N_PHRASES):
        last = client.post(url + "/phrase", json={"events": typed(80 + k, 150)}).json()
    return first, last, url


def test_register_then_login_then_delete(client):
    first, last, url = register(client, 100)
    assert first == {"photos": 1, "similar": ""} and last == {"phrases": 10, "code": "d01"}
    assert client.post(url + "/phrase", json={"events": typed()}).status_code == 410        # gia' conclusa
    assert client.post("/api/demo/face", files=photo(100)).json()["person"] == "d01"
    assert client.get("/api/demo/users").json()[0]["code"] == "d01"
    assert client.delete("/api/demo/users/d01").status_code == 200
    assert client.post("/api/demo/face", files=photo(100)).json()["person"] is None


def test_register_again_replaces_the_old_code(client):
    first, last, _ = register(client, 200, same=True)
    assert first["similar"] == "s01" and last["code"] == "d01"
    assert client.get("/api/demo/users").json()[0]["replaces"] == "s01"
    a = client.post("/api/demo/face", files=photo(200)).json()
    assert a["person"] == "d01" and a["details"]["people"] == 3


def test_register_errors(client):
    assert client.post("/api/demo/register", json={"consent": False}).status_code == 422
    assert client.post("/api/demo/register/x/photo", files=photo(100)).status_code == 410
    url = "/api/demo/register/" + client.post("/api/demo/register", json={"consent": True}).json()["id"]
    assert client.post(url + "/photo", files=photo(0)).status_code == 422
    assert client.delete("/api/demo/users/s01").status_code == 404
    assert client.get("/registra").status_code == 200 and client.get("/static/common.js").status_code == 200
