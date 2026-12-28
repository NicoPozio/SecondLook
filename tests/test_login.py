"""Test di login.py e del server della demo (app/demo.py), con volti finti e tempi finti.

Gallery: s01, s02, s03, volti di 3 numeri perpendicolari tra loro. Una foto "e'" il vettore che le si da'.
"""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from secondlook.app import demo
from secondlook.fusion.config import TAU, LoginConfig
from secondlook.fusion.normalize import Normalizer
from secondlook.fusion.stepup import StepupPolicy
from secondlook.gallery import Gallery
from secondlook.registration import Users
from secondlook.keystroke.features import PHRASE, InvalidRepetition, extract_features
from secondlook.login import TICKET_SECONDS, BadTicket, Login, NoFace, face_embedding

CLEAR = [1.0, 0.1, 0.0]                 # vicinissimo a s01, lontano dagli altri
DOUBTFUL = [1.0, 0.95, 0.0]             # quasi a meta' tra s01 e s02
FAR = [1.0, -1.0, -1.0]                 # il primo e' ben staccato, ma lontano


def typed(hold=80.0, gap=150.0, text=PHRASE):
    """Gli eventi di una frase scritta con ritmo costante."""
    events = []
    for i, key in enumerate(list(text) + ["Enter"]):
        code = {" ": "Space", "Enter": "Enter"}.get(key, f"Key{key.upper()}")
        events += [{"type": "down", "key": key, "code": code, "t": i * gap},
                   {"type": "up", "key": key, "code": code, "t": i * gap + hold}]
    return events


def make_login(clock=None) -> Login:
    g = Gallery({}, {})
    for n, (p, hold, gap) in enumerate([("s01", 80, 150), ("s02", 120, 300), ("s03", 60, 220)]):
        reps = [extract_features(typed(hold + e, gap + e)) for e in (-10, 0, 10)]
        g.add(p, [np.eye(3)[n]], reps)
    config = LoginConfig(0.25, StepupPolicy(TAU, 0.40, 0.30, 0.3, Normalizer("minmax", 0.0, 1.0),
                                            Normalizer("minmax", 0.0, 1000.0)))
    return Login(g, config, **({"clock": clock} if clock else {}))


def test_clear_face_enters_without_phrase():
    a = make_login().start(CLEAR)
    assert (a["outcome"], a["person"], a["ticket"]) == ("accepted", "s01", None)
    assert a["details"]["srr"] > 0


def test_reliable_but_far_is_rejected_without_phrase():
    a = make_login().start(FAR)          # distanze 0.42, 1.58, 1.58 -> phi 0.73, ma 0.42 > 0.40
    assert (a["outcome"], a["person"], a["ticket"]) == ("rejected", None, None)


def test_doubtful_face_asks_the_phrase_and_the_right_rhythm_enters():
    login = make_login()
    a = login.start(DOUBTFUL)
    assert a["outcome"] == "phrase" and a["person"] is None and a["ticket"]
    b = login.finish(a["ticket"], typed(80, 150))
    assert (b["outcome"], b["person"]) == ("accepted", "s01")


def test_wrong_rhythm_is_rejected():
    login = make_login()
    b = login.finish(login.start(DOUBTFUL)["ticket"], typed(120, 300))     # il ritmo di s02
    assert (b["outcome"], b["person"]) == ("rejected", None)


def test_ticket_works_once():
    login = make_login()
    ticket = login.start(DOUBTFUL)["ticket"]
    login.finish(ticket, typed())
    for bad in (ticket, "inventato"):
        with pytest.raises(BadTicket):
            login.finish(bad, typed())


def test_ticket_expires():
    now = [0.0]
    login = make_login(lambda: now[0])
    ticket = login.start(DOUBTFUL)["ticket"]
    now[0] = TICKET_SECONDS
    with pytest.raises(BadTicket):
        login.finish(ticket, typed())


def test_typing_error_does_not_burn_the_ticket():
    login = make_login()
    ticket = login.start(DOUBTFUL)["ticket"]
    with pytest.raises(InvalidRepetition):
        login.finish(ticket, typed(text="ogni persona scirve a modo suo"))
    assert login.finish(ticket, typed())["outcome"] == "accepted"


class FakeEmbedder:
    """Al posto di ArcFace: il "volto" dipende dal grigio della foto; una foto nera non ha volti."""

    def embed(self, img, select):
        level = int(img.mean())
        if level < 10:
            raise ValueError("No face detected")
        return type("Sample", (), {"embedding": np.array(CLEAR if level > 150 else DOUBTFUL)})


def test_bad_webcam_reduces_the_photo():
    seen = []

    class Embedder:
        def _detect_and_choose(self, img, select):
            return None, None, 0, type("Box", (), {"bbox": np.array([100, 50, 230, 250])})     # largo 130 pixel

        def embed(self, img, select):
            seen.append(img)
            return type("Sample", (), {"embedding": np.array(CLEAR)})

    noise = np.random.default_rng(0).integers(0, 256, (300, 300, 3), dtype=np.uint8)
    assert face_embedding(Embedder(), noise)[1] == 1
    assert face_embedding(Embedder(), noise, bad_webcam=True)[1] == 10                      # 130 / 13
    assert seen[0] is noise and seen[1].shape == noise.shape and seen[1].std() < noise.std() / 3


def test_no_face():
    with pytest.raises(NoFace):
        face_embedding(FakeEmbedder(), np.zeros((20, 20, 3), np.uint8))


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


def test_server_two_requests(client):
    assert client.get("/api/demo/health").json() == {"ok": True, "phrase": PHRASE, "people": 3}
    page = client.get("/")
    assert page.status_code == 200 and "/static/demo.js" in page.text
    assert client.get("/static/demo.js").status_code == 200
    first = client.post("/api/demo/face", files=photo(200)).json()
    assert first["person"] == "s01" and first["factor"] == 1
    a = client.post("/api/demo/face", files=photo(100)).json()
    assert a["outcome"] == "phrase"
    b = client.post("/api/demo/phrase", json={"ticket": a["ticket"], "events": typed()})
    assert b.status_code == 200 and b.json()["person"] == "s01"


def test_server_errors(client):
    assert client.post("/api/demo/face", files=photo(0)).status_code == 422
    assert client.post("/api/demo/face", files={"file": ("x.jpg", b"ciao", "image/jpeg")}).status_code == 422
    assert client.post("/api/demo/phrase", json={"ticket": "x", "events": typed()}).status_code == 410
    a = client.post("/api/demo/face", files=photo(100)).json()
    wrong = client.post("/api/demo/phrase", json={"ticket": a["ticket"], "events": typed(text="ogni")})
    assert wrong.status_code == 422
