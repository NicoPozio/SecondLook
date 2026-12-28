"""Il server della demo: il login dal vivo (Fase 8).

E' separato da app/api.py, il server della raccolta: cosi' non serve data/station.json, non si tocca
data/own e la raccolta resta com'era. Qui non c'e' logica biometrica: sta tutta in login.py.

Avvio (dalla radice del repository, dopo build_gallery.py e calibrate_demo.py):
    uv run uvicorn secondlook.app.demo:app
All'avvio carica ArcFace: puo' volerci anche un minuto. Il server e' pronto quando compare
"Application startup complete".

Poi aprire http://localhost:8000 con Chrome o Edge.

LE RICHIESTE
    GET  /                  la pagina (static/demo.html + static/demo.js)
    GET  /api/demo/health   e' pronto? quante persone in gallery? qual e' la frase?
    POST /api/demo/face     la foto (e "webcam scadente" si'/no)      -> login.Login.start
    POST /api/demo/phrase   il biglietto e gli eventi della tastiera  -> login.Login.finish

GLI ERRORI
    422   foto senza volto, file non JPEG, frase sbagliata: si riprova
    410   biglietto scaduto o gia' usato: si ricomincia dalla foto
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from secondlook import REPO_ROOT
from secondlook.fusion.config import LoginConfig
from secondlook.gallery import Gallery
from secondlook.keystroke.features import PHRASE, InvalidRepetition
from secondlook.login import BadTicket, Login, NoFace, face_embedding

STATIC = Path(__file__).parent / "static"
DEMO = REPO_ROOT / "data" / "demo"
MAX_PHOTO_BYTES = 10 * 1024 * 1024
_face_lock = threading.Lock()                        # una foto alla volta nelle reti


def load_login() -> Login:
    """Gallery e soglie dai file; se mancano, dice quale script lanciare."""
    for name, script in (("gallery.npz", "build_gallery.py"), ("thresholds.json", "calibrate_demo.py")):
        if not (DEMO / name).exists():
            raise RuntimeError(f"manca data/demo/{name}: lanciare  uv run python scripts/{script}")
    return Login(Gallery.load(DEMO / "gallery.npz"), LoginConfig.load(DEMO / "thresholds.json"))


def load_embedder():
    """Carica ArcFace e lo prova su un'immagine vuota, cosi' il primo login non aspetta."""
    from secondlook.face.embed import FaceEmbedder

    embedder = FaceEmbedder()
    embedder.faces(np.zeros((720, 1280, 3), np.uint8))
    embedder.embed_crop(np.zeros((112, 112, 3), np.uint8))
    return embedder


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.login = load_login()
    app.state.embedder = load_embedder()
    yield


app = FastAPI(title="SecondLook - demo del login", lifespan=lifespan)


class Event(BaseModel):
    """Un singolo keydown o keyup, come nella raccolta."""

    type: Literal["down", "up"]
    key: str
    code: str
    t: float


class Phrase(BaseModel):
    ticket: str
    events: list[Event] = Field(min_length=2, max_length=1000)


@app.get("/")
def home():
    return FileResponse(STATIC / "demo.html")


@app.get("/api/demo/health")
def health():
    return {"ok": True, "phrase": PHRASE, "people": len(app.state.login.gallery.people)}


@app.post("/api/demo/face")
def face(file: UploadFile = File(...), bad_webcam: bool = Form(False)):
    """Stadio 1. La foto resta in memoria e si butta: non viene scritta su disco."""
    data = file.file.read(MAX_PHOTO_BYTES + 1)
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "foto troppo grande")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(422, "il file non e' un'immagine leggibile")
    try:
        with _face_lock:
            embedding, factor = face_embedding(app.state.embedder, img, bad_webcam)
    except NoFace as exc:
        raise HTTPException(422, f"{exc}: mettiti davanti alla webcam e riprova") from exc
    return app.state.login.start(embedding) | {"factor": factor}      # la pagina rovina l'anteprima allo stesso modo


@app.post("/api/demo/phrase")
def phrase(body: Phrase):
    """Stadio 2. Con un errore di battitura si riscrive la frase, senza rifare la foto."""
    try:
        return app.state.login.finish(body.ticket, [e.model_dump() for e in body.events])
    except BadTicket as exc:
        raise HTTPException(410, str(exc)) from exc
    except InvalidRepetition as exc:
        raise HTTPException(422, f"frase scritta male ({exc}): riscrivila") from exc


app.mount("/static", StaticFiles(directory=STATIC), name="static")     # dopo le rotte, come in api.py
