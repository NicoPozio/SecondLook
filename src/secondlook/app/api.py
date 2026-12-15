"""API FastAPI dell'app di acquisizione (Fase 3).

Serve la pagina, controlla il codice del soggetto, riceve le foto e le ripetizioni del keystroke.
Prima di salvare controlla i dati con lo stesso codice dell'analisi:
  - il keystroke con extract_features, cosi' una ripetizione conta come valida
    solo se poi l'analisi la potra' usare (Shift, frecce, tasti in piu' -> non valida);
  - la foto con SCRFD, cosi' si rifa' subito uno scatto senza volto o con un'altra persona vicina.

Avvio (dalla radice del repository, con data/station.json gia' scritto):
    uv run uvicorn secondlook.app.api:app
e poi http://localhost:8000 nel browser (la webcam funziona solo su localhost o HTTPS).
"""
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from secondlook.app import storage
from secondlook.keystroke.features import PHRASE, InvalidRepetition, extract_features

STATIC = Path(__file__).parent / "static"
MAX_PHOTO_BYTES = 10 * 1024 * 1024                 # una foto 1280 x 720 al 92 % pesa circa 200 KB
MIN_FACE_PX = 100                                  # lato minimo del volto: sotto, la persona e' troppo lontana
SECOND_FACE_RATIO = 0.5                            # un secondo volto grande almeno la meta' del primo = un'altra persona


@asynccontextmanager
async def lifespan(app: FastAPI):
    """All'avvio di uvicorn legge data/station.json, crea data/own e la tabella SQLite.

    Sta qui e non in cima al file: cosi' importare l'app (test, script) non richiede station.json.
    """
    storage.init()
    yield


app = FastAPI(title="SecondLook - acquisizione", lifespan=lifespan)


class Event(BaseModel):
    """Un singolo keydown o keyup (formato_keystroke.md, sezione 3)."""
    type: Literal["down", "up"]
    key: str                                       # carattere prodotto, es. "o", " ", "Enter"
    code: str                                      # tasto fisico, es. "KeyO"
    t: float                                       # event.timeStamp in ms, con i decimali


class KeystrokeRep(BaseModel):
    """Una ripetizione della frase, cosi' come la manda il browser."""
    subject_id: str
    session: int = Field(ge=1, le=2)
    phrase: str
    typed_text: str
    valid: bool                                    # il giudizio del browser (testo, Backspace, sequenza)
    browser: str
    events: list[Event] = Field(min_length=2)


def _check_subject(subject_id: str) -> None:
    """Rifiuta codici sbagliati: formato "s" + due cifre e dentro il blocco di questo pc.

    L'ID finisce nel nome di una cartella, quindi va controllato (niente "../").
    """
    errore = storage.check_subject(subject_id)
    if errore:
        raise HTTPException(422, errore)


def keystroke_validity(rep: KeystrokeRep) -> tuple[bool, str | None]:
    """Valida = il browser la giudica valida E extract_features la accetta. Restituisce (valida, motivo)."""
    if not rep.valid:
        return False, "segnata non valida dal browser (testo diverso, Backspace o tasti in piu')"
    try:
        extract_features([e.model_dump() for e in rep.events], PHRASE)
    except InvalidRepetition as exc:
        return False, str(exc)
    return True, None


@lru_cache(maxsize=1)
def _detector():
    """SCRFD di insightface, caricato alla prima foto (qualche secondo) e poi tenuto in memoria."""
    from secondlook.face.embed import FaceEmbedder     # import qui: l'app parte anche senza modelli
    return FaceEmbedder()


def face_problem(bboxes: list) -> str | None:
    """La regola sulla foto, dai soli riquadri [x1, y1, x2, y2]: None se va bene, altrimenti il messaggio.

    Si guarda il volto piu' grande, come fa il login (select="largest"). Volti molto piu' piccoli
    (un quadro o una foto sullo sfondo, una persona lontana) non danno fastidio e si ignorano.
    La foto si rifiuta solo se un altro volto e' grande almeno SECOND_FACE_RATIO del primo:
    allora vicino alla webcam ci sono due persone e non si sa chi sia il soggetto.
    Esempio: primo volto di lato 300 px, volto nel quadro 60 px (0,2) -> va bene;
             seconda persona accanto, 240 px (0,8) -> rifiutata.
    """
    if not bboxes:
        return "Nessun volto trovato: mettiti davanti alla webcam, con il viso ben illuminato."
    sides = sorted((min(b[2] - b[0], b[3] - b[1]) for b in bboxes), reverse=True)
    if sides[0] < MIN_FACE_PX:
        return "Volto troppo piccolo: avvicinati alla webcam."
    if len(sides) > 1 and sides[1] >= SECOND_FACE_RATIO * sides[0]:
        return "C'e' un'altra persona vicino alla webcam: nell'inquadratura deve esserci solo il soggetto."
    return None


def check_face(img: np.ndarray) -> str | None:
    """Rileva i volti con SCRFD e applica face_problem."""
    return face_problem([f.bbox for f in _detector().faces(img)])


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    """Se risponde, il server e' vivo."""
    return {"ok": True, "phrase": PHRASE, "station": storage.STATION["station"]}


@app.get("/api/subject/{subject_id}")
def subject(subject_id: str):
    """Controlla il codice prima di iniziare: la pagina lo chiama nella schermata 2,
    prima di accendere la webcam, cosi' un codice sbagliato si scopre subito."""
    _check_subject(subject_id)
    return {"ok": True, "station": storage.STATION["station"]}


@app.post("/api/keystroke")
def keystroke(rep: KeystrokeRep):
    """Riceve una ripetizione e la salva, anche se non valida (si conta lo scarto nella relazione)."""
    _check_subject(rep.subject_id)
    if rep.phrase != PHRASE:
        raise HTTPException(422, "frase diversa da quella del protocollo")
    valid, reason = keystroke_validity(rep)
    record = rep.model_dump() | {"valid": valid, "invalid_reason": reason}
    return storage.save_keystroke(record) | {"valid": valid, "reason": reason}


@app.post("/api/photo")
def photo(                                         # sincrona: FastAPI la esegue in un thread, il detector non blocca il server
    subject_id: str = Form(...),
    session: int = Form(..., ge=1, le=2),
    file: UploadFile = File(...),
):
    """Riceve una foto JPEG, controlla il volto (face_problem) e la salva."""
    _check_subject(subject_id)
    if file.content_type != "image/jpeg":
        raise HTTPException(422, "serve un'immagine JPEG")
    data = file.file.read(MAX_PHOTO_BYTES + 1)
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "foto troppo grande")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(422, "il file non e' un'immagine JPEG leggibile")
    # CONTROLLO DEL VOLTO DISATTIVATO (15 dicembre).
    # check_face carica InsightFace (circa 180 MB) alla prima foto: su un pc lento la pagina
    # resta ferma su "Controllo la foto..." anche per un minuto, davanti al soggetto.
    # Il controllo qualita' delle foto (un volto, abbastanza grande) si fa DOPO la raccolta,
    # sul cloud, come per s01-s03. Per riattivarlo: togliere i # dalle due righe sotto.
    # problem = check_face(img)
    # if problem:
    #     raise HTTPException(422, problem)        # non si salva: l'utente rifa' lo scatto
    return storage.save_photo(subject_id, session, data)


# Va messo DOPO le rotte: monta static/ sotto /static, cosi' la pagina carica /static/capture.js.
app.mount("/static", StaticFiles(directory=STATIC), name="static")