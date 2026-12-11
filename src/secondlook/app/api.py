"""API FastAPI dell'app di acquisizione (Fase 3).

Fa solo tre cose: serve la pagina, riceve le foto, riceve le ripetizioni del keystroke.
Nessuna logica biometrica: quella sta nelle altre cartelle di src/secondlook/.
"""
import re                                          # espressioni regolari, per controllare l'ID soggetto
from pathlib import Path                           # percorsi di file
from typing import Literal                         # per dire "solo questi valori sono ammessi"

from fastapi import FastAPI, File, Form, HTTPException, UploadFile   # i pezzi di FastAPI che usiamo
from fastapi.responses import FileResponse         # per restituire un file (la pagina HTML)
from fastapi.staticfiles import StaticFiles        # per servire capture.js e altri file statici
from pydantic import BaseModel, Field              # per descrivere e validare il JSON in ingresso

from secondlook.app import storage                 # il nostro modulo di salvataggio

PHRASE = "ogni persona scrive a modo suo"          # la frase fissa (formato_keystroke.md, sezione 1)
STATIC = Path(__file__).parent / "static"          # cartella static/ accanto a questo file
SUBJECT_RE = re.compile(r"[A-Za-z0-9_-]{1,20}")    # ID ammessi: lettere, numeri, _ e -; niente "../"

app = FastAPI(title="SecondLook - acquisizione")   # l'oggetto che uvicorn fa partire
storage.init()                                     # crea data/, data/own e la tabella SQLite


class Event(BaseModel):
    """Un singolo keydown o keyup (formato_keystroke.md, sezione 3)."""
    type: Literal["down", "up"]                    # solo "down" o "up"; altro -> errore 422
    key: str                                       # carattere prodotto, es. "o", " ", "Enter"
    code: str                                      # tasto fisico, es. "KeyO"
    t: float                                       # event.timeStamp in ms, con i decimali


class KeystrokeRep(BaseModel):
    """Una ripetizione della frase, cosi' come la manda il browser."""
    subject_id: str
    session: int = Field(ge=1, le=2)               # ge/le = maggiore-uguale / minore-uguale: 1 o 2
    phrase: str
    typed_text: str
    valid: bool
    browser: str
    events: list[Event] = Field(min_length=2)      # almeno un down e un up


def _check_subject(subject_id: str) -> None:
    """Rifiuta ID strani: l'ID finisce nel nome di una cartella, quindi va controllato."""
    if not SUBJECT_RE.fullmatch(subject_id):       # fullmatch: deve combaciare tutta la stringa
        raise HTTPException(422, "subject_id non valido: usa lettere, numeri, _ o -")


@app.get("/")
def home():
    """Apre la pagina principale."""
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    """Controllo rapido: se risponde, il server e' vivo. Utile per il primo test."""
    return {"ok": True, "phrase": PHRASE}          # il browser legge la frase da qui


@app.post("/api/keystroke")
def keystroke(rep: KeystrokeRep):
    """Riceve una ripetizione e la salva (anche se non valida: si scarta dopo)."""
    _check_subject(rep.subject_id)
    if rep.phrase != PHRASE:                       # il browser deve usare la nostra frase
        raise HTTPException(422, "frase diversa da quella del protocollo")
    return storage.save_keystroke(rep.model_dump())   # model_dump: oggetto Pydantic -> dizionario


@app.post("/api/photo")
async def photo(                                   # async perche' leggere il file e' un'attesa
    subject_id: str = Form(...),                   # campi testuali del form multipart
    session: int = Form(..., ge=1, le=2),
    file: UploadFile = File(...),                  # la foto in arrivo
):
    """Riceve una foto JPEG e la salva."""
    _check_subject(subject_id)
    if file.content_type != "image/jpeg":          # il browser la manda come JPEG
        raise HTTPException(422, "serve un'immagine JPEG")
    data = await file.read()                       # legge tutti i byte del file
    return storage.save_photo(subject_id, session, data)


# Va messo DOPO le rotte: monta static/ sotto /static, cosi' la pagina carica /static/capture.js.
app.mount("/static", StaticFiles(directory=STATIC), name="static")
