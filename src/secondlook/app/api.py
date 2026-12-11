"""API FastAPI dell'app di acquisizione (Fase 3).

Fa solo tre cose: serve la pagina, riceve le foto, riceve le ripetizioni del keystroke.
Nessuna logica biometrica: quella sta nelle altre cartelle di src/secondlook/.
"""
from pathlib import Path                           # percorsi di file
from typing import Literal                         # per dire "solo questi valori sono ammessi"

from fastapi import FastAPI, File, Form, HTTPException, UploadFile   # i pezzi di FastAPI che usiamo
from fastapi.responses import FileResponse         # per restituire un file (la pagina HTML)
from fastapi.staticfiles import StaticFiles        # per servire capture.js e altri file statici
from pydantic import BaseModel, Field              # per descrivere e validare il JSON in ingresso

from secondlook.app import storage                 # il nostro modulo di salvataggio

PHRASE = "ogni persona scrive a modo suo"          # la frase fissa (formato_keystroke.md, sezione 1)
STATIC = Path(__file__).parent / "static"          # cartella static/ accanto a questo file

app = FastAPI(title="SecondLook - acquisizione")   # l'oggetto che uvicorn fa partire
storage.init()                                     # legge data/station.json, crea data/own e la tabella SQLite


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
    """Rifiuta codici sbagliati: formato "s" + due cifre e dentro il blocco di questo pc.

    L'ID finisce nel nome di una cartella, quindi va controllato (niente "../").
    La regola sta in storage.check_subject, vicino alla configurazione della postazione.
    """
    errore = storage.check_subject(subject_id)
    if errore:
        raise HTTPException(422, errore)


@app.get("/")
def home():
    """Apre la pagina principale."""
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    """Controllo rapido: se risponde, il server e' vivo. Utile per il primo test."""
    return {"ok": True, "phrase": PHRASE, "station": storage.STATION["station"]}


@app.get("/api/subject/{subject_id}")
def subject(subject_id: str):
    """Controlla il codice prima di iniziare: la pagina lo chiama nella schermata 2,
    prima di accendere la webcam, cosi' un codice sbagliato si scopre subito."""
    _check_subject(subject_id)                     # 422 con il motivo se non va bene
    return {"ok": True, "station": storage.STATION["station"]}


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
