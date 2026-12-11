"""Salvataggio dei dati raccolti: file JSON/JPG, tabella SQLite e manifest.csv.

Qui NON c'e' logica biometrica: si scrive soltanto nel formato comune.
"""
import csv                       # per scrivere il manifest.csv
import json                      # per scrivere i file key_NN.json
import sqlite3                   # database incluso in Python, nessuna installazione
from datetime import datetime    # per il campo recorded_at
from pathlib import Path         # percorsi di file indipendenti dal sistema operativo

# Questo file sta in <radice>/src/secondlook/app/storage.py.
# resolve() rende il percorso assoluto; parents[3] risale di 4 livelli:
# parents[0]=app, [1]=secondlook, [2]=src, [3]=radice del repo.
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"                     # cartella dati (e' nel .gitignore)
OWN = DATA / "own"                       # raccolta propria: data/own/<soggetto>/<sessione>/
DB_PATH = DATA / "secondlook.db"         # file del database SQLite
MANIFEST = DATA / "manifest.csv"         # il manifest comune, letto da B e C

# Colonne del manifest: identiche al documento formato_keystroke.md (sezione 6).
COLONNE = ["subject_id", "source", "session", "trait", "sample_id", "path", "split"]


def init() -> None:
    """Crea cartelle e tabella se non esistono. Si chiama una volta all'avvio."""
    OWN.mkdir(parents=True, exist_ok=True)       # parents=True crea anche "data"; exist_ok evita errori se c'e' gia'
    with sqlite3.connect(DB_PATH) as db:         # apre (o crea) il file del database
        db.execute(                              # IF NOT EXISTS: la seconda volta non fa nulla
            """CREATE TABLE IF NOT EXISTS samples (
                   sample_id  TEXT PRIMARY KEY,  -- es. s07_1_key_03
                   subject_id TEXT NOT NULL,
                   session    INTEGER NOT NULL,
                   trait      TEXT NOT NULL,     -- "face" oppure "keystroke"
                   path       TEXT NOT NULL,     -- percorso relativo alla radice del repo
                   valid      INTEGER NOT NULL,  -- 1 = ripetizione valida, 0 = da scartare
                   created_at TEXT NOT NULL
               )"""
        )
    # Il "with" salva (commit) le modifiche alla fine del blocco.


def _numero_successivo(cartella: Path, prefisso: str) -> int:
    """Conta quanti file 'prefisso_*' ci sono gia' e restituisce il numero del prossimo."""
    return len(list(cartella.glob(f"{prefisso}_*"))) + 1


def _registra(subject_id: str, session: int, trait: str, sample_id: str,
              path: Path, valid: bool) -> None:
    """Aggiunge il campione al database e al manifest."""
    rel = path.relative_to(ROOT).as_posix()      # "data/own/s07/1/key_03.json" (barre / anche su Windows)
    with sqlite3.connect(DB_PATH) as db:
        db.execute(
            "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?)",   # i ? evitano la SQL injection
            (sample_id, subject_id, session, trait, rel, int(valid), datetime.now().isoformat()),
        )
    nuovo = not MANIFEST.exists()                # se il file non c'e', va scritta l'intestazione
    with open(MANIFEST, "a", newline="", encoding="utf-8") as f:   # "a" = append, aggiunge in coda
        w = csv.writer(f)
        if nuovo:
            w.writerow(COLONNE)                  # prima riga: i nomi delle colonne
        # "split" resta vuoto: si assegna dopo la sessione 2 (Fase 4b).
        w.writerow([subject_id, "own", session, trait, sample_id, rel, ""])


def save_keystroke(rep: dict) -> dict:
    """Salva una ripetizione come data/own/<soggetto>/<sessione>/key_NN.json."""
    cartella = OWN / rep["subject_id"] / str(rep["session"])
    cartella.mkdir(parents=True, exist_ok=True)
    n = _numero_successivo(cartella, "key")      # conta TUTTE le ripetizioni, anche le non valide
    sample_id = f"{rep['subject_id']}_{rep['session']}_key_{n:02d}"   # :02d = due cifre (03)
    path = cartella / f"key_{n:02d}.json"
    record = {                                   # stessi campi dell'esempio nel documento (sezione 5)
        "subject_id": rep["subject_id"],
        "session": rep["session"],
        "repetition": n,
        "phrase": rep["phrase"],
        "typed_text": rep["typed_text"],
        "valid": rep["valid"],
        "browser": rep["browser"],
        "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),  # con fuso orario
        "events": rep["events"],                 # i tempi t restano GREZZI, nessun arrotondamento
    }
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    _registra(rep["subject_id"], rep["session"], "keystroke", sample_id, path, rep["valid"])
    return {"repetition": n, "sample_id": sample_id}


def save_photo(subject_id: str, session: int, data: bytes) -> dict:
    """Salva una foto come data/own/<soggetto>/<sessione>/face_NN.jpg."""
    cartella = OWN / subject_id / str(session)
    cartella.mkdir(parents=True, exist_ok=True)
    n = _numero_successivo(cartella, "face")
    sample_id = f"{subject_id}_{session}_face_{n:02d}"
    path = cartella / f"face_{n:02d}.jpg"
    path.write_bytes(data)                       # scrive i byte del JPEG cosi' come arrivano
    _registra(subject_id, session, "face", sample_id, path, True)
    return {"index": n, "sample_id": sample_id}
