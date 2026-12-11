"""Salvataggio dei dati raccolti: file JSON/JPG, tabella SQLite e manifest.csv.

Qui NON c'e' logica biometrica: si scrive soltanto nel formato comune.

POSTAZIONE (station)
    La raccolta si fa su piu' pc (uno per ogni membro del gruppo). Ogni pc ha il suo
    file data/station.json, scritto a mano una volta sola, per esempio:
        {"station": "pc_leo", "first": 1, "last": 10}
    = questo pc e' "pc_leo" e registra solo i soggetti da s01 a s10.
    Il file sta in data/, che e' esclusa da git: ogni pc ha il suo e un git pull non lo tocca.
    Ogni campione salvato porta la postazione (nel JSON, nel database e nel manifest), cosi'
    quando si uniscono i dati dei tre pc si sa da dove arriva ogni riga, e nella valutazione
    si puo' controllare che il sistema non distingua le TASTIERE invece delle persone.
"""
import csv                       # per scrivere il manifest.csv
import json                      # per scrivere i file key_NN.json e leggere station.json
import re                        # per controllare il formato del codice soggetto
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
STATION_FILE = DATA / "station.json"     # configurazione di QUESTO pc (data/ non va su git)

# Colonne del manifest: quelle di formato_keystroke.md (sezione 6) piu' "station" in fondo.
# In fondo apposta: chi legge il manifest per nome di colonna (csv.DictReader) non si accorge di nulla.
COLONNE = ["subject_id", "source", "session", "trait", "sample_id", "path", "split", "station"]

STATION = None                           # riempito da init(): {"station": "pc_leo", "first": 1, "last": 10}


def load_station() -> dict:
    """Legge data/station.json e controlla che sia scritto bene.

    Esempio di file:  {"station": "pc_leo", "first": 1, "last": 10}
    -> questo pc e' "pc_leo" e registra solo i soggetti da s01 a s10.
    Se il file manca o e' sbagliato solleva un errore che spiega cosa scrivere:
    meglio un server che non parte che dati senza postazione.
    """
    esempio = '{"station": "pc_leo", "first": 1, "last": 10}'
    if not STATION_FILE.exists():
        raise RuntimeError(f"Manca {STATION_FILE}. Crealo con dentro, per esempio: {esempio}")
    try:
        cfg = json.loads(STATION_FILE.read_text(encoding="utf-8-sig"))   # -sig: accetta anche il BOM del Blocco note
        ok = (isinstance(cfg["station"], str)
              and re.fullmatch(r"pc_[a-z0-9]{1,10}", cfg["station"]) is not None   # es. pc_leo, pc_b
              and 1 <= int(cfg["first"]) <= int(cfg["last"]) <= 99)               # i codici hanno due cifre
    except (ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        raise RuntimeError(f"{STATION_FILE} non e' valido. Deve essere come: {esempio}")
    return {"station": cfg["station"], "first": int(cfg["first"]), "last": int(cfg["last"])}


def check_subject(subject_id: str) -> str | None:
    """Restituisce None se il codice va bene su questo pc, altrimenti il messaggio d'errore.

    Regola: "s" minuscola + due cifre, e il numero dentro il blocco del pc.
    Esempio su pc_leo (s01-s10):  "s07" -> None;  "s15" -> errore;  "S07" o "s7" -> errore.
    """
    m = re.fullmatch(r"s(\d{2})", subject_id)
    if not m:
        return "il codice deve essere una s minuscola seguita da due cifre, es. s07"
    n = int(m.group(1))
    if not STATION["first"] <= n <= STATION["last"]:
        return (f"il codice {subject_id} non appartiene a questa postazione "
                f"({STATION['station']}: s{STATION['first']:02d}-s{STATION['last']:02d})")
    return None


def init() -> None:
    """Legge la postazione, crea cartelle e tabella se non esistono. Si chiama una volta all'avvio."""
    global STATION                               # global: assegna la variabile del modulo, non una locale
    STATION = load_station()                     # senza data/station.json valido il server non parte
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
                   created_at TEXT NOT NULL,
                   station    TEXT NOT NULL      -- es. "pc_leo": il pc su cui e' stato raccolto
               )"""
        )
        colonne = [r[1] for r in db.execute("PRAGMA table_info(samples)")]   # nomi delle colonne esistenti
        if "station" not in colonne:             # database creato prima di questa modifica
            raise RuntimeError(f"{DB_PATH} e' della versione senza postazione: cancellalo "
                               "(insieme a data/manifest.csv e ai dati di prova in data/own) e riavvia")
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
            "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?)",   # i ? evitano la SQL injection
            (sample_id, subject_id, session, trait, rel, int(valid), datetime.now().isoformat(),
             STATION["station"]),
        )
    nuovo = not MANIFEST.exists()                # se il file non c'e', va scritta l'intestazione
    if not nuovo:                                # manifest della versione senza postazione: si ferma
        with open(MANIFEST, encoding="utf-8") as f:
            if next(csv.reader(f), []) != COLONNE:
                raise RuntimeError(f"{MANIFEST} ha colonne diverse da {COLONNE}: cancellalo e riavvia")
    with open(MANIFEST, "a", newline="", encoding="utf-8") as f:   # "a" = append, aggiunge in coda
        w = csv.writer(f)
        if nuovo:
            w.writerow(COLONNE)                  # prima riga: i nomi delle colonne
        # "split" resta vuoto: si assegna dopo la sessione 2 (Fase 4b).
        w.writerow([subject_id, "own", session, trait, sample_id, rel, "", STATION["station"]])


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
        "station": STATION["station"],           # il pc su cui e' stata raccolta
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
