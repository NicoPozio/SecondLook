"""Salvataggio dei dati raccolti: file JSON/JPG, tabella SQLite e manifest.csv.

Qui NON c'e' logica biometrica: si scrive soltanto nel formato comune.

POSTAZIONE (station)
    La raccolta si fa su piu' pc (uno per ogni membro del gruppo). Ogni pc ha il suo
    file data/station.json, scritto a mano una volta sola, per esempio:
        {"station": "pc_leo", "first": 1, "last": 10}
    = questo pc e' "pc_leo" e registra solo i soggetti da s01 a s10.
    Il file sta in data/, che e' esclusa da git: ogni pc ha il suo e un git pull non lo tocca.
    Ogni campione salvato porta la postazione (nel JSON, nel database e nel manifest), cosi'
    quando si uniscono i dati dei pc si sa da dove arriva ogni riga, e nella valutazione
    si puo' controllare che il sistema non distingua le TASTIERE invece delle persone.

PERCORSI E NUMERAZIONE
    I percorsi nel manifest sono relativi alla radice del repository, con le barre / anche
    su Windows, es. "data/own/s07/1/key_03.json".
    Numerazione, scrittura dei file e registrazione avvengono sotto un unico lock,
    cosi' due richieste che arrivano insieme non prendono lo stesso numero, e un file
    esistente non viene mai sovrascritto.
"""
import csv                       # per scrivere il manifest.csv
import json                      # per scrivere i file key_NN.json e leggere station.json
import re                        # per il codice soggetto e il numero nei nomi dei file
import shutil                    # per cancellare la cartella di un soggetto
import sqlite3                   # database incluso in Python, nessuna installazione
import threading                 # lock: FastAPI esegue le rotte sincrone in piu' thread
from datetime import datetime    # per i campi recorded_at e created_at
from pathlib import Path         # percorsi di file indipendenti dal sistema operativo

from secondlook import REPO_ROOT
from secondlook.eval.datasets import MANIFEST_COLUMNS

# Colonne del manifest: quelle di formato_keystroke.md (sezione 6) piu' "station" in fondo,
# le stesse di eval/datasets.py, cosi' read_manifest + write_manifest funzionano anche sulla raccolta.
COLONNE = MANIFEST_COLUMNS

ROOT = REPO_ROOT                         # radice dei percorsi relativi; i test la spostano in una cartella temporanea
DATA = ROOT / "data"                     # cartella dati (e' nel .gitignore)
OWN = DATA / "own"                       # raccolta propria: data/own/<soggetto>/<sessione>/
DB_PATH = DATA / "secondlook.db"
MANIFEST = DATA / "manifest.csv"         # il manifest comune, letto da features.load_keystroke_set e dagli script
STATION_FILE = DATA / "station.json"     # configurazione di QUESTO pc (data/ non va su git)

STATION = None                           # riempito da init(): {"station": "pc_leo", "first": 1, "last": 10}

_lock = threading.Lock()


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


def check_format(subject_id: str) -> str | None:
    """None se il codice ha il formato giusto ("s" minuscola + due cifre), altrimenti il messaggio.

    Non guarda la postazione: lo usa anche lo script di cancellazione.
    """
    if not subject_id:
        return "scrivi il codice che ti ha dato il gruppo, es. s07"
    if not re.fullmatch(r"s\d{2}", subject_id):
        return "il codice deve essere una s minuscola seguita da due cifre, es. s07"
    return None


def check_subject(subject_id: str) -> str | None:
    """Restituisce None se il codice va bene su questo pc, altrimenti il messaggio d'errore.

    Regola: formato "s" + due cifre, e il numero dentro il blocco del pc.
    Esempio su pc_leo (s01-s10):  "s07" -> None;  "s15" -> errore;  "S07" o "s7" -> errore.
    """
    errore = check_format(subject_id)
    if errore:
        return errore
    n = int(subject_id[1:])
    if not STATION["first"] <= n <= STATION["last"]:
        return (f"il codice {subject_id} non appartiene a questa postazione "
                f"({STATION['station']}: s{STATION['first']:02d}-s{STATION['last']:02d})")
    return None


def init(root: Path | None = None) -> None:
    """Fissa la radice, legge la postazione, crea cartelle e tabella. Si chiama all'avvio del server.

    Senza root si usa la radice del repository; i test passano una cartella temporanea
    (con dentro data/station.json).
    """
    global ROOT, DATA, OWN, DB_PATH, MANIFEST, STATION_FILE, STATION
    ROOT = Path(root).resolve() if root is not None else REPO_ROOT
    DATA = ROOT / "data"
    OWN = DATA / "own"
    DB_PATH = DATA / "secondlook.db"
    MANIFEST = DATA / "manifest.csv"
    STATION_FILE = DATA / "station.json"
    STATION = load_station()                     # senza data/station.json valido il server non parte
    OWN.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS samples (
                   sample_id  TEXT PRIMARY KEY,  -- es. s07_1_key_03
                   subject_id TEXT NOT NULL,
                   session    INTEGER NOT NULL,
                   trait      TEXT NOT NULL,     -- "face" oppure "keystroke"
                   path       TEXT NOT NULL,     -- percorso relativo alla radice
                   valid      INTEGER NOT NULL,  -- 1 = campione valido, 0 = da scartare
                   created_at TEXT NOT NULL,
                   station    TEXT NOT NULL      -- es. "pc_leo": il pc su cui e' stato raccolto
               )"""
        )
        colonne = [r[1] for r in db.execute("PRAGMA table_info(samples)")]
        if "station" not in colonne:             # database creato prima delle postazioni
            raise RuntimeError(f"{DB_PATH} e' della versione senza postazione: cancellalo "
                               "(insieme a data/manifest.csv e ai dati di prova in data/own) e riavvia")
    if MANIFEST.exists():                        # manifest della versione senza postazione: ci si ferma subito
        with open(MANIFEST, encoding="utf-8") as f:
            if next(csv.reader(f), []) != COLONNE:
                raise RuntimeError(f"{MANIFEST} ha colonne diverse da {COLONNE}: cancellalo e riavvia")


def _numero_successivo(cartella: Path, prefisso: str) -> int:
    """Il numero dopo il piu' alto gia' usato, es. key_01 e key_03 presenti -> 4.

    Si guarda il massimo e non il conteggio: se un file viene tolto a mano,
    il conteggio ridarebbe un numero gia' usato e si sovrascriverebbe un file.
    Si guardano sia i FILE sia il DATABASE: se la cartella e' stata cancellata a mano
    (invece di usare scripts/delete_subject.py), nel database restano i vecchi
    sample_id, e ripartire da 01 farebbe fallire il salvataggio (sample_id e' unico).
    Es. cartella vuota ma s04_1_face_05 nel database -> 6.
    """
    numeri = [int(m.group(1)) for p in cartella.glob(f"{prefisso}_*")
              if (m := re.fullmatch(rf"{prefisso}_(\d+)\.\w+", p.name))]
    sessione, soggetto = cartella.name, cartella.parent.name     # .../own/<soggetto>/<sessione>
    with sqlite3.connect(DB_PATH) as db:
        for (sid,) in db.execute("SELECT sample_id FROM samples WHERE subject_id = ? AND session = ?",
                                 (soggetto, int(sessione))):
            if m := re.fullmatch(rf"{re.escape(soggetto)}_{sessione}_{prefisso}_(\d+)", sid):
                numeri.append(int(m.group(1)))
    return max(numeri, default=0) + 1


def _percorso_nuovo(cartella: Path, prefisso: str, estensione: str) -> tuple[int, Path]:
    """Il prossimo numero libero e il percorso del file. Va chiamata sotto _lock."""
    cartella.mkdir(parents=True, exist_ok=True)
    n = _numero_successivo(cartella, prefisso)
    return n, cartella / f"{prefisso}_{n:02d}.{estensione}"


def _scrivi(path: Path, contenuto: bytes) -> None:
    """Scrive il file. Il modo "xb" non sovrascrive mai un file esistente: in quel caso da' errore."""
    with open(path, "xb") as f:
        f.write(contenuto)


def _registra(subject_id: str, session: int, trait: str, sample_id: str,
              path: Path, valid: bool) -> None:
    """Aggiunge il campione al database e al manifest. Va chiamata sotto _lock."""
    rel = path.relative_to(ROOT).as_posix()
    with sqlite3.connect(DB_PATH) as db:
        db.execute(
            "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?)",   # i ? evitano la SQL injection
            (sample_id, subject_id, session, trait, rel, int(valid), datetime.now().isoformat(),
             STATION["station"]),
        )
    nuovo = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuovo:
            w.writerow(COLONNE)
        # "split" resta vuoto: si assegna dopo la sessione 2 (Fase 4b).
        w.writerow([subject_id, "own", session, trait, sample_id, rel, "", STATION["station"]])


def save_keystroke(rep: dict) -> dict:
    """Salva una ripetizione come data/own/<soggetto>/<sessione>/key_NN.json.

    rep deve contenere anche "valid" e "invalid_reason", decisi dall'API.
    """
    with _lock:
        n, path = _percorso_nuovo(OWN / rep["subject_id"] / str(rep["session"]), "key", "json")
        record = {                               # stessi campi dell'esempio nel documento (sezione 5)
            "subject_id": rep["subject_id"],
            "session": rep["session"],
            "repetition": n,
            "phrase": rep["phrase"],
            "typed_text": rep["typed_text"],
            "valid": rep["valid"],
            "invalid_reason": rep.get("invalid_reason"),   # None se valida
            "browser": rep["browser"],
            "station": STATION["station"],       # il pc su cui e' stata raccolta
            "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "events": rep["events"],             # i tempi t restano grezzi, nessun arrotondamento
        }
        _scrivi(path, json.dumps(record, ensure_ascii=False).encode("utf-8"))
        sample_id = f"{rep['subject_id']}_{rep['session']}_key_{n:02d}"
        _registra(rep["subject_id"], rep["session"], "keystroke", sample_id, path, rep["valid"])
    return {"repetition": n, "sample_id": sample_id}


def save_photo(subject_id: str, session: int, data: bytes) -> dict:
    """Salva una foto come data/own/<soggetto>/<sessione>/face_NN.jpg."""
    with _lock:
        n, path = _percorso_nuovo(OWN / subject_id / str(session), "face", "jpg")
        _scrivi(path, data)                      # i byte del JPEG cosi' come arrivano
        sample_id = f"{subject_id}_{session}_face_{n:02d}"
        _registra(subject_id, session, "face", sample_id, path, True)
    return {"index": n, "sample_id": sample_id}


def delete_subject(subject_id: str) -> int:
    """Cancella tutti i dati di un soggetto (ritiro del consenso): cartella, righe del database e del manifest.

    Restituisce quanti campioni c'erano nel manifest.
    """
    with _lock:
        shutil.rmtree(OWN / subject_id, ignore_errors=True)
        with sqlite3.connect(DB_PATH) as db:
            db.execute("DELETE FROM samples WHERE subject_id = ?", (subject_id,))
        if not MANIFEST.exists():
            return 0
        with open(MANIFEST, newline="", encoding="utf-8") as f:
            righe = list(csv.DictReader(f))
        restano = [r for r in righe if r["subject_id"] != subject_id]
        tmp = MANIFEST.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLONNE)
            w.writeheader()
            w.writerows(restano)
        tmp.replace(MANIFEST)                    # replace: il manifest non resta mai a meta'
        return len(righe) - len(restano)