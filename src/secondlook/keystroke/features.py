"""Dagli eventi registrati dall'app ai tempi del keystroke (Step 7, Fase 6a).

TEORIA
    Per ogni ripetizione della frase l'app salva un file JSON con gli EVENTI grezzi:
    ogni pressione ("down") e ogni rilascio ("up") di un tasto, con il carattere
    (key), il tasto fisico (code) e l'istante t in millisecondi (event.timeStamp).
    Il matcher vuole invece una riga di TEMPI, sempre nello stesso ordine:
        H   hold time   rilascio - pressione dello stesso tasto       (uno per tasto)
        DD  down-down   pressione del tasto dopo - pressione di questo (uno per passaggio)
        UD  up-down     pressione del tasto dopo - rilascio di questo  (uno per passaggio,
                        negativo se il tasto dopo e' premuto prima di lasciare questo)
    Ordine delle colonne come nel benchmark CMU: per ogni tasto H, poi DD e UD verso
    il tasto dopo; alla fine l'H dell'ultimo tasto. Frase di 30 caratteri + Invio:
    31 H + 30 DD + 30 UD = 91 tempi.
    Il formato dei file e' quello di formato_keystroke.md (inviato alla collega dell'app).

ESEMPIO ("ogn": eventi in ordine di tempo)
    t=0 down o, t=90 up o, t=150 down g, t=210 down n, t=230 up g, t=300 up n
    accoppiati:   o 0-90,  g 150-230,  n 210-300
    tempi:        H.o 90, DD.o.g 150, UD.o.g 60, H.g 80, DD.g.n 60, UD.g.n -20, H.n 90

POLITICA SUGLI ERRORI (decisa nel formato dei dati)
    Una ripetizione con errori di battitura, Backspace, tasti in piu' o tasti mai
    rilasciati NON vale: viene scartata (InvalidRepetition) e se ne tiene il conto.
    Ogni tempo corrisponde a una coppia di lettere precisa, e un errore li sposterebbe tutti.

COSA C'E' IN QUESTO FILE
    PHRASE, END_KEY        la frase fissa e il tasto di conferma
    InvalidRepetition      errore per una ripetizione da scartare
    Keystroke              un tasto premuto: carattere, tasto fisico, pressione, rilascio
    keystrokes             passo 1: accoppia pressioni e rilasci
    feature_names          i nomi delle colonne (con la posizione del tasto nella frase)
    extract_features       passi 2 e 3: controlla la frase e calcola i tempi
    load_keystroke_set     tanti file JSON (dal manifest) -> KeystrokeSet

MAPPA DELLE CHIAMATE
    load_keystroke_set -> extract_features -> keystrokes, feature_names
    Chi usa questo file da fuori: (poi) scripts/eval_keystroke.py sui dati propri,
    l'API di login (Fase 8), tests/test_features.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from secondlook.eval.datasets import KeystrokeSet
from secondlook import REPO_ROOT

PHRASE = "ogni persona scrive a modo suo"
END_KEY = "Enter"


class InvalidRepetition(ValueError):
    """Una ripetizione da scartare (errore di battitura, Backspace, tasto non rilasciato...)."""


@dataclass
class Keystroke:
    """Un tasto premuto e rilasciato.

    key   carattere prodotto (event.key)    es. "o", " ", "Enter"
    code  tasto fisico (event.code)         es. "KeyO", "Space", "Enter"
    down  istante della pressione (ms)
    up    istante del rilascio (ms)
    """

    key: str
    code: str
    down: float
    up: float


def keystrokes(events: list[dict]) -> list[Keystroke]:
    """Passo 1: accoppia ogni pressione con il suo rilascio.

    COME LO CALCOLA IL CODICE
        Gli eventi si scorrono in ordine di tempo. Una pressione resta "aperta" finche'
        non arriva il rilascio dello STESSO tasto fisico (code): allora la coppia si chiude.
        Si usa code e non key perche' il tasto fisico e' lo stesso alla pressione e al
        rilascio qualunque cosa succeda (per esempio se cambia una maiuscola).
          - una seconda pressione di un tasto gia' aperto e' una ripetizione automatica
            del sistema operativo (tasto tenuto giu'): si ignora
          - un rilascio senza pressione aperta (es. un tasto premuto prima di entrare
            nel campo di testo) si ignora
        Alla fine i tasti si ordinano per istante di pressione.

    ESEMPIO
        t=0 down o, t=90 up o, t=150 down g, t=210 down n, t=230 up g, t=300 up n
        -> [o 0-90, g 150-230, n 210-300]
        (la n e' premuta prima che la g sia rilasciata: le coppie si chiudono comunque giuste)

    INPUT       : events = lista di {"type": "down"/"up", "key", "code", "t"}
    RESTITUISCE : lista di Keystroke ordinata per pressione
    SOLLEVA     : InvalidRepetition se un tasto e' premuto e mai rilasciato
    CHIAMATA DA : extract_features, tests/test_features.py
    """
    open_keys: dict[str, tuple[str, float]] = {}        # code -> (key, istante di pressione)
    done: list[Keystroke] = []
    for e in sorted(events, key=lambda e: e["t"]):      # sorted e' stabile: a pari t resta l'ordine del file
        if e["type"] == "down":
            if e["code"] not in open_keys:              # altrimenti: ripetizione automatica, si ignora
                open_keys[e["code"]] = (e["key"], float(e["t"]))
        elif e["type"] == "up":
            if e["code"] in open_keys:                  # altrimenti: rilascio senza pressione, si ignora
                key, t_down = open_keys.pop(e["code"])
                done.append(Keystroke(key, e["code"], t_down, float(e["t"])))
        else:
            raise InvalidRepetition(f"tipo di evento sconosciuto: {e['type']!r}")
    if open_keys:
        raise InvalidRepetition(f"tasti premuti e mai rilasciati: {sorted(open_keys)}")
    return sorted(done, key=lambda k: k.down)


def _label(key: str) -> str:
    """Nome leggibile di un tasto nelle colonne: " " -> "space", "Enter" -> "Return" (come nel CMU)."""
    return {" ": "space", END_KEY: "Return"}.get(key, key)


def feature_names(phrase: str = PHRASE) -> list[str]:
    """I nomi delle colonne, nello stesso ordine dei tempi.

    COME LO CALCOLA IL CODICE
        Nella frase la stessa lettera compare piu' volte (la "o" cinque, la "s" tre),
        quindi ogni nome porta anche la POSIZIONE del tasto (00, 01, ...).
        Per ogni tasto i: H.i.x, poi DD.i.x.j.y e UD.i.x.j.y verso il tasto j = i+1.

    ESEMPIO ("ogn" + Invio)
        H.00.o, DD.00.o.01.g, UD.00.o.01.g, H.01.g, DD.01.g.02.n, UD.01.g.02.n,
        H.02.n, DD.02.n.03.Return, UD.02.n.03.Return, H.03.Return

    RESTITUISCE : lista di 3 * (len(phrase) + 1) - 2 nomi (91 per la frase del progetto)
    CHIAMATA DA : extract_features, load_keystroke_set
    """
    keys = [f"{i:02d}.{_label(k)}" for i, k in enumerate(list(phrase) + [END_KEY])]
    names = []
    for a, b in zip(keys[:-1], keys[1:]):
        names += [f"H.{a}", f"DD.{a}.{b}", f"UD.{a}.{b}"]
    return names + [f"H.{keys[-1]}"]


def extract_features(events: list[dict], phrase: str = PHRASE) -> np.ndarray:
    """Passi 2 e 3: controlla che sia la frase giusta e calcola i tempi.

    COME LO CALCOLA IL CODICE
        1. keystrokes(events): i tasti premuti, in ordine
        2. la sequenza dei caratteri deve essere esattamente la frase + Invio;
           al primo tasto diverso (o se il numero di tasti non torna) la ripetizione
           e' scartata, con il motivo
        3. per ogni tasto i (e il successivo j):
               H  = up_i - down_i
               DD = down_j - down_i
               UD = down_j - up_i
           in fila: H, DD, UD, H, DD, UD, ..., H dell'ultimo tasto

    ESEMPIO (frase "ogn", tasti o 0-90, g 150-230, n 210-300, Invio 400-480)
        H.o  =  90 -   0 =  90    DD.o.g = 150 -   0 = 150    UD.o.g = 150 -  90 =  60
        H.g  = 230 - 150 =  80    DD.g.n = 210 - 150 =  60    UD.g.n = 210 - 230 = -20
        H.n  = 300 - 210 =  90    DD.n.Return = 400 - 210 = 190   UD.n.Return = 400 - 300 = 100
        H.Return = 480 - 400 = 80

    INPUT       : events = gli eventi di una ripetizione; phrase = la frase attesa
    RESTITUISCE : array di 3 * (len(phrase) + 1) - 2 tempi in ms (91 per la frase del progetto)
    SOLLEVA     : InvalidRepetition se non e' esattamente la frase (errore, Backspace, tasti in
                  piu' o in meno, tasto mai rilasciato)
    CHIAMA      : keystrokes
    CHIAMATA DA : load_keystroke_set, tests/test_features.py
    """
    ks = keystrokes(events)
    expected = list(phrase) + [END_KEY]
    typed = [k.key for k in ks]
    for i, (want, got) in enumerate(zip(expected, typed)):
        if want != got:
            raise InvalidRepetition(f"tasto {i}: atteso {want!r}, premuto {got!r}")
    if len(typed) != len(expected):
        raise InvalidRepetition(f"premuti {len(typed)} tasti, attesi {len(expected)}")
    times = []
    for a, b in zip(ks[:-1], ks[1:]):
        times += [a.up - a.down, b.down - a.down, b.down - a.up]     # H, DD, UD
    times.append(ks[-1].up - ks[-1].down)                              # H dell'ultimo tasto
    return np.array(times)


def _resolve(path: str, root: str | Path | None) -> Path:
    """Percorso del manifest -> file da aprire.

    I percorsi del manifest sono relativi alla radice del repository ("data/own/s07/1/key_03.json"):
    si leggono rispetto a root (predefinita: la radice del repository), non alla cartella
    da cui si lancia lo script. Un percorso assoluto resta com'e'.
    """
    p = Path(path)
    return p if p.is_absolute() else Path(root if root is not None else REPO_ROOT) / p


def load_keystroke_set(rows: list[dict], phrase: str = PHRASE,
                       root: str | Path | None = None) -> tuple[KeystrokeSet, dict[str, str]]:
    """Tanti file JSON della raccolta -> un KeystrokeSet, come quello del benchmark CMU.

    COME LO CALCOLA IL CODICE
        per ogni riga del manifest con trait = "keystroke":
          - legge il JSON indicato da path
          - se l'app l'ha segnato "valid": false -> scartato
          - altrimenti extract_features; se solleva InvalidRepetition -> scartato
          - se no: una riga di X, con subject (dal manifest), session, rep (dal JSON)

    INPUT       : rows = righe del manifest (es. read_manifest); phrase = la frase attesa
    RESTITUISCE : (KeystrokeSet, scartati) dove scartati = {sample_id: motivo}
                  (il conto degli scartati va riportato nella relazione)
    CHIAMA      : extract_features, feature_names
    CHIAMATA DA : (poi) scripts/eval_keystroke.py sui dati propri, tests/test_features.py
    """
    X, subject, session, rep, skipped = [], [], [], [], {}
    for r in rows:
        if r.get("trait") != "keystroke":
            continue
        data = json.loads(_resolve(r["path"], root).read_text(encoding="utf-8"))
        if not data.get("valid", True):
            skipped[r["sample_id"]] = data.get("invalid_reason") or "segnata non valida dall'app"
            continue
        try:
            X.append(extract_features(data["events"], phrase))
        except InvalidRepetition as exc:
            skipped[r["sample_id"]] = str(exc)
            continue
        subject.append(r["subject_id"])
        session.append(int(r["session"]))
        rep.append(int(data["repetition"]))
    n = len(feature_names(phrase))
    return KeystrokeSet(X=np.array(X).reshape(-1, n), subject=np.array(subject),
                        session=np.array(session, dtype=int), rep=np.array(rep, dtype=int),
                        features=feature_names(phrase)), skipped
