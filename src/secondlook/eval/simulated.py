"""Dataset di login PROVVISORIO: volti da LFW + keystroke dal CMU (Fase 6b).

PERCHE'
    La Fase 6b (step-up e fusione) ha bisogno di tentativi di login COMPLETI: una foto
    del volto e una ripetizione del keystroke, sapendo chi e' davvero la persona; e di
    una gallery in cui ogni utente ha un template del volto e uno del keystroke.
    I dati della nostra raccolta non ci sono ancora. Per scrivere e provare il codice
    della 6b li si costruisce mettendo insieme LFW (solo volti) e il benchmark CMU
    (solo keystroke): ogni utente e' "chimerico", volto di una persona e ritmo di
    un'altra. NON sono i risultati del progetto: servono a sviluppare il codice. Quando
    arriveranno i dati veri, questo file sara' sostituito da un caricamento della
    raccolta che restituisce la STESSA struttura (LoginDataset).

COME E' COSTRUITO (scelte nostre, tutte con un seme fisso)
    registrati    40 persone di LFW con almeno 5 foto, scelte a caso. La prima foto
                  (in ordine di nome) e' il template del volto; le successive, al massimo
                  8, sono i loro tentativi di login
    keystroke     le 51 persone del CMU mescolate: le prime 40 abbinate una a una ai
                  registrati. Template = prime 20 ripetizioni della sessione 1 (come le 20
                  ripetizioni di registrazione della nostra app); ogni tentativo usa una
                  ripetizione diversa delle sessioni 2-8 (template e prove di giorni diversi)
    sconosciuti   240 persone di LFW NON in gallery, una foto ciascuna. Il loro keystroke
                  viene dalle 11 persone del CMU rimaste libere: e' l'impostore che digita
                  col suo ritmo, diverso da quello del candidato
    tuning/test   per PERSONA, come nella Fase 5: la gallery resta intera, si dividono i
                  tentativi. Registrati 20/20, sconosciuti meta'/meta', dattilografi
                  liberi 6/5 (chi digita da impostore nel test non si vede nel tuning)

ESEMPIO DI TENTATIVI
    vero          foto                 keystroke          gruppo
    Tony_Blair    Tony_Blair_0007      s036 sess.3 rip.12 test     <- registrato
    None          Mario_Rossi_0001     s047 sess.2 rip.5  test     <- sconosciuto

COSA C'E' IN QUESTO FILE
    Attempt          un tentativo di login
    LoginDataset     gallery (volto + keystroke per utente) e tentativi
    lfw_cmu_logins   costruisce il dataset provvisorio
    summary          conteggi, per controllarlo a colpo d'occhio
    degrade          foto di login piu' difficile: risoluzione ridotta di un fattore
    login_vector     tutto quello che serve di una foto di login, con un solo rilevamento

MAPPA DELLE CHIAMATE
    lfw_cmu_logins -> keystroke.matcher.make_template
    Chi usa questo file da fuori: (poi) scripts/eval_stepup.py, tests/test_simulated.py
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from secondlook.eval.datasets import KeystrokeSet
from secondlook.keystroke.matcher import KeystrokeTemplate, make_template

N_REGISTERED = 40      # utenti registrati
MIN_PHOTOS = 5         # foto minime per essere scelti come registrati (1 template + almeno 4 login)
MAX_PROBES = 8         # tentativi massimi per registrato (Bush ha 530 foto: non deve dominare)
N_UNKNOWN = 240        # sconosciuti, una foto ciascuno (circa quanti i tentativi dei registrati, 237)
KEY_ENROLL = 20        # ripetizioni di registrazione del keystroke (sessione 1), come nella nostra app


@dataclass
class Attempt:
    """Un tentativo di login: una foto e una ripetizione del keystroke.

    true_id     identita' vera se e' un utente registrato, None se e' uno sconosciuto
    person      chi e' nella foto (nome LFW; per gli sconosciuti e' fuori dalla gallery)
    face        sample_id della foto (per prendere l'embedding dalla cache)
    keystroke   i tempi della ripetizione digitata (ms)
    typist      da dove viene il keystroke, es. "s036/3/12" (persona CMU / sessione / ripetizione)
    split       "tuning" o "test"
    """

    true_id: str | None
    person: str
    face: str
    keystroke: np.ndarray
    typist: str
    split: str


@dataclass
class LoginDataset:
    """Tutto quello che serve alla Fase 6b.

    gallery_ids     gli utenti registrati
    gallery_faces   sample_id della foto template di ogni utente (stesso ordine)
    key_templates   template keystroke di ogni utente
    attempts        i tentativi di login
    key_map         per ogni utente, da chi viene il suo keystroke (solo dati provvisori)
    """

    gallery_ids: list[str]
    gallery_faces: list[str]
    key_templates: dict[str, KeystrokeTemplate]
    attempts: list[Attempt]
    key_map: dict[str, str] = field(default_factory=dict)


def lfw_cmu_logins(lfw_rows: list[dict], cmu: KeystrokeSet, seed: int = 0,
                   n_registered: int = N_REGISTERED, n_unknown: int = N_UNKNOWN,
                   max_probes: int = MAX_PROBES, min_photos: int = MIN_PHOTOS,
                   key_enroll: int = KEY_ENROLL) -> LoginDataset:
    """Costruisce il dataset di login provvisorio (vedi il commento in cima al file).

    COME LO CALCOLA IL CODICE
        1. raggruppa le foto di LFW per persona (in ordine di nome)
        2. sceglie a caso n_registered persone con almeno min_photos foto
        3. mescola le persone del CMU: le prime n_registered ai registrati, le altre libere
        4. registrati: 1a foto = gallery, le successive (max max_probes) = tentativi;
           template keystroke dalle prime key_enroll ripetizioni della sessione 1,
           tentativi dalle ripetizioni delle sessioni >= 2, ognuna usata una volta sola
        5. sconosciuti: n_unknown persone fuori dalla gallery, una foto a caso ciascuna;
           keystroke dai dattilografi liberi del loro gruppo (tuning o test), a turno
        6. tuning/test per persona (registrati, sconosciuti, dattilografi liberi)

    INPUT       : lfw_rows = righe del manifest di LFW con un embedding disponibile
                  (le foto senza volto vanno tolte prima); cmu = cmu_keystroke(); seed
    RESTITUISCE : LoginDataset
    SOLLEVA     : ValueError se non ci sono abbastanza persone (LFW o CMU) o ripetizioni
    CHIAMA      : keystroke.matcher.make_template
    CHIAMATA DA : (poi) scripts/eval_stepup.py, tests/test_simulated.py
    """
    rng = np.random.default_rng(seed)

    # --- 1-2. i registrati -------------------------------------------------
    photos: dict[str, list[str]] = {}
    for r in sorted(lfw_rows, key=lambda r: r["sample_id"]):
        photos.setdefault(r["subject_id"], []).append(r["sample_id"])
    eligible = sorted(s for s, p in photos.items() if len(p) >= min_photos)
    if len(eligible) < n_registered:
        raise ValueError(f"solo {len(eligible)} persone con almeno {min_photos} foto, ne servono {n_registered}")
    registered = sorted(rng.choice(eligible, n_registered, replace=False).tolist())

    # --- 3. i dattilografi del CMU -----------------------------------------
    typists = list(dict.fromkeys(cmu.subject.tolist()))           # ordine del file
    if len(typists) <= n_registered:
        raise ValueError(f"il CMU ha {len(typists)} persone: ne servono piu' di {n_registered}")
    typists = [typists[i] for i in rng.permutation(len(typists))]
    key_map = dict(zip(registered, typists[:n_registered]))
    spare = typists[n_registered:]

    def reps(typist: str, enroll: bool):
        """Indici delle righe del CMU: sessione 1 (registrazione) o sessioni >= 2 (login)."""
        idx = np.flatnonzero(cmu.subject == typist)
        return idx[cmu.session[idx] == 1][:key_enroll] if enroll else idx[cmu.session[idx] >= 2]

    pools = {t: list(reps(t, enroll=False)) for t in typists}       # ripetizioni di login ancora libere

    def next_rep(typist: str) -> tuple[np.ndarray, str]:
        if not pools[typist]:
            raise ValueError(f"ripetizioni di login finite per {typist}")
        i = pools[typist].pop(0)                                    # ognuna usata una volta sola
        return cmu.X[i], f"{typist}/{cmu.session[i]}/{cmu.rep[i]}"

    # --- 6. tuning/test per persona ----------------------------------------
    order = rng.permutation(n_registered)
    reg_split = {registered[i]: ("tuning" if k < n_registered // 2 else "test") for k, i in enumerate(order)}
    n_spare_tuning = (len(spare) + 1) // 2                          # 11 -> 6 tuning, 5 test
    spare_by_split = {"tuning": spare[:n_spare_tuning], "test": spare[n_spare_tuning:]}

    # --- 4. gallery e tentativi dei registrati -----------------------------
    templates, attempts = {}, []
    for s in registered:
        enroll = reps(key_map[s], enroll=True)
        if len(enroll) < 2:
            raise ValueError(f"{key_map[s]}: servono almeno 2 ripetizioni nella sessione 1")
        templates[s] = make_template(cmu.X[enroll])
        for face in photos[s][1:1 + max_probes]:
            x, src = next_rep(key_map[s])
            attempts.append(Attempt(s, s, face, x, src, reg_split[s]))

    # --- 5. gli sconosciuti ------------------------------------------------
    outsiders = sorted(set(photos) - set(registered))
    if len(outsiders) < n_unknown:
        raise ValueError(f"solo {len(outsiders)} persone fuori dalla gallery, ne servono {n_unknown}")
    chosen = rng.choice(outsiders, n_unknown, replace=False).tolist()
    for k, s in enumerate(chosen):
        split = "tuning" if k < n_unknown // 2 else "test"
        pool = spare_by_split[split]
        face = photos[s][int(rng.integers(len(photos[s])))]
        x, src = next_rep(pool[k % len(pool)])                     # dattilografi liberi a turno
        attempts.append(Attempt(None, s, face, x, src, split))

    return LoginDataset(gallery_ids=registered, gallery_faces=[photos[s][0] for s in registered],
                        key_templates=templates, attempts=attempts, key_map=key_map)


def summary(ds: LoginDataset) -> dict:
    """Conteggi del dataset: quanti registrati, tentativi e sconosciuti per gruppo.

    RESTITUISCE : es. {"registered": 40, "tuning": {"genuine": 155, "unknown": 160}, ...}
    CHIAMATA DA : (poi) scripts/eval_stepup.py, tests/test_simulated.py
    """
    out = {"registered": len(ds.gallery_ids)}
    for split in ("tuning", "test"):
        a = [t for t in ds.attempts if t.split == split]
        out[split] = {"genuine": sum(t.true_id is not None for t in a),
                      "unknown": sum(t.true_id is None for t in a),
                      "people": len({t.person for t in a})}
    return out


# ---------------------------------------------------------------------------
# Foto di login degradate: per provare lo step-up quando il volto sbaglia
# ---------------------------------------------------------------------------
# Con ArcFace su 40 persone il volto non sbaglia quasi mai, e lo step-up non ha niente
# da salvare. Una prova (2 dicembre) ha mostrato che ArcFace comincia a sbagliare solo
# con il volto ridotto a circa 13 pixel (fattore 8): fattore 8 -> 5% di FRR col solo
# volto, 10 -> 17%, 12 -> 40%. Si degradano SOLO le foto di login: i template della
# gallery restano quelli buoni della registrazione.

PARTS = {"arcface": (0, 512), "lbp": (512, 512 + 2891), "quality": (3403, 3408), "magface": (3408, 3409)}
LOGIN_VECTOR_SIZE = 3409


def degrade(img: np.ndarray, factor: int) -> np.ndarray:
    """Riduce la risoluzione: rimpicciolisce di `factor` e riporta alla dimensione originale.

    COME LO CALCOLA IL CODICE
        cv2.resize a (larghezza / factor, altezza / factor) facendo la media dei pixel
        (INTER_AREA), poi di nuovo alla dimensione originale (INTER_LINEAR): l'immagine
        ha la stessa grandezza ma i dettagli di una foto piccola, come un volto lontano
        dalla webcam o una webcam scadente.

    ESEMPIO : foto LFW 250 x 250, factor 8 -> 31 x 31 -> di nuovo 250 x 250;
              il volto, largo circa 110 pixel, ne conserva il dettaglio di circa 13
    INPUT       : img = foto BGR; factor = intero >= 1 (1 = nessuna degradazione)
    RESTITUISCE : foto BGR della stessa dimensione
    CHIAMATA DA : scripts/eval_stepup.py, tests/test_simulated.py
    """
    import cv2

    if factor <= 1:
        return img
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def login_vector(img: np.ndarray, embedder, magface, select: str = "center") -> np.ndarray:
    """Tutto quello che serve di una foto di login, con UN solo rilevamento del volto.

    COME LO CALCOLA IL CODICE
        embedder.quality_inputs: rilevamento, ritaglio allineato 112 x 112, 5 e 106 punti;
        poi dallo STESSO ritaglio:
            posizioni    0..511    ArcFace   (embedder.embed_crop, uguale a embed)
            posizioni  512..3402   LBP       (lbp_descriptor, 2891 numeri)
            posizioni 3403..3407   qualita'  [roll, yaw, r, SI, SY] (quality_measures)
            posizione  3408        MagFace   (lunghezza del vettore)
        Se il volto non viene trovato: tutto nan (il login fallira').

    INPUT       : img = foto BGR (gia' degradata); embedder = FaceEmbedder(landmarks=True);
                  magface = face.magface.MagFace()
    RESTITUISCE : array float32 di 3409 numeri
    CHIAMA      : FaceEmbedder.quality_inputs, embed_crop, lbp_descriptor, quality_measures,
                  MagFace.magnitude
    CHIAMATA DA : scripts/eval_stepup.py
    """
    from secondlook.face.lbp import lbp_descriptor
    from secondlook.face.quality import quality_measures

    out = np.full(LOGIN_VECTOR_SIZE, np.nan, dtype=np.float32)
    try:
        crop, kps5, lm106 = embedder.quality_inputs(img, select=select)
    except ValueError:                                           # nessun volto trovato
        return out
    out[0:512] = embedder.embed_crop(crop)
    out[512:3403] = lbp_descriptor(crop)
    out[3403:3408] = quality_measures(crop, kps5, lm106)
    out[3408] = magface.magnitude(crop)
    return out
