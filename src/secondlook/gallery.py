"""La gallery del login: tutto quello che il sistema sa delle persone registrate.

PERCHE'
    Durante un login il server deve confrontare la foto con TUTTI i registrati. Ricalcolare ogni
    volta i loro embedding richiederebbe minuti: qui si calcolano una volta e si salvano in un
    file solo, che si legge in un attimo.

COSA CONTIENE, per ogni persona
    volto        5 embedding ArcFace (512 numeri l'uno), uno per foto di registrazione
    keystroke    1 template: 91 medie e 91 variabilita', da 10 ripetizioni della frase
    NON contiene foto, ne' digitazioni, ne' nomi: solo numeri e codici (s01, s02, ...).

ESEMPIO, con 2 persone e 2 foto a testa (distanze inventate)
    login contro le foto    s01: 0.25  0.40      s02: 0.90  0.80
    si tiene la piu' vicina s01: 0.25            s02: 0.80
    rank  ->  ["s01", "s02"], [0.25, 0.80]       candidato = s01, d1 = 0.25, d2 = 0.80

MAPPA DELLE CHIAMATE
    Gallery.rank -> distanza coseno tra il login e tutte le foto
    Gallery.key_distance -> keystroke.matcher.score
    Chi usa questo file da fuori: scripts/build_gallery.py, tests/test_gallery.py, (poi) l'API di login
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from secondlook.keystroke.matcher import KeystrokeTemplate, make_template, score


def _unit(v: np.ndarray) -> np.ndarray:
    """Porta ogni riga a lunghezza 1: cosi' la distanza coseno e' 1 - prodotto."""
    v = np.atleast_2d(np.asarray(v, dtype=float))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@dataclass
class Gallery:
    """Le persone registrate.

    faces    {"s01": matrice (5 foto x 512)}
    keys     {"s01": KeystrokeTemplate}
    """

    faces: dict[str, np.ndarray]
    keys: dict[str, KeystrokeTemplate]

    def __post_init__(self):
        if set(self.faces) != set(self.keys):
            raise ValueError(f"volto e keystroke non hanno le stesse persone: {set(self.faces) ^ set(self.keys)}")

    @property
    def people(self) -> list[str]:
        """I codici registrati, in ordine."""
        return sorted(self.faces)

    def add(self, person: str, embeddings: np.ndarray, repetitions: np.ndarray) -> None:
        """Registra una persona (o rifa' la sua registrazione).

        INPUT   : embeddings = (foto x 512); repetitions = (ripetizioni x 91 tempi) in ms
        SOLLEVA : ValueError se un volto non e' stato trovato (nan) o le ripetizioni sono meno di 2
        """
        embeddings = np.atleast_2d(np.asarray(embeddings, dtype=float))
        if not np.isfinite(embeddings).all():
            raise ValueError(f"{person}: in almeno una foto il volto non e' stato trovato")
        template = make_template(repetitions)
        self.faces[person], self.keys[person] = _unit(embeddings), template

    def without(self, *codes: str) -> "Gallery":
        """Una copia senza alcune persone; il file e questa gallery non cambiano.

        Serve in due casi: far fare lo sconosciuto a un registrato (BS 01, par. 56), e togliere il
        vecchio codice di chi si registra di nuovo, che altrimenti sarebbe il sosia di se stesso.
        """
        return Gallery({p: v for p, v in self.faces.items() if p not in codes},
                       {p: t for p, t in self.keys.items() if p not in codes})

    def rank(self, embedding: np.ndarray) -> tuple[list[str], np.ndarray]:
        """La classifica dei registrati, dal piu' vicino al piu' lontano.

        COME LO CALCOLA IL CODICE
            per ogni persona: distanza coseno dalle sue foto, si tiene la MINORE
            poi si ordinano le persone per distanza
        INPUT       : embedding = 512 numeri della foto di login
        RESTITUISCE : (persone in ordine, distanze in ordine); la prima e' il candidato.
                      Le distanze sono gia' ordinate, come le vogliono phi_relative e phi_density.
        """
        probe, people = _unit(embedding)[0], self.people
        d = np.array([(1.0 - self.faces[p] @ probe).min() for p in people])
        order = np.argsort(d, kind="stable")
        return [people[i] for i in order], d[order]

    def key_distance(self, person: str, times: np.ndarray) -> float:
        """Quanto una digitazione (91 tempi) e' lontana dal modo di scrivere di UNA persona."""
        return score(times, self.keys[person])

    def save(self, path: str | Path) -> None:
        """Scrive la gallery in un file .npz (dentro data/: sono dati biometrici)."""
        people = self.people
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path,
                 people=np.array(people),
                 face=np.vstack([self.faces[p] for p in people]),
                 face_person=np.repeat(people, [len(self.faces[p]) for p in people]),
                 key_mean=np.array([self.keys[p].mean for p in people]),
                 key_scale=np.array([self.keys[p].scale for p in people]),
                 key_n=np.array([self.keys[p].n for p in people]))

    @classmethod
    def load(cls, path: str | Path) -> "Gallery":
        """Rilegge il file scritto da save."""
        with np.load(path) as z:
            people = [str(p) for p in z["people"]]
            faces = {p: z["face"][z["face_person"] == p] for p in people}
            keys = {p: KeystrokeTemplate(mean=m, scale=s, n=int(n))
                    for p, m, s, n in zip(people, z["key_mean"], z["key_scale"], z["key_n"])}
        return cls(faces, keys)
