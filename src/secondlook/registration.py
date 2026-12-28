"""La registrazione dal vivo della demo: 5 foto e 10 frasi, e la persona entra in gallery (Fase 8).

DOVE FINISCONO I DATI
    data/demo/users/d01.npz, d02.npz, ...   un file per persona, separato dai 18 degli esperimenti.
    Dentro ci sono solo numeri: 5 x 512 (volto) e 10 x 91 (tempi). Le foto non si salvano.
    data/demo/gallery.npz (i 18) non viene mai modificato.

IL PROBLEMA DEL DOPPIO
    Se una persona della raccolta (es. s01) si registra di nuovo e resta anche il vecchio codice, in
    gallery c'e' due volte e diventa il sosia di se stessa:
        nuovo 0.20   vecchio 0.22   ->  phi = 0.02 / 1.03 = 0.02  ->  step-up SEMPRE
    Per questo, appena una foto somiglia a un registrato, il server lo segnala; se la persona
    conferma, il nuovo codice SOSTITUISCE il vecchio nella gallery della demo. Cancellando la nuova
    registrazione, il vecchio codice torna.

MAPPA DELLE CHIAMATE
    Registration.add_photo, add_phrase   raccolgono e controllano
    Users.gallery                        i 18 + le persone registrate - i codici sostituiti
    Chi usa questo file da fuori: app/demo.py, tests/test_registration.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from secondlook.gallery import Gallery
from secondlook.keystroke.features import extract_features

N_PHOTOS = 5                                          # come nella raccolta
N_PHRASES = 10


class DifferentPerson(ValueError):
    """La foto non sembra della stessa persona delle precedenti."""


@dataclass
class Registration:
    """Una registrazione in corso, tenuta in memoria finche' non e' completa."""

    faces: list = field(default_factory=list)
    times: list = field(default_factory=list)
    replaces: str = ""                                # codice da sostituire, "" = nessuno
    similar: str = ""                                 # il registrato a cui somiglia, gia' segnalato

    def add_photo(self, embedding: np.ndarray, gallery: Gallery, t_face: float) -> str:
        """Aggiunge una foto. RESTITUISCE il registrato a cui somiglia (una volta sola), altrimenti "".

        SOLLEVA : DifferentPerson se dista dalla prima foto piu' della soglia del volto:
                  probabilmente davanti alla webcam si e' messo qualcun altro
        """
        if len(self.faces) >= N_PHOTOS:
            raise ValueError("le foto ci sono gia' tutte")
        e = np.asarray(embedding, dtype=float)
        e = e / np.linalg.norm(e)
        if self.faces and 1.0 - float(self.faces[0] @ e) > t_face:
            raise DifferentPerson("questa foto non sembra della stessa persona delle altre")
        self.faces.append(e)
        names, d = gallery.rank(e)
        if self.similar or d[0] > t_face:
            return ""
        self.similar = names[0]
        return names[0]

    def add_phrase(self, events: list[dict]) -> None:
        """Aggiunge una ripetizione. SOLLEVA InvalidRepetition se la frase ha un errore."""
        times = extract_features(events)
        if len(self.times) >= N_PHRASES:
            raise ValueError("le frasi ci sono gia' tutte")
        self.times.append(times)

    @property
    def complete(self) -> bool:
        return len(self.faces) == N_PHOTOS and len(self.times) == N_PHRASES


class Users:
    """Le persone registrate dal vivo, una per file, sopra la gallery dei 18."""

    def __init__(self, folder: str | Path, base: Gallery):
        self.folder, self.base = Path(folder), base

    def _files(self) -> list[Path]:
        return sorted(p for p in self.folder.glob("d*.npz") if re.fullmatch(r"d\d{2}", p.stem))

    def list(self) -> list[dict]:
        """[{"code": "d01", "replaces": "s01", "created": "2026-12-28 16:00"}, ...]

        replaces puo' avere piu' codici: d02 al posto di d01, che era al posto di s01 -> "d01 s01".
        Cosi', se poi si cancella d01, s01 resta sostituito e la persona non torna doppia.
        """
        out = []
        for p in self._files():
            with np.load(p) as z:
                out.append({"code": p.stem, "replaces": str(z["replaces"]), "created": str(z["created"])})
        return out

    def gallery(self) -> Gallery:
        """La gallery della demo: i 18, piu' i registrati dal vivo, meno i codici sostituiti."""
        g = self.base.without()                       # una copia: quella dei 18 non cambia
        replaced = set()
        for p in self._files():
            with np.load(p) as z:
                g.add(p.stem, z["faces"], z["times"])
                replaced.update(str(z["replaces"]).split())
        return g.without(*replaced)

    def save(self, r: Registration) -> str:
        """Scrive una registrazione completa e RESTITUISCE il nuovo codice (d01, d02, ...)."""
        if not r.complete:
            raise ValueError("registrazione non completa")
        n = max((int(p.stem[1:]) for p in self._files()), default=0) + 1
        if n > 99:
            raise ValueError("troppe registrazioni: cancellarne qualcuna")
        older = {u["code"]: u["replaces"] for u in self.list()}.get(r.replaces, "")
        replaces = f"{r.replaces} {older}".strip()
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / f"d{n:02d}.npz", "xb") as f:                    # "xb": mai sovrascrivere
            np.savez(f, faces=np.array(r.faces), times=np.array(r.times), replaces=np.array(replaces),
                     created=np.array(datetime.now().strftime("%Y-%m-%d %H:%M")))
        return f"d{n:02d}"

    def delete(self, code: str) -> bool:
        """Cancella per sempre una registrazione dal vivo. I codici s.. della raccolta non si toccano."""
        path = self.folder / f"{code}.npz"
        if not re.fullmatch(r"d\d{2}", code) or not path.exists():
            return False
        path.unlink()
        return True
