"""Il login, dalla foto alla decisione: e' il punto in cui tutti i pezzi si uniscono (Fase 8).

I DUE MOMENTI
    start    arriva la FOTO    stadio 1: candidato, SRR
                               -> "accepted", "rejected" oppure "phrase" (scrivi la frase)
    finish   arriva la FRASE   stadio 2: confronto col candidato, fusione
                               -> "accepted" oppure "rejected"

IL BIGLIETTO
    Tra la foto e la frase il server deve ricordarsi il candidato. Lo tiene in memoria e da' alla
    pagina solo un codice a caso, il biglietto. La pagina non puo' quindi dire "sono s14": puo' solo
    restituire il biglietto. Vale 2 minuti e una sola decisione.
    Se la frase ha un errore di battitura non c'e' nessuna decisione: il biglietto resta valido.

NIENTE VIENE SALVATO
    Foto, embedding e tempi di chi prova il login restano in memoria solo per il tempo del calcolo.

LA DECISIONE
    La prende fusion.stepup.decide, la STESSA funzione degli esperimenti (Fase 6b), con le soglie
    scelte da scripts/calibrate_demo.py.

ESEMPIO (foto normale di s14, registrato)
    distanze 0.245 (s14), 0.797, ..., 1.031     phi = (0.797 - 0.245) / 1.031 = 0.536
    phi_bar 0.249 -> SRR = (0.536 - 0.249) / 0.751 = +0.38 -> decide il volto: 0.245 <= 0.590, entra

MAPPA DELLE CHIAMATE
    face_embedding -> FaceEmbedder, degrade
    Login.start    -> Gallery.rank, phi_relative, srr, decide
    Login.finish   -> extract_features, Gallery.key_distance, fused_scores, decide
    Chi usa questo file da fuori: app/demo.py, scripts/try_login.py, tests/test_login.py
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass

import numpy as np

from secondlook.face.vector import degrade, degrade_factor
from secondlook.fusion.config import LoginConfig
from secondlook.fusion.stepup import decide, fused_scores
from secondlook.gallery import Gallery
from secondlook.keystroke.features import extract_features
from secondlook.reliability.srr import phi_relative, srr

TICKET_SECONDS = 120.0                               # quanto vale un biglietto
BAD_WEBCAM_PX = 13                                   # "webcam scadente": volto largo 13 pixel, come in Fase 6b


class NoFace(ValueError):
    """Nella foto non c'e' nessun volto: si riprova, non e' un rifiuto."""


class BadTicket(ValueError):
    """Biglietto inventato, gia' usato o scaduto: si ricomincia dalla foto."""


def face_embedding(embedder, img: np.ndarray, bad_webcam: bool = False) -> tuple[np.ndarray, int]:
    """I 512 numeri del volto piu' grande della foto, e di quante volte la foto e' stata ridotta.

    Con bad_webcam=True la foto viene prima rovinata, come nei nostri esperimenti:
        volto largo 250 pixel -> fattore 250 / 13 = 19 -> foto ridotta 19 volte e riportata grande
    RESTITUISCE : (embedding, fattore); fattore = 1 se la foto non e' stata rovinata
    SOLLEVA     : NoFace se non c'e' nessun volto
    """
    factor = 1
    try:
        if bad_webcam:
            box = embedder._detect_and_choose(img, "largest")[3].bbox
            factor = degrade_factor(int(box[2] - box[0]), BAD_WEBCAM_PX)
            img = degrade(img, factor)
        return embedder.embed(img, select="largest").embedding, factor
    except ValueError as exc:
        raise NoFace("nessun volto trovato nella foto") from exc


@dataclass
class _Pending:
    """Quello che il server ricorda tra la foto e la frase."""

    candidate: str
    d1: float
    reliability: float
    details: dict
    expires: float


class Login:
    """Il sistema di login pronto all'uso: gallery + soglie + biglietti in attesa."""

    def __init__(self, gallery: Gallery, config: LoginConfig, clock=time.monotonic):
        if len(gallery.people) < 3:
            raise ValueError("servono almeno 3 persone in gallery: con meno, phi non dice niente")
        self.gallery, self.config = gallery, config
        self._clock = clock                          # nei test si sostituisce, per non aspettare 2 minuti
        self._pending: dict[str, _Pending] = {}
        self._lock = threading.Lock()                # FastAPI puo' servire due richieste insieme

    def change_gallery(self, gallery: Gallery) -> None:
        """Nuova gallery dopo una registrazione o una cancellazione; i biglietti in attesa non valgono piu'."""
        with self._lock:
            self.gallery = gallery
            self._pending = {}

    def start(self, embedding: np.ndarray) -> dict:
        """Stadio 1: il volto. RESTITUISCE il dizionario di _answer."""
        names, d = self.gallery.rank(embedding)
        phi = phi_relative(d)
        reliability = srr(phi, self.config.phi_bar)
        p = self.config.policy
        details = {
            "candidate": names[0],
            "ranking": [[n, float(x)] for n, x in zip(names[:5], d[:5])],
            "farthest": float(d[-1]), "people": len(names),
            "phi": phi, "phi_bar": self.config.phi_bar, "srr": reliability,
            "d1": float(d[0]), "t_face": p.t_face,
        }
        entered, stepped = decide([names[0]], [d[0]], [reliability], [np.nan], p)
        if not stepped[0]:
            ok = entered[0] is not None
            why = (f"risposta affidabile (SRR {reliability:+.2f}): decide il solo volto. "
                   f"Distanza {d[0]:.3f} {'<=' if ok else '>'} soglia {p.t_face:.3f}")
            return self._answer("accepted" if ok else "rejected", details, why, person=entered[0])
        ticket = secrets.token_urlsafe(16)
        with self._lock:
            now = self._clock()
            self._pending = {k: v for k, v in self._pending.items() if v.expires > now}
            self._pending[ticket] = _Pending(names[0], float(d[0]), reliability, details, now + TICKET_SECONDS)
        why = f"risposta non affidabile (SRR {reliability:+.2f}, non positivo): serve il secondo tratto"
        return self._answer("phrase", details, why, ticket=ticket)

    def finish(self, ticket: str, events: list[dict]) -> dict:
        """Stadio 2: la frase, confrontata SOLO con il template del candidato.

        SOLLEVA : InvalidRepetition se la frase non e' quella giusta (il biglietto resta valido);
                  BadTicket se il biglietto non esiste, e' gia' stato usato o e' scaduto
        """
        with self._lock:
            waiting = self._pending.get(ticket)
        if waiting is None or waiting.expires <= self._clock():
            raise BadTicket("login scaduto: si ricomincia dalla foto")
        times = extract_features(events)             # prima di consumare il biglietto
        with self._lock:
            if self._pending.pop(ticket, None) is None:
                raise BadTicket("login gia' usato: si ricomincia dalla foto")
        p = self.config.policy
        s_key = self.gallery.key_distance(waiting.candidate, times)
        s_fused = float(fused_scores(waiting.d1, s_key, p))
        entered, _ = decide([waiting.candidate], [waiting.d1], [waiting.reliability], [s_key], p)
        ok = entered[0] is not None
        details = waiting.details | {
            "s_key": s_key, "n_face": float(p.norm_face(waiting.d1)), "n_key": float(p.norm_key(s_key)),
            "w": p.w, "s_fused": s_fused, "t_fused": p.t_fused}
        why = (f"volto e keystroke insieme: S_fuso {s_fused:.3f} {'<=' if ok else '>'} soglia {p.t_fused:.3f}")
        return self._answer("accepted" if ok else "rejected", details, why, person=entered[0])

    @staticmethod
    def _answer(outcome: str, details: dict, why: str, person=None, ticket=None) -> dict:
        """La risposta, uguale per i due momenti.

        outcome   "accepted", "rejected" o "phrase"
        person    chi e' entrato (None se nessuno)
        ticket    il biglietto, solo con "phrase"
        reason    il motivo, in parole
        details   tutti i numeri, per il pannello della demo: in un login vero NON si manderebbero,
                  perche' direbbero a uno sconosciuto a chi somiglia
        """
        return {"outcome": outcome, "person": None if person is None else str(person), "ticket": ticket,
                "reason": why, "details": details}
