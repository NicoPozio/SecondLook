"""Aggiornamento dei template dopo i login riusciti (Fase 7).

TEORIA
    Il template si crea alla registrazione, ma la persona cambia nel tempo: scrive piu'
    in fretta a forza di ripetere la frase, si fa crescere la barba, cambia la luce.
    Il template "invecchia" (DERIVA, template ageing) e l'FRR sale.
    Rimedio: aggiornare il template con i login accettati, cosi' segue la persona.
    Rischio: se viene accettato un impostore e il suo campione entra nel template, il
    template si sposta verso di lui e al giro dopo lo accetta piu' facilmente
    (CONTAMINAZIONE, template poisoning).

    Come si aggiorna:
        keystroke  FINESTRA MOBILE: la MEDIA del template e' fatta delle ultime n
                   ripetizioni accettate (n = 20, come alla registrazione). Ne entra
                   una nuova, esce la piu' vecchia.
                   La VARIABILITA' (scale) invece resta quella della registrazione.
                   Perche': nella finestra entrano solo le ripetizioni ACCETTATE, cioe'
                   quelle gia' vicine al template. Ricalcolando la variabilita' su di
                   loro la persona sembra piu' costante di quanto sia, le distanze
                   crescono e il sistema la rifiuta sempre di piu'. Sul CMU (sessione 8,
                   politica naive) l'FRR arriva all'85% ricalcolandola e resta intorno al
                   15% tenendola fissa (scripts/eval_update.py --update-scale).
        volto      MEDIA MOBILE ESPONENZIALE sull'embedding (vettore di lunghezza 1):
                       t_nuovo = normalizza( (1 - alpha) * t + alpha * x )
                   alpha = quanto pesa il login nuovo (0.2 = 20%).

    Quando si aggiorna (POLITICHE):
        never     mai: il riferimento, mostra la deriva
        naive     a ogni login accettato (anche dopo lo step-up)
        cautious  solo se il sistema era SICURO: SRR alto senza step-up nel sistema
                  completo; per il keystroke da solo, distanza sotto una soglia piu'
                  severa di quella di accettazione
        anchor    come cautious, e in piu' il login deve essere vicino anche al template
                  ORIGINALE della registrazione (l'"ancora"): il template puo' seguire la
                  persona, ma non allontanarsi troppo da come era alla registrazione

ESEMPIO (keystroke, una sola colonna, finestra da 3 invece che da 20)
    finestra   [100, 102,  98]   media 100.0
    arriva 90, accettato e la politica lo permette:
    finestra   [102,  98,  90]   media  96.7      (il 100 piu' vecchio esce)

ESEMPIO (volto, 2 dimensioni invece di 512, alpha = 0.2)
    t = (1, 0),  x = (0.6, 0.8)
    0.8 * (1, 0) + 0.2 * (0.6, 0.8) = (0.92, 0.16)     lunghezza 0.934
    normalizza: (0.92 / 0.934, 0.16 / 0.934) = (0.985, 0.171)

COSA C'E' IN QUESTO FILE
    POLICIES          i nomi delle tre politiche
    should_update     la regola: si aggiorna o no questo login?
    KeystrokeWindow   template del keystroke a finestra mobile, che ricorda anche
                      quali campioni erano di un impostore (per misurare la contaminazione)
    update_face       un passo di media mobile sull'embedding del volto

MAPPA DELLE CHIAMATE
    KeystrokeWindow -> keystroke/matcher.make_template
    Chi usa questo file da fuori: scripts/eval_update.py, tests/test_update.py
"""
from __future__ import annotations

from collections import deque

import numpy as np

from secondlook.keystroke.matcher import KeystrokeTemplate, make_template, scores

POLICIES = ("never", "naive", "cautious", "anchor")
WINDOW = 20      # ripetizioni nel template del keystroke, come alla registrazione
ALPHA = 0.2      # peso del login nuovo nell'aggiornamento del volto


def should_update(policy: str, accepted: bool, confident: bool, anchored: bool = True) -> bool:
    """Decide se un login aggiorna il template.

    COME DECIDE
        never     -> mai
        naive     -> se il login e' stato accettato
        cautious  -> se il login e' stato accettato E il sistema era sicuro
        anchor    -> se accettato E sicuro E vicino al template originale
    INPUT       : policy = una di POLICIES; accepted = il login e' entrato;
                  confident = il sistema era sicuro (SRR alto, o distanza molto bassa);
                  anchored = il login e' vicino al template ORIGINALE (sotto la soglia
                  di accettazione calcolata contro il template della registrazione)
    RESTITUISCE : bool
    SOLLEVA     : ValueError se la politica non esiste
    CHIAMATA DA : scripts/eval_update.py, tests/test_update.py
    """
    if policy == "never":
        return False
    if policy == "naive":
        return bool(accepted)
    if policy == "cautious":
        return bool(accepted and confident)
    if policy == "anchor":
        return bool(accepted and confident and anchored)
    raise ValueError(f"politica sconosciuta: {policy!r}, scegli tra {POLICIES}")


class KeystrokeWindow:
    """Template del keystroke fatto dalle ultime `size` ripetizioni accettate.

    Oltre ai tempi ricorda, per ogni ripetizione nella finestra, se era di un impostore:
    serve solo alla simulazione, per misurare la contaminazione (nel sistema vero non
    si sa chi ha digitato davvero).

    ATTRIBUTI
        rows      deque delle ripetizioni (ognuna un array di tempi in ms)
        impostor  deque di bool, stesso ordine: True = ripetizione di un impostore
        template  KeystrokeTemplate ricalcolato a ogni aggiornamento
        initial   il template della registrazione, per misurare la deriva
        update_scale  False (default): si aggiorna solo la media, la variabilita' resta
                      quella della registrazione; True: si ricalcola anche lei
    """

    def __init__(self, enroll_rows: np.ndarray, size: int = WINDOW, update_scale: bool = False):
        enroll_rows = np.asarray(enroll_rows, dtype=float)
        if enroll_rows.shape[0] < size:
            raise ValueError(f"servono almeno {size} ripetizioni di registrazione, non {enroll_rows.shape[0]}")
        self.rows = deque(enroll_rows[-size:], maxlen=size)
        self.impostor = deque([False] * size, maxlen=size)
        self.template = make_template(np.array(self.rows))
        self.initial = self.template
        self.update_scale = update_scale

    def score(self, probe: np.ndarray) -> float:
        """Distanza di Manhattan scalata della ripetizione dal template ATTUALE."""
        return float(scores(probe, self.template)[0])

    def score_initial(self, probe: np.ndarray) -> float:
        """Distanza dal template della REGISTRAZIONE (serve alla politica anchor)."""
        return float(scores(probe, self.initial)[0])

    def add(self, probe: np.ndarray, is_impostor: bool = False) -> None:
        """Mette la ripetizione nella finestra (esce la piu' vecchia) e ricalcola il template.

        Media sempre ricalcolata; variabilita' ricalcolata solo se update_scale.
        """
        self.rows.append(np.asarray(probe, dtype=float))
        self.impostor.append(bool(is_impostor))
        t = make_template(np.array(self.rows))
        scale = t.scale if self.update_scale else self.initial.scale
        self.template = KeystrokeTemplate(mean=t.mean, scale=scale, n=t.n)

    def contamination(self) -> float:
        """Quota della finestra fatta di ripetizioni di impostori (0 = pulita)."""
        return float(np.mean(self.impostor))

    def drift(self) -> float:
        """Quanto il template si e' spostato da quello di registrazione.

        = media su tutte le colonne di |media_attuale - media_iniziale| / scala_iniziale,
        cioe' lo spostamento in "unita' di variabilita'" della persona alla registrazione.
        """
        t, t0 = self.template, self.initial
        return float(np.mean(np.abs(t.mean - t0.mean) / t0.scale))


def update_face(template: np.ndarray, probe: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Un passo di media mobile esponenziale sull'embedding del volto.

    COME LO CALCOLA IL CODICE
        v = (1 - alpha) * template + alpha * probe
        restituisce v / lunghezza(v)  (ArcFace lavora con vettori di lunghezza 1)
    ESEMPIO: vedi in cima al file, (1, 0) e (0.6, 0.8) -> (0.985, 0.171)
    INPUT       : template, probe = embedding (stessa lunghezza); alpha tra 0 e 1
    RESTITUISCE : il nuovo template, di lunghezza 1
    SOLLEVA     : ValueError se alpha e' fuori da [0, 1]
    CHIAMATA DA : scripts/eval_update.py, tests/test_update.py
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha deve stare tra 0 e 1, non {alpha}")
    v = (1.0 - alpha) * np.asarray(template, dtype=float) + alpha * np.asarray(probe, dtype=float)
    return v / np.linalg.norm(v)


__all__ = ["POLICIES", "WINDOW", "ALPHA", "should_update", "KeystrokeWindow", "update_face"]
