"""Normalizzazione dei punteggi prima della fusione (Step 8, Fase 6b).

TEORIA (appunti, cap. 12 "Score normalisation"; guida del progetto, 3.3)
    Nella fusione si sommano due punteggi: S_face (distanza coseno del volto, circa 0-1)
    e S_key (Manhattan scalata del keystroke, decine). Cosi' come escono non sono
    confrontabili: sommati, il keystroke schiaccerebbe il volto solo perche' i suoi
    numeri sono piu' grandi. La normalizzazione porta i due punteggi su una scala comune.
    Gli appunti chiedono che sia ROBUSTA (poco influenzata da valori anomali) ed
    EFFICACE (che conservi la forma della distribuzione originale).
    I parametri (minimo, massimo, media, ...) si stimano SOLO sui tentativi del gruppo
    di TUNING e poi si applicano, uguali, al test (decisione 5 della pipeline).
    Tutti e due i punteggi sono distanze: dopo la normalizzazione resta "piu' basso =
    piu' simile", quindi la fusione e' una somma pesata e si accetta se S_fuso <= soglia.

TRE METODI
    min-max   (s - min) / (max - min)                         min, max: tutti i punteggi di tuning
              riporta il tuning tra 0 e 1; nel test puo' uscire un po' fuori (non si taglia,
              per non appiattire i valori estremi). Sensibile ai valori anomali.
    z-score   (s - media) / deviazione standard               su tutti i punteggi di tuning
              media 0 e deviazione 1; non garantisce un intervallo comune.
    tanh      0.5 * (tanh(0.01 * (s - mu_G) / sigma_G) + 1)   mu_G, sigma_G: solo i GENUINI
              (Jain, Nandakumar e Ross 2005) sempre tra 0 e 1, robusta agli estremi; i valori
              si concentrano vicino a 0.5. L'originale usa gli stimatori di Hampel per mu_G
              e sigma_G; noi usiamo media e deviazione standard dei genuini (da dichiarare).

ESEMPIO (dalla guida del progetto, numeri inventati, min-max)
    volto:      S_face = 0.45, tuning da 0.20 a 1.00  ->  (0.45 - 0.20) / 0.80 = 0.31
    keystroke:  S_key  = 12,   tuning da 2 a 30       ->  (12 - 2) / 28        = 0.36
    fusione 0.5 / 0.5:  0.5 * 0.31 + 0.5 * 0.36 = 0.34

COSA C'E' IN QUESTO FILE
    METHODS      i tre metodi
    Normalizer   i parametri stimati sul tuning; normalizer(s) li applica
    fit          stima i parametri di un metodo dai punteggi di tuning

MAPPA DELLE CHIAMATE
    fit -> Normalizer;  Normalizer.__call__
    Chi usa questo file da fuori: (poi) fusion/stepup.py, scripts/eval_stepup.py,
    tests/test_normalize.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METHODS = ("minmax", "zscore", "tanh")


@dataclass
class Normalizer:
    """I parametri di una normalizzazione, stimati sul tuning.

    method  "minmax", "zscore" o "tanh"
    a, b    minmax: a = minimo, b = massimo
            zscore: a = media, b = deviazione standard (di tutti i punteggi)
            tanh:   a = media, b = deviazione standard (dei soli genuini)
    """

    method: str
    a: float
    b: float

    def __call__(self, scores) -> np.ndarray:
        """Applica la normalizzazione (agli stessi punteggi o a quelli del test).

        ESEMPI
            minmax (a 0.20, b 1.00):  0.45 -> (0.45 - 0.20) / 0.80          = 0.3125
            zscore (a 0.60, b 0.20):  0.45 -> (0.45 - 0.60) / 0.20          = -0.75
            tanh   (a 0.35, b 0.10):  0.45 -> 0.5 * (tanh(0.01 * 1.0) + 1)  = 0.505
        """
        s = np.asarray(scores, dtype=float)
        if self.method == "minmax":
            return (s - self.a) / (self.b - self.a)
        if self.method == "zscore":
            return (s - self.a) / self.b
        return 0.5 * (np.tanh(0.01 * (s - self.a) / self.b) + 1.0)


def fit(method: str, scores, genuine=None) -> Normalizer:
    """Stima i parametri di una normalizzazione dai punteggi del gruppo di tuning.

    COME LO CALCOLA IL CODICE
        minmax  minimo e massimo di tutti i punteggi
        zscore  media e deviazione standard di tutti i punteggi
        tanh    media e deviazione standard dei soli punteggi GENUINI (genuine = True)

    ESEMPIO
        punteggi di tuning [0.2, 0.4, 0.6, 1.0], genuini [True, True, False, False]
        minmax -> (0.2, 1.0);  zscore -> (0.55, 0.296);  tanh -> (0.3, 0.1)

    INPUT       : method; scores = punteggi di tuning; genuine = maschera dei genuini
                  (serve solo a tanh)
    RESTITUISCE : Normalizer
    SOLLEVA     : ValueError se il metodo e' sconosciuto, se mancano i genuini per tanh,
                  o se i punteggi sono tutti uguali (si dividerebbe per zero)
    CHIAMATA DA : (poi) fusion/stepup.py, scripts/eval_stepup.py, tests/test_normalize.py
    """
    s = np.asarray(scores, dtype=float)
    if method == "minmax":
        a, b = float(s.min()), float(s.max())
        spread = b - a
    elif method == "zscore":
        a, b = float(s.mean()), float(s.std())
        spread = b
    elif method == "tanh":
        if genuine is None or not np.any(genuine):
            raise ValueError("tanh si stima sui punteggi genuini: passa la maschera genuine")
        g = s[np.asarray(genuine, dtype=bool)]
        a, b = float(g.mean()), float(g.std())
        spread = b
    else:
        raise ValueError(f"metodo sconosciuto: {method!r} (usa {METHODS})")
    if spread <= 0:
        raise ValueError(f"{method}: i punteggi di tuning sono tutti uguali, non si puo' normalizzare")
    return Normalizer(method, a, b)
