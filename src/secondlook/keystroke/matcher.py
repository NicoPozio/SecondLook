"""Template del keystroke e distanza di Manhattan scalata (Step 7, Fase 6a).

TEORIA
    Una persona digita la stessa frase piu' volte alla registrazione. Ogni ripetizione
    e' una riga di numeri: i tempi H (hold), DD (down-down) e UD (up-down), in ms
    (vedi eval/datasets.KeystrokeSet). Il TEMPLATE ricorda, colonna per colonna:
        media mu        "di solito questa persona impiega tanto"
        variabilita' a  "di solito si allontana dalla sua media di tanto"
                        = scarto ASSOLUTO medio dalla media (il segno non conta)
    Una ripetizione nuova x si confronta con la DISTANZA DI MANHATTAN SCALATA:
        distanza = somma su tutte le colonne di |x - mu| / a
    Ogni scarto pesa in proporzione a quanto la persona e' costante su quel tempo:
    uno scarto di 60 ms su un tempo che lei varia sempre di 67 ms pesa meno di uno
    di 35 ms su un tempo che tiene costante entro 14 ms.
    Piu' la distanza e' bassa, piu' la ripetizione somiglia alla persona.
    E' il detector "Manhattan (scaled)" del benchmark di Killourhy e Maxion (2009).
    Nella Fase 6b questa distanza e' S_key, il punteggio del keystroke da fondere col volto.

ESEMPIO (dati veri del CMU, persona s002, solo 3 colonne: H.period, UD.period.t, H.t)
    registrazione, 5 ripetizioni:  (149.1, 248.8, 106.9) (111.1, 234.0, 69.4)
                                   (132.8,  74.4,  73.1) (129.1, 122.4, 105.9)
                                   (124.9, 106.8,  89.5)
    media        mu = (129.4, 157.3, 89.0)
    variabilita'  a = (  9.2,  67.3, 14.2)
    prova genuina (139.4, 94.9, 81.3):     1.08 + 0.93 + 0.54 = 2.55
    impostore s003 (133.3, 130.3, 124.6):  0.42 + 0.40 + 2.52 = 3.34

COSA C'E' IN QUESTO FILE
    MIN_SCALE          variabilita' minima, per non dividere per zero
    KeystrokeTemplate  media e variabilita' di una persona
    make_template      dalle ripetizioni di registrazione al template
    score              distanza di UNA ripetizione dal template (= S_key)
    scores             distanze di tante ripetizioni insieme

MAPPA DELLE CHIAMATE
    make_template -> KeystrokeTemplate;  score -> scores
    Chi usa questo file da fuori: scripts/eval_keystroke.py, tests/test_matcher.py,
    (poi) fusion/stepup.py nella Fase 6b
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Se una colonna ha variabilita' 0 (tutte le ripetizioni identiche, possibile con poche
# ripetizioni), dividere per 0 darebbe infinito. Si usa al minimo 1 ms: e' circa dieci
# volte la precisione dei timestamp del browser (0.1 ms). Scelta nostra, da dichiarare.
MIN_SCALE = 1.0


@dataclass
class KeystrokeTemplate:
    """Il template del keystroke di una persona.

    mean   media di ogni tempo sulle ripetizioni di registrazione (ms)
    scale  variabilita' di ogni tempo: scarto assoluto medio, almeno MIN_SCALE (ms)
    n      quante ripetizioni sono servite a costruirlo
    """

    mean: np.ndarray
    scale: np.ndarray
    n: int


def make_template(rows: np.ndarray) -> KeystrokeTemplate:
    """Dalle ripetizioni di registrazione al template (media e variabilita' per colonna).

    COME LO CALCOLA IL CODICE
        mean  = media di ogni colonna
        scale = media di |riga - mean| per ogni colonna (scarto assoluto medio),
                portata ad almeno MIN_SCALE

    ESEMPIO (colonna H.period dell'esempio in cima al file)
        mean  = (149.1 + 111.1 + 132.8 + 129.1 + 124.9) / 5 = 647.0 / 5 = 129.4
        scarti  19.7, 18.3, 3.4, 0.3, 4.5
        scale = (19.7 + 18.3 + 3.4 + 0.3 + 4.5) / 5 = 46.2 / 5 = 9.24

    INPUT       : rows = array (n_ripetizioni, n_tempi) in ms, almeno 2 ripetizioni
    RESTITUISCE : KeystrokeTemplate
    SOLLEVA     : ValueError se le ripetizioni sono meno di 2 (con una sola non si
                  puo' stimare quanto la persona varia)
    CHIAMATA DA : scripts/eval_keystroke.py, tests/test_matcher.py
    """
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[0] < 2:
        raise ValueError(f"servono almeno 2 ripetizioni (righe) per il template, non {rows.shape}")
    mean = rows.mean(axis=0)
    scale = np.abs(rows - mean).mean(axis=0)
    return KeystrokeTemplate(mean=mean, scale=np.maximum(scale, MIN_SCALE), n=rows.shape[0])


def scores(probes: np.ndarray, template: KeystrokeTemplate) -> np.ndarray:
    """Distanza di Manhattan scalata di tante ripetizioni dal template.

    COME LO CALCOLA IL CODICE
        per ogni riga: somma su tutte le colonne di |riga - mean| / scale
        (numpy lo fa per tutte le righe insieme)

    INPUT       : probes = array (n_prove, n_tempi) in ms, stesse colonne del template
    RESTITUISCE : array di n_prove distanze (piu' bassa = piu' simile)
    SOLLEVA     : ValueError se il numero di colonne non coincide col template
    CHIAMATA DA : score, scripts/eval_keystroke.py
    """
    probes = np.atleast_2d(np.asarray(probes, dtype=float))
    if probes.shape[1] != template.mean.size:
        raise ValueError(f"la prova ha {probes.shape[1]} tempi, il template {template.mean.size}")
    return (np.abs(probes - template.mean) / template.scale).sum(axis=1)


def score(probe: np.ndarray, template: KeystrokeTemplate) -> float:
    """Distanza di Manhattan scalata di UNA ripetizione dal template: e' S_key.

    ESEMPIO (dall'esempio in cima al file)
        prova genuina (139.4, 94.9, 81.3):
            |139.4 - 129.4| /  9.2 = 1.08
            | 94.9 - 157.3| / 67.3 = 0.93
            | 81.3 -  89.0| / 14.2 = 0.54
            distanza = 1.08 + 0.93 + 0.54 = 2.55

    INPUT       : probe = un vettore di tempi in ms
    RESTITUISCE : float (piu' basso = piu' simile)
    CHIAMA      : scores
    CHIAMATA DA : (poi) fusion/stepup.py, tests/test_matcher.py
    """
    probe = np.asarray(probe, dtype=float)
    if probe.ndim != 1:
        raise ValueError("score confronta una ripetizione sola: per tante usa scores")
    return float(scores(probe, template)[0])
