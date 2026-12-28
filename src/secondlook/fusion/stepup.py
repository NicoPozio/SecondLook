"""Politica di step-up, fusione e decisione finale del login (Step 6-9, Fase 6b).

TEORIA (guida del progetto 3.3; pipeline, Fase 6b)
    Un login senza nome utente procede cosi':
      stadio 1   il volto si confronta con tutta la gallery: CANDIDATO c (il piu' vicino),
                 distanza d1 e affidabilita' r (SRR, margine, ...)
      trigger    se r >= tau la risposta e' affidabile: decide il SOLO VOLTO
                     entra come c se d1 <= t_volto, altrimenti rifiutato
                 se r <  tau scatta lo STEP-UP: si digita la frase, S_key = distanza dal
                 template keystroke DELLO STESSO c, e i due punteggi si fondono
                     S_fuso = w * N(d1) + (1 - w) * N(S_key)      (N = normalizzazione)
                     entra come c se S_fuso <= t_fuso, altrimenti rifiutato
    L'SRR non entra nella fusione: decide solo se far scattare lo step-up (decisione 4).
    tau = -inf -> mai step-up ("solo volto");  tau = +inf -> sempre ("sempre entrambi").

ERRORI (stessa definizione dell'identificazione open-set della Fase 2)
    registrato u   entra come u            giusto
                   rifiutato               FALSO RIFIUTO
                   entra come v != u       FALSO RIFIUTO e, contato a parte, SCAMBIO ACCETTATO
                                           (qualcuno e' entrato nell'account di v)
    sconosciuto    rifiutato               giusto
                   entra come qualcuno     FALSO ACCETTO
    FAR = sconosciuti che entrano / sconosciuti
    FRR = registrati che non entrano come se' stessi / registrati

ESEMPIO (t_volto 0.60, tau 0, t_fuso 0.40, w 0.5, min-max: volto 0.20-1.00, keystroke 10-100)
    A  Tony_Blair, candidato Tony_Blair, d1 0.35, SRR +0.6  -> solo volto, 0.35 <= 0.60: entra   giusto
    B  sconosciuto, candidato Gordon_Brown, d1 0.55, SRR -0.3, S_key 80
         S_fuso = 0.5 * 0.4375 + 0.5 * 0.7778 = 0.6076 > 0.40: rifiutato   giusto
         (con il solo volto sarebbe entrato: 0.55 <= 0.60)
    C  Adrien_Brody, candidato Adrien_Brody, d1 0.58, SRR -0.1, S_key 30
         S_fuso = 0.5 * 0.475 + 0.5 * 0.2222 = 0.3486 <= 0.40: entra   giusto
    D  Mario, candidato Luigi, d1 0.50, SRR +0.2 -> solo volto: entra come Luigi
         falso rifiuto per Mario + scambio accettato

COSA C'E' IN QUESTO FILE
    StepupPolicy   le soglie, il peso e le due normalizzazioni
    decide         per tanti login: chi entra (o nessuno) e se e' scattato lo step-up
    outcomes       confronto con l'identita' vera: FAR, FRR, scambi accettati, quota di step-up

MAPPA DELLE CHIAMATE
    decide -> fusion.normalize.Normalizer;  outcomes
    Chi usa questo file da fuori: fusion/tuning.py, scripts/eval_own.py, l'API di
    login (Fase 8), tests/test_stepup.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from secondlook.fusion.normalize import Normalizer


@dataclass
class StepupPolicy:
    """Tutto quello che serve per decidere un login.

    tau        soglia di affidabilita': step-up se affidabilita' < tau
               (-inf = mai step-up, +inf = sempre)
    t_face     soglia del solo volto: entra se d1 <= t_face
    t_fused    soglia della fusione: entra se S_fuso <= t_fused
    w          peso del volto nella fusione (il keystroke pesa 1 - w)
    norm_face  normalizzazione di d1 (stimata sul tuning)
    norm_key   normalizzazione di S_key (stimata sul tuning)
    """

    tau: float
    t_face: float
    t_fused: float
    w: float
    norm_face: Normalizer
    norm_key: Normalizer


def fused_scores(d1, s_key, policy: StepupPolicy) -> np.ndarray:
    """S_fuso = w * N(d1) + (1 - w) * N(S_key).

    ESEMPIO (login B in cima al file)
        N(d1)    = (0.55 - 0.20) / 0.80 = 0.4375
        N(S_key) = (80 - 10) / 90       = 0.7778
        S_fuso   = 0.5 * 0.4375 + 0.5 * 0.7778 = 0.6076

    CHIAMATA DA : decide, fusion/tuning.py, scripts/eval_own.py
    """
    return policy.w * policy.norm_face(d1) + (1 - policy.w) * policy.norm_key(s_key)


def decide(candidates, d1, reliability, s_key, policy: StepupPolicy):
    """Decisione di tanti login: chi entra (o nessuno) e se e' scattato lo step-up.

    COME LO CALCOLA IL CODICE
        stepped = affidabilita' < tau
        dove NON c'e' step-up:  entra se d1 <= t_face
        dove c'e' step-up:      entra se S_fuso <= t_fused
        chi entra, entra come il candidato

    INPUT       : candidates = il candidato di ogni login (identita' della gallery)
                  d1 = distanza dal candidato; reliability = affidabilita' (piu' alta =
                  piu' affidabile, come in eval_srr); s_key = distanza del keystroke dal
                  template DEL CANDIDATO (usata solo dove scatta lo step-up)
    RESTITUISCE : (accepted_as, stepped): accepted_as = array con il candidato dove il login
                  e' accettato e None dove e' rifiutato; stepped = array di True/False
    CHIAMA      : fused_scores
    CHIAMATA DA : fusion/tuning.py, scripts/eval_own.py, l'API di login, tests/test_stepup.py
    """
    candidates = np.asarray(candidates, dtype=object)
    d1 = np.asarray(d1, dtype=float)
    stepped = np.asarray(reliability, dtype=float) < policy.tau
    accept = np.where(stepped, fused_scores(d1, s_key, policy) <= policy.t_fused, d1 <= policy.t_face)
    accepted_as = np.where(accept, candidates, None)
    return accepted_as, stepped


def outcomes(accepted_as, true_ids, stepped) -> dict:
    """Confronta le decisioni con le identita' vere: FAR, FRR, scambi accettati, step-up.

    COME LO CALCOLA IL CODICE
        registrati (true_id non None):  giusto se accepted_as == true_id, altrimenti
                                        falso rifiuto; se accepted_as e' un ALTRO utente
                                        e' anche uno scambio accettato
        sconosciuti (true_id None):     falso accetto se accepted_as non e' None

    ESEMPIO (i quattro login in cima al file: A, B, C registrati o no, D scambio)
        registrati A, C, D -> 1 falso rifiuto (D) su 3 -> FRR = 1/3, 1 scambio accettato
        sconosciuti B      -> 0 falsi accetti su 1    -> FAR = 0
        step-up in B e C   -> 2 su 4                  -> quota di step-up 0.5

    INPUT       : accepted_as (da decide); true_ids = identita' vera, None per gli
                  sconosciuti; stepped (da decide)
    RESTITUISCE : dizionario con conteggi e tassi (FAR, FRR, step_up_rate, ...)
    CHIAMATA DA : fusion/tuning.py, scripts/eval_own.py, tests/test_stepup.py
    """
    acc = np.asarray(accepted_as, dtype=object)
    true = np.asarray(true_ids, dtype=object)
    stepped = np.asarray(stepped, dtype=bool)
    known = np.array([t is not None for t in true])
    entered = np.array([a is not None for a in acc])
    as_self = np.array([a is not None and a == t for a, t in zip(acc, true)])
    n_known, n_unknown = int(known.sum()), int((~known).sum())
    false_rejects = int((known & ~as_self).sum())
    swaps = int((known & entered & ~as_self).sum())
    false_accepts = int((~known & entered).sum())
    return {
        "n_genuine": n_known, "n_unknown": n_unknown,
        "false_rejects": false_rejects, "false_accepts": false_accepts, "swaps_accepted": swaps,
        "FRR": false_rejects / n_known if n_known else float("nan"),
        "FAR": false_accepts / n_unknown if n_unknown else float("nan"),
        "step_up_rate": float(stepped.mean()) if stepped.size else float("nan"),
        "step_up_rate_genuine": float(stepped[known].mean()) if n_known else float("nan"),
        "step_up_rate_unknown": float(stepped[~known].mean()) if n_unknown else float("nan"),
    }
