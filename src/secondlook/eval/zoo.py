"""Lo zoo di Doddington e il serraglio di Yager e Dunstone (Step 9, Fase 7).

TEORIA (appunti, cap. 4.2)
    La maggior parte degli errori di un sistema viene da POCHI utenti particolari.
    Per ogni utente k si guardano tre medie delle distanze (piu' bassa = piu' simile):
        genuino       le prove di k contro il template di k
        bersaglio     le prove degli ALTRI contro il template di k   (quanto e' imitabile)
        attaccante    le prove di k contro i template degli ALTRI    (quanto sa imitare)
    Doddington (classi su una media alla volta):
        capra     genuino ALTO     si riconosce male con se stesso: FRR alta
        agnello   bersaglio BASSO  facile da imitare: causa falsi accetti quando e' attaccato
        lupo      attaccante BASSO bravo a imitare: causa falsi accetti quando fa l'impostore
        pecora    nessuna delle tre: l'utente "normale"
    Yager e Dunstone (genuino e impostore INSIEME; impostore = bersaglio e attaccante uniti,
    come negli appunti I_k = {s(j,k)} unito {s(k,j)}):
        camaleonte  vicino a se' e vicino agli altri
        fantasma    lontano da se' e lontano dagli altri
        colomba     vicino a se' e lontano dagli altri   (il migliore)
        verme       lontano da se' e vicino agli altri   (il peggiore)
    "Alto" e "basso" si decidono con i QUARTILI sugli utenti (scelta nostra, da dichiarare):
    alto = nel 25% piu' alto, basso = nel 25% piu' basso.

ESEMPIO (tre utenti, una prova ciascuno, distanze prova -> template)
                 template Anna  Bruno  Carla
    prova Anna        0.30      0.99   0.79
    prova Bruno       0.95      0.55   0.45
    prova Carla       0.85      0.77   0.32
    genuino      Anna 0.30   Bruno 0.55   Carla 0.32
    bersaglio    Anna (0.95 + 0.85) / 2 = 0.90   Bruno (0.99 + 0.77) / 2 = 0.88
                 Carla (0.79 + 0.45) / 2 = 0.62
    attaccante   Anna (0.99 + 0.79) / 2 = 0.89   Bruno (0.95 + 0.45) / 2 = 0.70
                 Carla (0.85 + 0.77) / 2 = 0.81
    -> Bruno capra (0.55) e lupo (0.70), Carla agnello (0.62), Anna pecora.
       Bruno arriva a 0.45 dal template di Carla: il lupo e l'agnello si "trovano".

COSA C'E' IN QUESTO FILE
    UserStats       le tre medie di ogni utente
    user_stats      dalla matrice delle distanze alle tre medie
    doddington      capre, agnelli, lupi, pecore
    yager_dunstone  camaleonti, fantasmi, colombe, vermi

MAPPA DELLE CHIAMATE
    user_stats -> doddington, yager_dunstone
    Chi usa questo file da fuori: scripts/eval_zoo.py, tests/test_zoo.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

QUARTILE = 0.25


def _mean(values: np.ndarray) -> float:
    """Media, oppure nan se non ci sono valori (es. un utente senza nessun impostore)."""
    return float(values.mean()) if values.size else float("nan")


@dataclass
class UserStats:
    """Le medie delle distanze di ogni utente (array allineati a users).

    users      le identita'
    genuine    media delle prove dell'utente contro il suo template
    target     media delle prove degli altri contro il template dell'utente
    attacker   media delle prove dell'utente contro i template degli altri
    impostor   media di tutte le distanze da impostore che coinvolgono l'utente
               (bersaglio e attaccante insieme)
    """

    users: list
    genuine: np.ndarray
    target: np.ndarray
    attacker: np.ndarray
    impostor: np.ndarray


def user_stats(dist, probe_ids, template_ids) -> UserStats:
    """Le tre medie di ogni utente da una matrice di distanze prove x template.

    COME LO CALCOLA IL CODICE
        per ogni utente k (che ha sia prove sia template):
            genuino     media delle celle (prova di k, template di k)
            bersaglio   media delle celle (prova di j != k, template di k)
            attaccante  media delle celle (prova di k, template di j != k)
            impostore   media di tutte le celle di bersaglio e attaccante insieme

    ESEMPIO : vedi il commento in cima al file (Anna, Bruno, Carla)
    INPUT       : dist = matrice (n_prove x n_template); probe_ids, template_ids = identita'
    RESTITUISCE : UserStats
    CHIAMATA DA : scripts/eval_zoo.py, tests/test_zoo.py
    """
    dist = np.asarray(dist, dtype=float)
    p = np.asarray(probe_ids, dtype=object)
    t = np.asarray(template_ids, dtype=object)
    users = [u for u in dict.fromkeys(t.tolist()) if u in set(p.tolist())]
    g, tg, at, imp = [], [], [], []
    for u in users:
        rows, cols = p == u, t == u
        g.append(_mean(dist[np.ix_(rows, cols)]))
        as_target = dist[np.ix_(~rows, cols)]
        as_attacker = dist[np.ix_(rows, ~cols)]
        tg.append(_mean(as_target))
        at.append(_mean(as_attacker))
        imp.append(_mean(np.concatenate([as_target.ravel(), as_attacker.ravel()])))
    return UserStats(users, np.array(g), np.array(tg), np.array(at), np.array(imp))


def doddington(s: UserStats, q: float = QUARTILE) -> dict:
    """Le classi di Doddington: capre, agnelli, lupi e pecore.

    COME LO CALCOLA IL CODICE
        capra    genuino    >= quantile (1 - q) dei genuini     (le distanze genuine piu' alte)
        agnello  bersaglio  <= quantile q dei bersagli          (gli altri gli arrivano vicini)
        lupo     attaccante <= quantile q degli attaccanti      (arriva vicino agli altri)
        pecora   nessuna delle tre (un utente puo' stare in piu' classi)

    ESEMPIO (Anna, Bruno, Carla)
        genuini [0.30, 0.55, 0.32]: quantile 0.75 = 0.435 -> capra: Bruno
        bersagli [0.90, 0.88, 0.62]: quantile 0.25 = 0.75 -> agnello: Carla
        attaccanti [0.89, 0.70, 0.81]: quantile 0.25 = 0.755 -> lupo: Bruno
        pecora: Anna

    RESTITUISCE : {"goats": [...], "lambs": [...], "wolves": [...], "sheep": [...]}
    CHIAMATA DA : scripts/eval_zoo.py, tests/test_zoo.py
    """
    users = np.array(s.users, dtype=object)
    goats = s.genuine >= np.quantile(s.genuine, 1 - q)
    lambs = s.target <= np.quantile(s.target, q)
    wolves = s.attacker <= np.quantile(s.attacker, q)
    sheep = ~(goats | lambs | wolves)
    return {name: users[mask].tolist() for name, mask in
            (("goats", goats), ("lambs", lambs), ("wolves", wolves), ("sheep", sheep))}


def yager_dunstone(s: UserStats, q: float = QUARTILE) -> dict:
    """Le classi di Yager e Dunstone, su genuino e impostore insieme.

    COME LO CALCOLA IL CODICE
        vicino a se'     genuino <= quantile q        lontano da se'    genuino >= quantile 1 - q
        vicino agli altri impostore <= quantile q     lontano dagli altri impostore >= quantile 1 - q
        camaleonte = vicino a se' e vicino agli altri;  fantasma = lontano e lontano;
        colomba = vicino a se' e lontano dagli altri;   verme = lontano da se' e vicino agli altri

    ESEMPIO (Anna, Bruno, Carla; impostore = media di bersaglio e attaccante)
        impostore: Anna 0.895, Bruno 0.79, Carla 0.715
        Anna vicina a se' (0.30 <= 0.31) e lontana dagli altri (0.895 >= 0.8425) -> colomba
        Bruno lontano da se' (0.55 >= 0.435), impostore 0.79 non agli estremi -> nessuna

    RESTITUISCE : {"chameleons": [...], "phantoms": [...], "doves": [...], "worms": [...]}
    CHIAMATA DA : scripts/eval_zoo.py, tests/test_zoo.py
    """
    users = np.array(s.users, dtype=object)
    near_self = s.genuine <= np.quantile(s.genuine, q)
    far_self = s.genuine >= np.quantile(s.genuine, 1 - q)
    near_others = s.impostor <= np.quantile(s.impostor, q)
    far_others = s.impostor >= np.quantile(s.impostor, 1 - q)
    return {name: users[mask].tolist() for name, mask in
            (("chameleons", near_self & near_others), ("phantoms", far_self & far_others),
             ("doves", near_self & far_others), ("worms", far_self & near_others))}
