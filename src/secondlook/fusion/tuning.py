"""Come si scelgono le soglie e il peso della fusione, sul gruppo di TUNING.

TEORIA
    Le soglie non si scelgono guardando il test: si regolano su alcune persone (tuning) e si
    misurano su altre (test). Il criterio e' il FAR: si decide quanti sconosciuti possono
    entrare (qui il 5%) e si prende la soglia piu' permissiva che rispetta quel limite.
    Il FAR vale per il sistema INTERO: chi entra col solo volto toglie posto a chi entra con
    la fusione.

ESEMPIO
    90 sconosciuti di tuning, FAR 5% -> ne possono entrare floor(4.5) = 4
    2 entrano gia' col solo volto -> la fusione ne puo' far entrare al massimo altri 2

COSA C'E' IN QUESTO FILE
    TARGET_FAR            il FAR scelto (0.05)
    W_GRID                i pesi del volto provati nella fusione
    threshold_for_count   soglia che fa passare al massimo k valori
    threshold_at_far      soglia che rispetta un FAR
    tune_policy           soglia della fusione, dato tau
    choose_w              peso del volto nella fusione

MAPPA DELLE CHIAMATE
    choose_w -> tune_policy -> threshold_for_count;  threshold_at_far -> threshold_for_count
    Chi usa questo file da fuori: scripts/eval_own.py, scripts/eval_update.py, tests/test_tuning.py
"""

from __future__ import annotations

import numpy as np

from secondlook.fusion.stepup import StepupPolicy, decide, fused_scores, outcomes

TARGET_FAR = 0.05
W_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)             # pesi del volto provati sul tuning


def threshold_for_count(values: np.ndarray, k: int) -> float:
    """La soglia piu' permissiva t tale che al massimo k valori siano <= t.

    COME LO CALCOLA IL CODICE
        si ordinano i valori; se k >= quanti sono -> +inf (passano tutti);
        se k <= 0 -> appena sotto il minimo (non passa nessuno);
        altrimenti il k-esimo valore, ma se il (k+1)-esimo e' uguale (pareggio) bisogna
        scendere sotto quel valore, altrimenti ne passerebbero k+1

    ESEMPIO
        valori [0.48, 0.51, 0.53, 0.55, 0.60], k = 2  -> t = 0.51 (passano 0.48 e 0.51)
        valori [0.48, 0.51, 0.51, 0.55],       k = 2  -> t = 0.48 (con 0.51 ne passerebbero 3)

    CHIAMATA DA : threshold_at_far, tune_policy, tests/test_tuning.py
    """
    s = np.sort(np.asarray(values, dtype=float))
    if k >= s.size:
        return float("inf")
    if k <= 0:
        return float(np.nextafter(s[0], -np.inf))
    if s[k] > s[k - 1]:
        return float(s[k - 1])
    below = s[s < s[k]]                                   # pareggio: si scende sotto il valore ripetuto
    return float(below[-1]) if below.size else float(np.nextafter(s[0], -np.inf))


def threshold_at_far(unknown_scores: np.ndarray, target: float) -> float:
    """Soglia (accetta se punteggio <= t) che lascia entrare al massimo il target degli sconosciuti.

    ESEMPIO : 120 sconosciuti, target 0.05 -> al massimo floor(6.0) = 6 possono entrare
    CHIAMA      : threshold_for_count
    CHIAMATA DA : scripts/eval_own.py, scripts/eval_update.py, tests/test_tuning.py
    """
    k = int(np.floor(target * len(unknown_scores) + 1e-9))
    return threshold_for_count(unknown_scores, k)


def tune_policy(tau, d1, s_key, rel, unknown, t_face, norm_face, norm_key, w, target) -> StepupPolicy:
    """Sceglie t_fuso sul tuning perche' il FAR totale resti al target, dato tau.

    COME LO CALCOLA IL CODICE
        sconosciuti di tuning SENZA step-up: entrano se d1 <= t_volto -> sono gia' A
        consentiti in tutto: floor(target * n_sconosciuti); restano k = consentiti - A
        t_fuso = la soglia che fa entrare al massimo k sconosciuti tra quelli CON step-up

    ESEMPIO
        120 sconosciuti -> ne possono entrare 6; senza step-up ne entrano gia' 2 col solo
        volto -> t_fuso lascia entrare al massimo 4 di quelli che fanno lo step-up

    CHIAMA      : fused_scores, threshold_for_count
    CHIAMATA DA : choose_w, scripts/eval_own.py (one_split)
    """
    policy = StepupPolicy(tau, t_face, 0.0, w, norm_face, norm_key)
    stepped = rel < tau
    allowed = int(np.floor(target * unknown.sum() + 1e-9))
    already = int((unknown & ~stepped & (d1 <= t_face)).sum())
    fused = fused_scores(d1[unknown & stepped], s_key[unknown & stepped], policy)
    fused = fused[np.isfinite(fused)]                     # volto non trovato: rifiutato comunque
    policy.t_fused = threshold_for_count(fused, allowed - already) if fused.size else float("inf")
    return policy


def choose_w(d1, s_key, unknown, true, cand, t_face, norm_face, norm_key, target, grid=W_GRID) -> float:
    """Il peso del volto nella fusione, scelto sul TUNING.

    COME LO CALCOLA IL CODICE
        per ogni w della griglia: sistema "sempre entrambi" sul tuning, t_fuso scelto a
        FAR = target (tune_policy), poi la FRR sul tuning; si tiene il w con la FRR piu'
        bassa (a pari FRR il primo, cioe' il keystroke piu' pesante).
        Con un keystroke debole (pochi campioni di registrazione) di solito conviene dare
        piu' peso al volto.

    ESEMPIO : FRR sul tuning  w 0.3: 12%  w 0.5: 9%  w 0.7: 7%  w 0.9: 8%  ->  w = 0.7
    CHIAMA      : tune_policy, fusion.stepup.decide, fusion.stepup.outcomes
    CHIAMATA DA : scripts/eval_own.py (one_split)
    """
    rel = np.full(len(d1), -np.inf)                        # sempre step-up
    best = (np.inf, grid[0])
    for w in grid:
        pol = tune_policy(np.inf, d1, s_key, rel, unknown, t_face, norm_face, norm_key, w, target)
        acc, stepped = decide(cand, d1, rel, s_key, pol)
        frr = outcomes(acc, true, stepped)["FRR"]
        if frr < best[0]:
            best = (frr, w)
    return float(best[1])
