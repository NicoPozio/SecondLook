"""Aggiornamento del template del keystroke, sessione dopo sessione, sul CMU (Fase 7).

DOMANDA
    Aggiornare il template con i login accettati abbassa l'FRR nel tempo? E quanto
    rischia di far entrare un impostore nel template (contaminazione)? Le politiche:
        never     mai (riferimento: si vede la deriva)
        naive     a ogni login accettato
        cautious  solo se il login era "sicuro": distanza sotto una soglia piu' severa
        anchor    come cautious, e in piu' la ripetizione deve essere accettabile anche dal
                  template ORIGINALE (distanza dal template di registrazione <= t_acc)
    piu' un riferimento IMPOSSIBILE nella realta':
        oracle    a ogni login accettato e GENUINO (sa chi ha digitato davvero): misura
                  quanto cambia il sistema per la sola deriva, senza contaminazione.
                  La differenza tra naive e oracle e' l'effetto dell'attaccante.
    e due varianti con RITARATURA (suffisso _recal): all'inizio di ogni sessione t_acc e
    t_conf si ricalcolano contro i template ATTUALI, con lo stesso insieme fisso di impostori
    di riferimento usato alla registrazione (ripetizioni 1-5 della sessione 1 delle altre
    persone). L'ancora usa sempre la t_acc iniziale.

PERCHE' IL CMU
    Ogni persona ha 8 sessioni registrate in giorni diversi: il tempo che passa e' VERO,
    quindi la deriva del modo di scrivere e' reale (a differenza delle foto di LFW, che
    non hanno una data).

COME FUNZIONA LA SIMULAZIONE (per ogni seme)
    1. registrazione: template di ogni persona = ripetizioni 1-20 della sessione 1
       (finestra mobile da 20, fusion/update.KeystrokeWindow: si aggiorna la media,
       la variabilita' resta quella della registrazione; con --update-scale si
       ricalcola anche lei, per vedere perche' non conviene)
    2. soglie FISSE, decise alla registrazione e mai piu' cambiate:
         accetto  se distanza <= t_acc   con t_acc  al FAR 5% sugli impostori della sessione 1
         "sicuro" se distanza <= t_conf  con t_conf al FAR 1% (piu' severa)
       impostori della sessione 1 = ripetizioni 1-5 di ogni altra persona contro il template
    3. ogni persona ha UN attaccante fisso (un'altra persona a caso) che ci riprova a ogni
       giro: e' il caso peggiore per la contaminazione, perche' spinge sempre nella stessa
       direzione
    4. giri = sessioni 1-8. In ogni giro, per ogni persona, in ordine casuale:
         20 login genuini  = ripetizioni 21-40 (sessione 1) o 1-20 (sessioni 2-8)
         10 tentativi      = ripetizioni 41-50 della stessa sessione dell'attaccante
       ogni tentativo: distanza dal template ATTUALE -> accetto? sicuro? -> should_update
    5. alla fine di ogni giro: FRR, FAR, contaminazione (quota della finestra fatta di
       campioni dell'attaccante) e deriva (spostamento dal template iniziale)
    Le tre politiche vedono gli STESSI tentativi nello stesso ordine.

Uso (dalla cartella SecondLook):
    uv run python scripts/eval_update.py
    uv run python scripts/eval_update.py --update-scale     (variante: scala ricalcolata)
Risultati in data/lfw/results_update_keystroke[_scale].json (media e dev. standard su 5 semi).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from secondlook.eval.datasets import CMU_FILE, cmu_keystroke
from secondlook.fusion.tuning import threshold_at_far
from secondlook.fusion.update import POLICIES, WINDOW, KeystrokeWindow, should_update
from secondlook.keystroke.matcher import scores

N_GENUINE = 20          # login genuini per persona per giro
N_ATTACK = 10           # tentativi dell'attaccante per persona per giro
N_IMP_THRESH = 5        # ripetizioni di ogni altra persona per fissare le soglie
FAR_ACCEPT = 0.05
FAR_CONFIDENT = 0.01
METRICS = ("FRR", "FAR", "contamination", "drift")
RUNS = POLICIES + ("oracle", "naive_recal", "anchor_recal")


def reps(cmu, person: str, session: int, first: int, last: int) -> np.ndarray:
    """Le ripetizioni first..last (contando da 1) di una persona in una sessione."""
    m = (cmu.subject == person) & (cmu.session == session) & (cmu.rep >= first) & (cmu.rep <= last)
    return cmu.X[m]


def thresholds(cmu, people: list[str], windows: dict | None = None) -> tuple[float, float]:
    """Soglie fisse t_acc (FAR 5%) e t_conf (FAR 1%) dagli impostori della sessione 1.

    COME LO CALCOLA IL CODICE
        per ogni persona: template (iniziale, o quello attuale se si passano le finestre);
        distanze delle ripetizioni 1-5 (sessione 1) di tutte le altre persone; tutte le
        distanze in un unico mucchio; threshold_at_far.
    """
    imp = []
    for p in people:
        t = windows[p].template if windows else KeystrokeWindow(reps(cmu, p, 1, 1, WINDOW)).template
        others = np.vstack([reps(cmu, q, 1, 1, N_IMP_THRESH) for q in people if q != p])
        imp.append(scores(others, t))
    imp = np.concatenate(imp)
    return threshold_at_far(imp, FAR_ACCEPT), threshold_at_far(imp, FAR_CONFIDENT)


def simulate(cmu, seed: int, update_scale: bool = False) -> dict:
    """Una simulazione completa (tutte le politiche) con un seme.

    RESTITUISCE : {"thresholds": {...}, politica: {metrica: [valore per sessione]}}
    """
    rng = np.random.default_rng(seed)
    people = list(dict.fromkeys(cmu.subject.tolist()))
    sessions = sorted(set(cmu.session.tolist()))
    t_acc, t_conf = thresholds(cmu, people)
    attacker = {}
    for p in people:
        attacker[p] = rng.choice([q for q in people if q != p])

    # gli stessi tentativi, nello stesso ordine, per tutte le politiche
    plan = {}
    for s in sessions:
        for p in people:
            gen = reps(cmu, p, s, 21, 40) if s == 1 else reps(cmu, p, s, 1, N_GENUINE)
            att = reps(cmu, attacker[p], s, 41, 40 + N_ATTACK)
            x = np.vstack([gen, att])
            is_imp = np.r_[np.zeros(len(gen), bool), np.ones(len(att), bool)]
            order = rng.permutation(len(x))
            plan[s, p] = (x[order], is_imp[order])

    out = {"thresholds": {"accept": t_acc, "confident": t_conf}}
    for policy in RUNS:
        windows = {p: KeystrokeWindow(reps(cmu, p, 1, 1, WINDOW), update_scale=update_scale) for p in people}
        curves = {m: [] for m in METRICS}
        rule = policy.removesuffix("_recal")
        acc_t, conf_t = t_acc, t_conf
        for s in sessions:
            if policy.endswith("_recal") and s > 1:
                acc_t, conf_t = thresholds(cmu, people, windows)
            g_tot = g_rej = a_tot = a_acc = 0
            for p in people:
                w = windows[p]
                for x, imp in zip(*plan[s, p]):
                    d = w.score(x)
                    accepted = d <= acc_t
                    if imp:
                        a_tot += 1
                        a_acc += accepted
                    else:
                        g_tot += 1
                        g_rej += not accepted
                    if rule == "oracle":
                        update = accepted and not imp
                    else:
                        update = should_update(rule, accepted, d <= conf_t,
                                               anchored=w.score_initial(x) <= t_acc)
                    if update:
                        w.add(x, is_impostor=imp)
            curves["FRR"].append(g_rej / g_tot)
            curves["FAR"].append(a_acc / a_tot)
            curves["contamination"].append(float(np.mean([windows[p].contamination() for p in people])))
            curves["drift"].append(float(np.mean([windows[p].drift() for p in people])))
        out[policy] = curves
    return out


def average(runs: list[dict]) -> dict:
    """Media e deviazione standard sui semi, sessione per sessione."""
    mean = {}
    for policy in RUNS:
        mean[policy] = {}
        for m in METRICS:
            a = np.array([r[policy][m] for r in runs])
            mean[policy][m] = a.mean(axis=0).tolist()
            mean[policy][m + "_sd"] = a.std(axis=0).tolist()
    return mean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cmu", default="data/keystroke/cmu/" + CMU_FILE)
    parser.add_argument("--out", default=None, help="default data/lfw/results_update_keystroke[_scale].json")
    parser.add_argument("--update-scale", action="store_true", help="ricalcola anche la variabilita'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    cmu = cmu_keystroke(Path(args.cmu))
    runs = []
    for seed in args.seeds:
        runs.append(simulate(cmu, seed, args.update_scale))
        print(f"seme {seed} fatto")
    mean = average(runs)
    th = runs[0]["thresholds"]
    sessions = sorted(set(cmu.session.tolist()))

    print(f"\nsoglie fisse: accetto se distanza <= {th['accept']:.1f} (FAR 5%), "
          f"'sicuro' se <= {th['confident']:.1f} (FAR 1%)")
    names = {"never": "mai", "naive": "ingenua", "cautious": "prudente", "anchor": "ancora",
             "oracle": "oracolo", "naive_recal": "ingenua+rit", "anchor_recal": "ancora+rit"}
    for m, label in (("FRR", "FRR (genuini rifiutati)"), ("FAR", "FAR (attaccante accettato)"),
                     ("contamination", "contaminazione (finestra dell'attaccante)"),
                     ("drift", "deriva del template")):
        print(f"\n{label}, sessione per sessione (media su {len(runs)} semi)")
        print("  " + " " * 11 + "".join(f"{s:>7d}" for s in sessions))
        for policy in RUNS:
            vals = mean[policy][m]
            fmt = (lambda v: f"{v:7.2f}") if m == "drift" else (lambda v: f"{v:7.1%}")
            print(f"  {names[policy]:11s}" + "".join(fmt(v) for v in vals))

    out = Path(args.out or f"data/lfw/results_update_keystroke{'_scale' if args.update_scale else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"settings": {"window": WINDOW, "n_genuine": N_GENUINE, "n_attack": N_ATTACK,
                                            "far_accept": FAR_ACCEPT, "far_confident": FAR_CONFIDENT,
                                            "update_scale": args.update_scale,
                                            "seeds": args.seeds, "sessions": sessions},
                               "mean": mean, "per_seed": runs}, indent=2))
    print(f"\nsalvato {out}")


if __name__ == "__main__":
    main()
