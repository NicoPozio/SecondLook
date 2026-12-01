"""Collaudo del matcher del keystroke sul benchmark CMU (Fase 6a).

Domanda: il nostro matcher (keystroke/matcher.py) e' scritto giusto?
Si rifa' l'esperimento di Killourhy e Maxion (DSN 2009) con gli stessi dati e le
stesse regole, e si confrontano i nostri EER con quelli pubblicati.

Protocollo dell'articolo (per ognuna delle 51 persone, a turno "utente vero"):
    registrazione   template dalle sue PRIME 200 ripetizioni
    login genuini   le sue altre 200 ripetizioni
    impostori       le prime 5 ripetizioni di ciascuna delle altre 50 persone (250 prove)
    -> EER di quella persona (soglia dove FAR = FRR); poi media e deviazione
       standard dei 51 EER.

Tre metodi, perche' l'articolo da' i numeri di tutti e tre:
    scaled     Manhattan scalata: somma |x - mu| / a      (il nostro matcher)   EER 0.096 (0.069)
    manhattan  Manhattan semplice: somma |x - mu|          (controllo)           EER 0.153 (0.092)
    euclidean  Euclidea: radice della somma (x - mu)^2     (controllo)           EER 0.171 (0.095)
I due controlli non usano la variabilita': se tornano, il PROTOCOLLO e' giusto;
se torna anche la Manhattan scalata, e' giusta anche la SCALATURA.

Uso (dalla cartella SecondLook, serve data/keystroke/cmu/DSL-StrongPasswordData.csv):
    uv run python scripts/eval_keystroke.py
Risultati in data/keystroke/results_keystroke_cmu.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from secondlook.eval.datasets import CMU_FILE, KeystrokeSet, cmu_keystroke
from secondlook.eval.metrics import eer
from secondlook.keystroke.matcher import make_template, scores

# EER pubblicati nell'articolo: media (deviazione standard) sui 51 soggetti
PUBLISHED = {"scaled": (0.096, 0.069), "manhattan": (0.153, 0.092), "euclidean": (0.171, 0.095)}
METHODS = ("scaled", "manhattan", "euclidean")
N_TRAIN = 200       # ripetizioni di registrazione per persona
N_IMPOSTOR = 5      # ripetizioni prese da ogni impostore


def distances(probes: np.ndarray, enroll: np.ndarray, method: str) -> np.ndarray:
    """Distanza di ogni prova dalle ripetizioni di registrazione, con uno dei tre metodi.

    COME LO CALCOLA IL CODICE
        scaled     template = make_template(enroll); scores(probes, template)
        manhattan  mu = media di enroll; somma |x - mu|
        euclidean  mu = media di enroll; radice della somma (x - mu)^2

    ESEMPIO (2 tempi)
        enroll [[100, 50], [110, 70]] -> mu = (105, 60), a = (5, 10)
        prova (115, 40):  scaled    = 10/5 + 20/10      = 2 + 2 = 4
                          manhattan = 10 + 20           = 30
                          euclidean = radice(100 + 400) = 22.4

    INPUT       : probes (n_prove, n_tempi), enroll (n_ripetizioni, n_tempi), in ms
    RESTITUISCE : array di n_prove distanze (piu' bassa = piu' simile)
    CHIAMA      : keystroke.matcher.make_template, keystroke.matcher.scores
    CHIAMATA DA : subject_scores, tests/test_eval_keystroke.py
    """
    if method == "scaled":
        return scores(probes, make_template(enroll))
    diff = probes - enroll.mean(axis=0)
    if method == "manhattan":
        return np.abs(diff).sum(axis=1)
    if method == "euclidean":
        return np.sqrt((diff ** 2).sum(axis=1))
    raise ValueError(f"metodo sconosciuto: {method!r} (usa {METHODS})")


def subject_scores(data: KeystrokeSet, subject: str, method: str,
                   n_train: int = N_TRAIN, n_impostor: int = N_IMPOSTOR):
    """Distanze genuine e da impostore per una persona, con il protocollo dell'articolo.

    COME LO CALCOLA IL CODICE
        righe della persona, nell'ordine del file (sessione 1, 2, ...):
            prime n_train -> registrazione;  le altre -> login genuini
        per ogni altra persona: le sue prime n_impostor righe -> impostori

    ESEMPIO (mini dataset del test: 3 persone x 4 ripetizioni, n_train 2, n_impostor 1)
        persona A: righe 1-2 registrazione, righe 3-4 genuine
        impostori: la prima riga di B e la prima di C  -> 2 genuine, 2 impostori

    INPUT       : data = KeystrokeSet; subject = l'utente vero; method = come in distances
    RESTITUISCE : (genuine, impostor), due array di distanze
    CHIAMA      : distances
    CHIAMATA DA : evaluate, tests/test_eval_keystroke.py
    """
    own = data.X[data.subject == subject]
    enroll, genuine = own[:n_train], own[n_train:]
    others = [s for s in dict.fromkeys(data.subject) if s != subject]       # ordine del file
    impostor = np.vstack([data.X[data.subject == s][:n_impostor] for s in others])
    return distances(genuine, enroll, method), distances(impostor, enroll, method)


def evaluate(data: KeystrokeSet, method: str, n_train: int = N_TRAIN, n_impostor: int = N_IMPOSTOR) -> dict:
    """EER di ogni persona e loro media e deviazione standard, per un metodo.

    COME LO CALCOLA IL CODICE
        per ogni persona: subject_scores -> eer (eval/metrics.py, la stessa funzione
        usata per il volto) -> un EER; poi media e deviazione standard dei 51 EER

    RESTITUISCE : {"eer_mean", "eer_sd", "per_subject": {persona: eer}}
    CHIAMA      : subject_scores, eval.metrics.eer
    CHIAMATA DA : main, tests/test_eval_keystroke.py
    """
    per_subject = {}
    for s in dict.fromkeys(data.subject):
        genuine, impostor = subject_scores(data, s, method, n_train, n_impostor)
        per_subject[str(s)] = eer(genuine, impostor)[0]
    rates = np.array(list(per_subject.values()))
    # deviazione standard "campionaria" (divide per n - 1), come la funzione sd di R usata dagli autori
    return {"eer_mean": float(rates.mean()), "eer_sd": float(rates.std(ddof=1)), "per_subject": per_subject}


def main() -> None:
    """Rifa' l'esperimento dell'articolo con i tre metodi e confronta gli EER.

    CHIAMATA DA : riga di comando
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/keystroke")
    args = parser.parse_args()
    root = Path(args.root)

    data = cmu_keystroke(root / "cmu" / CMU_FILE)
    n_subjects = len(set(data.subject))
    print(f"benchmark CMU: {n_subjects} persone, {data.X.shape[0]} ripetizioni, {data.X.shape[1]} tempi")
    print(f"protocollo: template da {N_TRAIN} ripetizioni, {data.X.shape[0] // n_subjects - N_TRAIN} login genuini, "
          f"{N_IMPOSTOR} x {n_subjects - 1} = {N_IMPOSTOR * (n_subjects - 1)} impostori per persona\n")

    results = {}
    print(f"{'metodo':22s} {'EER nostro':>18s} {'EER articolo':>18s}")
    names = {"scaled": "Manhattan scalata", "manhattan": "Manhattan semplice", "euclidean": "Euclidea"}
    for m in METHODS:
        r = evaluate(data, m)
        results[m] = {**r, "published_mean": PUBLISHED[m][0], "published_sd": PUBLISHED[m][1]}
        print(f"{names[m]:22s} {r['eer_mean']:10.3f} ({r['eer_sd']:.3f}) "
              f"{PUBLISHED[m][0]:10.3f} ({PUBLISHED[m][1]:.3f})")

    best = results["scaled"]["per_subject"]
    order = sorted(best, key=best.get)
    print(f"\nManhattan scalata, persona per persona: la piu' facile {order[0]} (EER {best[order[0]]:.3f}), "
          f"la piu' difficile {order[-1]} (EER {best[order[-1]]:.3f})")
    out = root / "results_keystroke_cmu.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"risultati salvati in {out}")


if __name__ == "__main__":
    main()
