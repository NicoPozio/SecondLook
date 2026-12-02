"""Zoo di Doddington per volto e keystroke, e chi fa scattare lo step-up (Fase 7).

Domanda della pipeline: chi fa scattare lo step-up sono per caso capre e agnelli?

Cosa fa (dati PROVVISORI, gli stessi della Fase 6b):
  1. VOLTO: i 40 registrati del dataset provvisorio (eval/simulated.py, seme 0). Ogni
     tentativo di login di un registrato contro i 40 template (distanza coseno ArcFace):
     tre medie per utente (genuino, bersaglio, attaccante) e classi di Doddington e di
     Yager-Dunstone (eval/zoo.py). Le foto di login sono quelle degradate di --degrade
     (default 10): con le foto originali ArcFace non sbaglia e lo step-up non scatta mai.
  2. KEYSTROKE: le 51 persone del benchmark CMU, template dalle prime 20 ripetizioni della
     sessione 1 (come la nostra app), prove dalle sessioni 2-8; distanza di Manhattan scalata.
  3. STEP-UP: per ogni registrato, quante volte gli scatta lo step-up quando il trigger e'
     l'SRR (relative distance) con la soglia che lo fa scattare nel --rate dei login (30%),
     e quante volte non riesce a entrare come se stesso con il solo volto. Media per classe.
  4. AGNELLI DAL LATO DEGLI IMPOSTORI: un agnello e' pericoloso quando uno SCONOSCIUTO viene
     scambiato per lui. Per gli sconosciuti si guarda se il candidato e' un agnello o no:
     quanti sono, quanto spesso scatta lo step-up, quanti entrerebbero con il solo volto
     (soglia del volto a FAR 5%).
Con 40 utenti le classi sono piccole (circa 10 utenti per quartile): sono indicazioni.

Uso (dalla cartella SecondLook; servono le cache di eval_stepup.py):
    uv run python scripts/eval_zoo.py
    uv run python scripts/eval_zoo.py --degrade 12
Risultati in data/lfw/results_zoo.json
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from eval_lfw import distance_matrix
from eval_stepup import login_features, stage_one, threshold_at_far
from secondlook.eval.datasets import CMU_FILE, cmu_keystroke, lfw_manifest
from secondlook.eval.matrices import EmbeddingCache
from secondlook.eval.simulated import KEY_ENROLL, lfw_cmu_logins
from secondlook.eval.zoo import doddington, user_stats, yager_dunstone
from secondlook.keystroke.matcher import make_template, scores

NAMES = {"goats": "capre", "lambs": "agnelli", "wolves": "lupi", "sheep": "pecore",
         "chameleons": "camaleonti", "phantoms": "fantasmi", "doves": "colombe", "worms": "vermi"}


def keystroke_zoo(cmu, n_enroll: int = KEY_ENROLL):
    """Zoo del keystroke sul CMU: template dalla sessione 1, prove dalle sessioni 2-8.

    COME LO CALCOLA IL CODICE
        per ogni persona: template = prime n_enroll ripetizioni della sessione 1;
        matrice (tutte le prove delle sessioni >= 2) x (51 template) con la Manhattan scalata;
        poi user_stats, doddington, yager_dunstone

    RESTITUISCE : (UserStats, classi di Doddington, classi di Yager-Dunstone)
    CHIAMA      : keystroke.matcher.make_template/scores, eval.zoo
    CHIAMATA DA : main
    """
    people = list(dict.fromkeys(cmu.subject.tolist()))
    templates = []
    for p in people:
        idx = np.flatnonzero((cmu.subject == p) & (cmu.session == 1))[:n_enroll]
        templates.append(make_template(cmu.X[idx]))
    probes = cmu.session >= 2
    dist = np.column_stack([scores(cmu.X[probes], t) for t in templates])
    s = user_stats(dist, cmu.subject[probes], people)
    return s, doddington(s), yager_dunstone(s)


def main() -> None:
    """Zoo del volto e del keystroke, e step-up per classe; stampa e salva il JSON.

    CHIAMATA DA : riga di comando
    """
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/lfw")
    parser.add_argument("--cmu", default="data/keystroke/cmu/" + CMU_FILE)
    parser.add_argument("--degrade", type=int, default=10)
    parser.add_argument("--rate", type=float, default=0.30, help="quota di login con step-up")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    root = Path(args.root)

    # --- 1. zoo del volto ---------------------------------------------------
    cmu = cmu_keystroke(args.cmu)
    caches = {m: EmbeddingCache(root / f"embeddings_{m}_center.npz") for m in ("arcface", "lbp")}
    rows = [r for r in lfw_manifest(root) if all(r["sample_id"] in c.vectors for c in caches.values())]
    ds = lfw_cmu_logins(rows, cmu, seed=args.seed)
    feats = login_features(ds, root, args.degrade, {r["sample_id"]: r for r in rows})
    gallery = caches["arcface"].get(ds.gallery_faces)
    reg = np.array([a.true_id is not None for a in ds.attempts])
    found = ~np.isnan(feats["arcface"]).any(axis=1)
    use = reg & found                                     # tentativi dei registrati con un volto trovato
    dist = distance_matrix(feats["arcface"][use], gallery, "arcface")
    true = np.array([a.true_id for a in ds.attempts], dtype=object)
    face = user_stats(dist, true[use], ds.gallery_ids)
    face_d, face_y = doddington(face), yager_dunstone(face)

    # --- 2. zoo del keystroke -----------------------------------------------
    key, key_d, key_y = keystroke_zoo(cmu)

    # --- 3. chi fa scattare lo step-up --------------------------------------
    s1 = stage_one(ds, gallery, feats["arcface"], feats["quality"], feats["magface"], "arcface")
    rel = s1["reliability"]["relative"]
    tau = np.quantile(rel[np.isfinite(rel)], args.rate)
    stepped = rel < tau
    unknown = ~reg
    t_face = threshold_at_far(s1["d1"][unknown], 0.05)
    in_as_self = np.array([c is not None and c == t and d <= t_face
                           for c, t, d in zip(s1["candidate"], true, s1["d1"])])
    per_user = {u: {"step_up": float(stepped[true == u].mean()),
                    "face_only_rejected": float(1 - in_as_self[true == u].mean()),
                    "attempts": int((true == u).sum())} for u in ds.gallery_ids}
    by_class = {}
    for name, members in {**face_d, **face_y}.items():
        by_class[name] = {"users": len(members),
                          "step_up": float(np.mean([per_user[u]["step_up"] for u in members])) if members else None,
                          "face_only_rejected": float(np.mean([per_user[u]["face_only_rejected"] for u in members]))
                          if members else None}

    # --- 4. sconosciuti scambiati per un agnello -------------------------------
    lamb_cand = np.array([c in face_d["lambs"] for c in s1["candidate"]])
    strangers = {}
    for name, m in (("lamb", unknown & lamb_cand), ("other", unknown & ~lamb_cand)):
        strangers[name] = {"attempts": int(m.sum()),
                           "step_up": float(stepped[m].mean()) if m.any() else None,
                           "face_only_would_enter": float((s1["d1"][m] <= t_face).mean()) if m.any() else None}

    # --- stampa --------------------------------------------------------------
    print(f"VOLTO (ArcFace, 40 registrati, login a risoluzione 1/{args.degrade})")
    for k, v in {**face_d, **face_y}.items():
        print(f"  {NAMES[k]:11s} {len(v):2d}  {', '.join(v[:6])}{' ...' if len(v) > 6 else ''}")
    print(f"\nKEYSTROKE (CMU, 51 persone, template da {KEY_ENROLL} ripetizioni)")
    for k, v in {**key_d, **key_y}.items():
        print(f"  {NAMES[k]:11s} {len(v):2d}  {', '.join(v[:8])}{' ...' if len(v) > 8 else ''}")
    print(f"\nSTEP-UP con l'SRR (scatta nel {args.rate:.0%} dei login), per classe del volto:")
    print(f"  {'classe':10s} {'utenti':>6s} {'step-up':>9s} {'rifiutati col solo volto':>26s}")
    for name, c in by_class.items():
        if name == "chameleons":
            print(f"  {'-' * 52}  (Yager-Dunstone)")
        if c["users"]:
            print(f"  {NAMES[name]:10s} {c['users']:6d} {c['step_up']:9.1%} {c['face_only_rejected']:26.1%}")
    print("\nSCONOSCIUTI, per il candidato su cui finiscono:")
    for name, label in (("lamb", "un agnello"), ("other", "un non agnello")):
        c = strangers[name]
        print(f"  candidato {label:15s} {c['attempts']:4d} sconosciuti  step-up {c['step_up']:6.1%}  "
              f"entrerebbero col solo volto {c['face_only_would_enter']:6.1%}")
    out = root / "results_zoo.json"
    out.write_text(json.dumps({
        "settings": {"degrade": args.degrade, "rate": args.rate, "seed": args.seed, "tau": float(tau)},
        "face": {"doddington": face_d, "yager_dunstone": face_y,
                 "stats": {u: [float(a), float(b), float(c)] for u, a, b, c in
                           zip(face.users, face.genuine, face.target, face.attacker)}},
        "keystroke": {"doddington": key_d, "yager_dunstone": key_y,
                      "stats": {u: [float(a), float(b), float(c)] for u, a, b, c in
                                zip(key.users, key.genuine, key.target, key.attacker)}},
        "step_up_by_face_class": by_class, "strangers_by_candidate": strangers,
        "per_user": per_user}, indent=2))
    print(f"\nsalvato {out}")


if __name__ == "__main__":
    main()
