"""Simulazione del login completo con step-up (Fase 6b, Domanda 2).

Domanda: se lo step-up e' guidato da uno stimatore di affidabilita', quanti secondi
controlli (keystroke) si risparmiano rispetto a chiederlo sempre, a parita' di FAR?

Dati PROVVISORI (eval/simulated.py): 40 utenti registrati presi da LFW, ognuno con il
keystroke di una persona del benchmark CMU, piu' 240 sconosciuti di LFW che digitano col
ritmo delle persone CMU rimaste libere. Servono a sviluppare il codice: i risultati del
progetto verranno dalla nostra raccolta.

Cosa fa, per il volto ArcFace e per LBP (il "volto debole"):
  1. stadio 1: distanze dai 40 template -> candidato, d1, affidabilita' con ogni stimatore
     della Fase 5 (relative, density, margine, soglia, Weibull, SP, SI, SY, MagFace)
  2. S_key = distanza del keystroke digitato dal template DEL CANDIDATO
  3. normalizzazioni (min-max di base) stimate sui tentativi di TUNING
  4. peso del volto w scelto sul TUNING (choose_w) e soglie scelte sul TUNING a parita' di FAR (5%):
       t_volto: il solo volto lascia entrare il 5% degli sconosciuti
       per ogni stimatore e ogni quota di step-up (0%, 5%, ..., 100%): tau e' la soglia
       di affidabilita' che manda allo step-up quella quota; t_fuso e' scelta in modo
       che il totale degli sconosciuti che entrano resti al 5%
  5. sul TEST: FRR, FAR, scambi accettati, quota di step-up (fusion/stepup.outcomes)
Riferimenti: "solo volto" (mai step-up) e "sempre entrambi" (sempre step-up).

Foto di login degradate (--degrade 8, 10 o 12): con foto buone ArcFace non sbaglia quasi
mai su 40 persone e lo step-up non ha niente da salvare. Con --degrade F le foto di LOGIN
(non i template) hanno la risoluzione ridotta di F volte (eval/simulated.degrade). La prima
volta per ogni F si calcolano embedding, qualita' e MagFace delle foto degradate (circa 10
minuti) e si salvano in data/lfw/logins_degraded_<F>.npz. Un volto non trovato = login fallito.

Uso (dalla cartella SecondLook):
    uv run python scripts/eval_stepup.py                     (5 semi, foto originali)
    uv run python scripts/eval_stepup.py --degrade 10        (5 semi, login a risoluzione 1/10)
    uv run python scripts/eval_stepup.py --seeds 0           (un seme solo, piu' veloce)
    uv run python scripts/eval_stepup.py --norm zscore      (oppure tanh)
Tutto si ripete con 5 semi (5 scelte casuali diverse di persone LFW e CMU): le differenze
tra stimatori di un login o due non sono affidabili, la media con la sua deviazione standard si'.
Risultati (media e singoli semi) in data/lfw/results_stepup_<metodo>[_degrade<F>].json; il grafico con
    uv run python experiments/plot_stepup.py
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from eval_lfw import distance_matrix                      # stessa cartella: coseno o chi-quadro
from eval_srr import QUALITY, criteria_scores
from secondlook.eval.datasets import CMU_FILE, cmu_keystroke, lfw_manifest
from secondlook.eval.matrices import EmbeddingCache
from secondlook.eval.simulated import PARTS, LoginDataset, degrade, lfw_cmu_logins, login_vector, summary
from secondlook.face.quality import pitch_norm, score_pose
from secondlook.fusion.normalize import fit
from secondlook.fusion.stepup import StepupPolicy, decide, fused_scores, outcomes
from secondlook.keystroke.matcher import score

TARGET_FAR = 0.05
RATES = np.round(np.linspace(0, 1, 21), 2)               # quote di step-up provate sul tuning
ESTIMATORS = ("relative", "density", "margin", "threshold", "weibull", "sp", "si", "sy", "magface")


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

    CHIAMATA DA : threshold_at_far, tune_policy, tests/test_eval_stepup.py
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
    CHIAMATA DA : tune_policy, tests/test_eval_stepup.py
    """
    k = int(np.floor(target * len(unknown_scores) + 1e-9))
    return threshold_for_count(unknown_scores, k)


def login_features(ds: LoginDataset, root: Path, factor: int, rows_by_id: dict) -> dict:
    """Embedding (ArcFace, LBP), qualita' e MagFace delle foto di login.

    COME LO CALCOLA IL CODICE
        factor 1: dalle cache gia' calcolate su tutto LFW (Fasi 2 e 5)
        factor > 1: ogni foto di login viene degradata (degrade) e passata a login_vector,
                    un solo rilevamento per foto; i risultati vanno in cache in
                    data/lfw/logins_degraded_<factor>.npz (salvata ogni 50 foto, si riprende)
        Le righe di un volto non trovato sono nan.

    RESTITUISCE : {"arcface": (n, 512), "lbp": (n, 2891), "quality": (n, 5), "magface": (n,)}
    CHIAMA      : eval.simulated.degrade, eval.simulated.login_vector
    CHIAMATA DA : main
    """
    faces = [a.face for a in ds.attempts]
    if factor <= 1:
        return {"arcface": EmbeddingCache(root / "embeddings_arcface_center.npz").get(faces),
                "lbp": EmbeddingCache(root / "embeddings_lbp_center.npz").get(faces),
                "quality": EmbeddingCache(root / "quality_center.npz").get(faces),
                "magface": EmbeddingCache(root / "magface_center.npz").get(faces)[:, 0].astype(float)}
    import cv2

    cache = EmbeddingCache(root / f"logins_degraded_{factor}.npz")
    todo = [f for f in dict.fromkeys(faces) if f not in cache.vectors]
    if todo:
        from secondlook.face import FaceEmbedder
        from secondlook.face.magface import MagFace

        print(f"foto di login degradate di un fattore {factor}: {len(todo)} da calcolare", flush=True)
        embedder, magface = FaceEmbedder(landmarks=True), MagFace()
        for n, f in enumerate(todo, start=1):
            img = degrade(cv2.imread(rows_by_id[f]["path"]), factor)
            cache.vectors[f] = login_vector(img, embedder, magface)
            if n % 50 == 0 or n == len(todo):
                cache.save()
    v = np.stack([cache.vectors[f] for f in faces]).astype(float)
    return {name: (v[:, a:b] if name != "magface" else v[:, a]) for name, (a, b) in PARTS.items()}


def stage_one(ds: LoginDataset, gallery: np.ndarray, probes: np.ndarray, quality: np.ndarray,
              magface: np.ndarray, method: str) -> dict:
    """Stadio 1 per ogni tentativo: candidato, d1 e affidabilita' con ogni stimatore.

    COME LO CALCOLA IL CODICE
        distanze (n_tentativi x 40) con la stessa funzione di eval_lfw (coseno o chi-quadro);
        candidato = colonna della distanza minima; criteri sulle distanze con
        eval_srr.criteria_scores; SP con r0 = mediana sul tuning (come in eval_srr), SI, SY
        e la lunghezza MagFace. Piu' alto = piu' affidabile.
        Volto non trovato (riga nan): nessun candidato, d1 = infinito, affidabilita' -infinito
        -> il login viene rifiutato in ogni caso.

    INPUT       : gallery = vettori dei 40 template; probes = vettori dei tentativi;
                  quality = (n, 5) [roll, yaw, r, SI, SY]; magface = (n,)
    RESTITUISCE : {"candidate", "d1", "found", "reliability": {stimatore: array}}
    CHIAMA      : distance_matrix, criteria_scores, pitch_norm, score_pose
    CHIAMATA DA : simulate
    """
    n = len(ds.attempts)
    found = ~np.isnan(probes).any(axis=1)
    ids = np.array(ds.gallery_ids, dtype=object)
    candidate = np.full(n, None, dtype=object)
    d1 = np.full(n, np.inf)
    rel = {k: np.full(n, -np.inf) for k in ESTIMATORS}
    dist = distance_matrix(probes[found], gallery, method)
    best = dist.argmin(axis=1)
    candidate[found], d1[found] = ids[best], dist[np.arange(len(best)), best]
    for k, v in criteria_scores(dist, list(ds.gallery_ids)).items():
        rel[k][found] = v
    tuning = np.array([a.split == "tuning" for a in ds.attempts])
    q = quality
    r0 = float(np.nanmedian(q[tuning & found, 2]))
    rel["sp"][found] = score_pose(q[found, 0], q[found, 1], pitch_norm(q[found, 2], r0))
    rel["si"][found], rel["sy"][found], rel["magface"][found] = q[found, 3], q[found, 4], magface[found]
    # un'affidabilita' non calcolabile (nan) conta come la piu' bassa: si chiede il keystroke
    rel = {k: np.nan_to_num(np.asarray(v, dtype=float), nan=-np.inf) for k, v in rel.items()}
    return {"candidate": candidate, "d1": d1, "found": found, "reliability": rel}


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
    CHIAMATA DA : simulate
    """
    policy = StepupPolicy(tau, t_face, 0.0, w, norm_face, norm_key)
    stepped = rel < tau
    allowed = int(np.floor(target * unknown.sum() + 1e-9))
    already = int((unknown & ~stepped & (d1 <= t_face)).sum())
    fused = fused_scores(d1[unknown & stepped], s_key[unknown & stepped], policy)
    fused = fused[np.isfinite(fused)]                     # volto non trovato: rifiutato comunque
    policy.t_fused = threshold_for_count(fused, allowed - already) if fused.size else float("inf")
    return policy


W_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)             # pesi del volto provati sul tuning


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
    CHIAMATA DA : simulate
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


def simulate(ds: LoginDataset, gallery: np.ndarray, feats: dict, method: str,
             target: float = TARGET_FAR, norm: str = "minmax", w: float | None = None) -> dict:
    """Tutta la simulazione per un metodo del volto (vedi il commento in cima al file).

    INPUT       : gallery = vettori dei template (method); feats = login_features(...);
                  w = peso del volto (None = scelto sul tuning con choose_w)
    RESTITUISCE : {"settings", "references": {"face_only", "always_both"},
                   "curves": {stimatore: [punti]}}  dove ogni punto ha la quota di step-up
                  scelta sul tuning, tau e i risultati sul TEST (FRR, FAR, step-up, scambi)
    CHIAMA      : stage_one, keystroke.matcher.score, fusion.normalize.fit, threshold_at_far,
                  tune_policy, fusion.stepup.decide/outcomes
    CHIAMATA DA : main
    """
    s1 = stage_one(ds, gallery, feats[method], feats["quality"], feats["magface"], method)
    cand, d1, found = s1["candidate"], s1["d1"], s1["found"]
    s_key = np.array([score(a.keystroke, ds.key_templates[c]) if c is not None else np.nan
                      for a, c in zip(ds.attempts, cand)])
    true = np.array([a.true_id for a in ds.attempts], dtype=object)
    tun = np.array([a.split == "tuning" for a in ds.attempts])
    unknown = np.array([t is None for t in true])
    genuine_match = np.array([t is not None and t == c for t, c in zip(true, cand)])

    fit_rows = tun & found                                # le normalizzazioni solo sui volti trovati
    norm_face = fit(norm, d1[fit_rows], genuine=genuine_match[fit_rows])
    norm_key = fit(norm, s_key[fit_rows], genuine=genuine_match[fit_rows])
    t_face = threshold_at_far(d1[tun & unknown], target)
    if w is None:                                         # peso del volto scelto sul tuning
        w = choose_w(d1[tun], s_key[tun], unknown[tun], true[tun], cand[tun], t_face, norm_face, norm_key, target)

    def run(tau, rel):
        pol = tune_policy(tau, d1[tun], s_key[tun], rel[tun], unknown[tun], t_face, norm_face, norm_key, w, target)
        acc, stepped = decide(cand[~tun], d1[~tun], rel[~tun], s_key[~tun], pol)
        return {"tau": float(tau), "t_fused": float(pol.t_fused), **outcomes(acc, true[~tun], stepped)}

    any_rel = s1["reliability"]["relative"]
    curves = {}
    for est in ESTIMATORS:
        rel = s1["reliability"][est]
        r_tun = np.sort(rel[tun])
        points = []
        for q in RATES:
            if q == 0:
                tau = -np.inf
            elif q == 1:
                tau = np.inf
            else:
                tau = r_tun[int(round(q * r_tun.size))]         # sotto tau sta circa la quota q del tuning
            points.append({"target_rate": float(q), **run(tau, rel)})
        curves[est] = points
    return {
        "settings": {"method": method, "target_far": target, "norm": norm, "w": float(w), "t_face": float(t_face),
                     "norm_face": [norm_face.a, norm_face.b], "norm_key": [norm_key.a, norm_key.b],
                     "summary": summary(ds),
                     "face_errors_test": {"wrong_candidate_genuine": int((~unknown & ~genuine_match & ~tun).sum()),
                                          "faces_not_found": int((~found & ~tun).sum())}},
        "references": {"face_only": run(-np.inf, any_rel), "always_both": run(np.inf, any_rel)},
        "curves": curves,
    }


def average(runs: list[dict]) -> dict:
    """Media e deviazione standard su piu' semi (piu' scelte casuali di persone LFW e CMU).

    COME LO CALCOLA IL CODICE
        per ogni stimatore e ogni quota di step-up provata (stessa posizione nella curva):
        media e deviazione standard, tra i semi, della quota di step-up e della FRR sul test;
        lo stesso per i due riferimenti.

    ESEMPIO : FRR di "relative" al 20% di step-up nei 5 semi: 15.3, 16.1, 12.7, 14.4, 16.9
              -> media 15.1, deviazione standard 1.6 (in punti percentuali)

    CHIAMATA DA : main, tests/test_eval_stepup.py
    """
    def stats(points: list[dict]) -> dict:
        out = {}
        for key in ("step_up_rate", "FRR", "FAR", "swaps_accepted"):
            v = np.array([p[key] for p in points], dtype=float)
            out[key] = float(v.mean())
            out[key + "_sd"] = float(v.std(ddof=1)) if v.size > 1 else 0.0
        return out

    curves = {est: [{"target_rate": runs[0]["curves"][est][i]["target_rate"],
                     **stats([r["curves"][est][i] for r in runs])}
                    for i in range(len(runs[0]["curves"][est]))] for est in runs[0]["curves"]}
    refs = {k: stats([r["references"][k] for r in runs]) for k in runs[0]["references"]}
    return {"n_seeds": len(runs), "references": refs, "curves": curves}


def main() -> None:
    """Simulazione per ArcFace e LBP, su uno o piu' semi; stampa una tabella e salva i JSON.

    CHIAMATA DA : riga di comando
    """
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/lfw")
    parser.add_argument("--cmu", default="data/keystroke/cmu/" + CMU_FILE)
    parser.add_argument("--methods", nargs="+", default=["arcface", "lbp"], choices=["arcface", "lbp"])
    parser.add_argument("--degrade", type=int, default=1, help="riduzione di risoluzione delle foto di login")
    parser.add_argument("--norm", choices=["minmax", "zscore", "tanh"], default="minmax")
    parser.add_argument("--w", type=float, default=None, help="peso del volto (se omesso: scelto sul tuning)")
    parser.add_argument("--target-far", type=float, default=TARGET_FAR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    root = Path(args.root)

    cmu = cmu_keystroke(args.cmu)
    caches = {m: EmbeddingCache(root / f"embeddings_{m}_center.npz") for m in ("arcface", "lbp")}
    rows = [r for r in lfw_manifest(root) if all(r["sample_id"] in c.vectors for c in caches.values())]
    by_id = {r["sample_id"]: r for r in rows}
    suffix = f"_degrade{args.degrade}" if args.degrade > 1 else ""

    runs = {m: [] for m in args.methods}
    for seed in args.seeds:
        ds = lfw_cmu_logins(rows, cmu, seed=seed)
        feats = login_features(ds, root, args.degrade, by_id)
        for m in args.methods:
            res = simulate(ds, caches[m].get(ds.gallery_faces), feats, m, args.target_far, args.norm, args.w)
            res["settings"]["degrade"], res["settings"]["seed"] = args.degrade, seed
            runs[m].append(res)
            ref = res["references"]
            print(f"seme {seed}, {m}, login 1/{args.degrade}: w {res['settings']['w']:.1f}, "
                  f"FRR solo volto {ref['face_only']['FRR']:.1%}, sempre entrambi {ref['always_both']['FRR']:.1%}",
                  flush=True)

    for m in args.methods:
        mean = average(runs[m])
        ref = mean["references"]
        print(f"\n=== {m}, login degradati 1/{args.degrade}: media su {len(args.seeds)} semi "
              f"(FAR obiettivo {args.target_far:.0%}, normalizzazione {args.norm}) ===")
        for name, r in (("solo volto", ref["face_only"]), ("sempre entrambi", ref["always_both"])):
            print(f"{name:16s} FRR {r['FRR']:6.1%} (+- {r['FRR_sd']:.1%})  FAR {r['FAR']:6.1%}  "
                  f"scambi accettati {r['swaps_accepted']:.1f}")
        print(f"{'stimatore':10s} " + " ".join(f"{'FRR@' + format(q, '.0%'):>14s}" for q in (0.1, 0.2, 0.3, 0.5)))
        for est, pts in mean["curves"].items():
            by_q = {p["target_rate"]: p for p in pts}
            print(f"{est:10s} " + " ".join(f"{by_q[q]['FRR']:7.1%} +-{by_q[q]['FRR_sd']:4.1%}" for q in (0.1, 0.2, 0.3, 0.5)))
        out = root / f"results_stepup_{m}{suffix}.json"
        out.write_text(json.dumps({"mean": mean, "per_seed": runs[m]}, indent=2, default=str))
        print(f"salvato {out}")


if __name__ == "__main__":
    main()
