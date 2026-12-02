"""Aggiornamento dei template nel sistema COMPLETO (volto + step-up keystroke) (Fase 7).

DOMANDA
    Nel login a due stadi, conviene aggiornare i template (volto E keystroke) dopo i login
    riusciti? E l'SRR puo' fare da "filtro" per decidere quando fidarsi di un login?
        never     mai
        naive     a ogni login accettato (anche dopo lo step-up)
        cautious  solo se il login e' stato accettato SENZA step-up, cioe' con SRR >= tau:
                  la stessa SRR che decide lo step-up decide anche l'aggiornamento
        anchor    come cautious, e in piu' il volto del login deve essere vicino anche al
                  template ORIGINALE (distanza <= soglia del volto t_face): l'"ancora"
        strict    prudente piu' severa: solo il 10% dei login piu' affidabili (SRR sopra il
                  90-esimo percentile del tuning) e passo piu' corto (alpha = 0.05)
        oracle    solo se accettato e GENUINO (impossibile nella realta': riferimento)
    piu' due varianti con RITARATURA delle soglie (suffisso _recal): ogni RECAL_EVERY login
    si ricalcolano t_volto e t_fuso contro i template ATTUALI, usando gli sconosciuti di
    tuning come insieme fisso di impostori di riferimento (nel sistema vero: un archivio di
    volti e digitazioni estranei che il gestore tiene da parte). tau resta fisso.

ATTENZIONE: QUI LA SEQUENZA NEL TEMPO E' FINTA
    Le foto di LFW non hanno una data: l'ordine dei login lo decidiamo noi, a caso. Quindi
    questa simulazione NON misura l'invecchiamento del volto. Misura due cose:
      1. ADATTAMENTO alle condizioni di login: il template del volto viene dalla foto
         originale, i login sono foto degradate (risoluzione 1/10). E' come registrarsi
         con una buona fotocamera e poi entrare con una webcam scadente: aggiornando, il
         template si avvicina alle condizioni di login.
      2. CONTAMINAZIONE: quante volte il campione di un impostore (uno sconosciuto o un
         altro registrato scambiato) finisce nel template di qualcuno.
    Il keystroke dei registrati viene dalla sessione 2 del CMU (template dalla sessione 1):
    li' un po' di deriva vera c'e'.

COME FUNZIONA (per ogni seme e ogni ordine casuale)
    1. dataset provvisorio di sempre (eval/simulated.lfw_cmu_logins), login degradati 1/10
    2. sul TUNING, con i template iniziali, tutto come in eval_stepup: normalizzazioni,
       soglia del volto al FAR 5%, peso w, tau = quota del 30% di step-up con l'SRR
       relative distance, soglia fusa. Poi le soglie restano FISSE.
    3. i tentativi di TEST (registrati e sconosciuti) arrivano uno alla volta in ordine
       casuale. Per ognuno, contro i template ATTUALI:
         distanze dai 40 template -> candidato, d1, SRR -> step-up? -> keystroke contro il
         template del candidato -> accettato? -> la politica decide se aggiornare i DUE
         template del candidato (volto: update_face, keystroke: KeystrokeWindow.add)
    4. risultati: FRR, FAR, quota di step-up, aggiornamenti fatti, aggiornamenti
       contaminati; FRR e FAR anche separati nella prima e nella seconda meta' della sequenza
       (se l'aggiornamento aiuta, la seconda meta' va meglio della prima)

Uso (dalla cartella SecondLook, dopo eval_stepup.py --degrade 10, che crea la cache):
    uv run python scripts/eval_update_system.py
Risultati in data/lfw/results_update_system.json
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from eval_srr import criteria_scores
from eval_stepup import TARGET_FAR, choose_w, login_features, stage_one, threshold_at_far, tune_policy
from secondlook.eval.datasets import CMU_FILE, cmu_keystroke, lfw_manifest
from secondlook.eval.matrices import EmbeddingCache, cosine_distance_matrix
from secondlook.eval.simulated import KEY_ENROLL, lfw_cmu_logins
from secondlook.fusion.normalize import fit
from secondlook.fusion.stepup import decide, outcomes
from secondlook.fusion.update import ALPHA, POLICIES, KeystrokeWindow, should_update, update_face
from secondlook.keystroke.matcher import score

RATE = 0.30                     # quota di step-up scelta sul tuning
STRICT_RATE = 0.10              # strict: si aggiorna solo il 10% di login piu' affidabili
STRICT_ALPHA = 0.05             # strict: passo piu' corto per il volto
RECAL_EVERY = 25               # ogni quanti login si ritarano le soglie (varianti _recal)
RUNS = POLICIES + ("strict", "oracle", "naive_recal", "anchor_recal")


def setup(ds, gallery, feats, target=TARGET_FAR, rate=RATE, norm="minmax"):
    """Passo 2: soglie e pesi scelti sul TUNING con i template iniziali, come in eval_stepup.

    RESTITUISCE : (StepupPolicy con tau per il 30% di step-up sul tuning,
                   tau_strict = SRR sopra cui sta il 10% dei login di tuning)
    """
    s1 = stage_one(ds, gallery, feats["arcface"], feats["quality"], feats["magface"], "arcface")
    cand, d1, found = s1["candidate"], s1["d1"], s1["found"]
    s_key = np.array([score(a.keystroke, ds.key_templates[c]) if c is not None else np.nan
                      for a, c in zip(ds.attempts, cand)])
    true = np.array([a.true_id for a in ds.attempts], dtype=object)
    tun = np.array([a.split == "tuning" for a in ds.attempts])
    unknown = np.array([t is None for t in true])
    genuine_match = np.array([t is not None and t == c for t, c in zip(true, cand)])
    rows = tun & found
    norm_face = fit(norm, d1[rows], genuine=genuine_match[rows])
    norm_key = fit(norm, s_key[rows], genuine=genuine_match[rows])
    t_face = threshold_at_far(d1[tun & unknown], target)
    w = choose_w(d1[tun], s_key[tun], unknown[tun], true[tun], cand[tun], t_face, norm_face, norm_key, target)
    rel = s1["reliability"]["relative"]
    r_tun = np.sort(rel[tun])
    tau = r_tun[int(round(rate * r_tun.size))]
    tau_strict = r_tun[min(int(round((1 - STRICT_RATE) * r_tun.size)), r_tun.size - 1)]
    return tau_strict, tune_policy(tau, d1[tun], s_key[tun], rel[tun], unknown[tun], t_face, norm_face, norm_key, w, target)


def recalibrate(ds, G, windows, feats, stepup, target=TARGET_FAR):
    """Nuove soglie t_volto e t_fuso contro i template ATTUALI, sugli sconosciuti di tuning.

    COME LO CALCOLA IL CODICE
        per gli sconosciuti di tuning con il volto trovato: distanze dai template attuali,
        candidato, d1, SRR relative, keystroke contro la finestra attuale del candidato;
        t_volto = threshold_at_far(d1, target); poi tune_policy sceglie t_fuso come sempre.
        Normalizzazioni, w e tau restano quelli scelti all'inizio.
    RESTITUISCE : una nuova StepupPolicy
    """
    ids = list(ds.gallery_ids)
    rows = [i for i, a in enumerate(ds.attempts) if a.split == "tuning" and a.true_id is None
            and not np.isnan(feats["arcface"][i]).any()]
    dist = cosine_distance_matrix(feats["arcface"][rows], G)
    best = dist.argmin(axis=1)
    d1 = dist[np.arange(len(rows)), best]
    rel = criteria_scores(dist, ids)["relative"]
    s_key = np.array([windows[ids[k]].score(ds.attempts[i].keystroke) for i, k in zip(rows, best)])
    t_face = threshold_at_far(d1, target)
    unknown = np.ones(len(rows), bool)
    return tune_policy(stepup.tau, d1, s_key, rel, unknown, t_face, stepup.norm_face, stepup.norm_key,
                       stepup.w, target)


def run_sequence(ds, gallery, feats, cmu, policy_name, stepup, tau_strict, order) -> dict:
    """Passo 3: i tentativi di test uno alla volta, con i template che cambiano.

    INPUT       : gallery = embedding iniziali (40 x 512); order = indici dei tentativi di test
                  nell'ordine di arrivo; stepup = StepupPolicy fissa
    RESTITUISCE : risultati (vedi passo 4 in cima al file)
    """
    ids = list(ds.gallery_ids)
    col = {u: k for k, u in enumerate(ids)}
    G = np.array(gallery, dtype=float).copy()
    windows = {}
    for u in ids:
        idx = np.flatnonzero((cmu.subject == ds.key_map[u]) & (cmu.session == 1))[:KEY_ENROLL]
        windows[u] = KeystrokeWindow(cmu.X[idx], size=KEY_ENROLL)
    probes = feats["arcface"]
    acc_as, stepped, true = [], [], []
    updates = contaminated = 0
    recal = policy_name.endswith("_recal")
    rule = policy_name.removesuffix("_recal")
    anchor_t = stepup.t_face                               # l'ancora resta quella iniziale
    for n_seen, i in enumerate(order):
        if recal and n_seen and n_seen % RECAL_EVERY == 0:
            stepup = recalibrate(ds, G, windows, feats, stepup)
        a = ds.attempts[i]
        true.append(a.true_id)
        x = probes[i]
        if np.isnan(x).any():                              # volto non trovato: rifiutato
            acc_as.append(None)
            stepped.append(False)
            continue
        dist = cosine_distance_matrix(x[None, :], G)
        k = int(dist[0].argmin())
        cand, d1 = ids[k], float(dist[0, k])
        rel = float(criteria_scores(dist, ids)["relative"][0])
        s_key = windows[cand].score(a.keystroke)
        got, st = decide([cand], [d1], [rel], [s_key], stepup)
        accepted, st = got[0] is not None, bool(st[0])
        acc_as.append(got[0])
        stepped.append(st)
        impostor = a.true_id != cand
        alpha = ALPHA
        if rule == "oracle":
            upd = accepted and not impostor
        elif rule == "strict":
            upd = should_update("cautious", accepted, confident=rel >= tau_strict)
            alpha = STRICT_ALPHA
        else:
            d_orig = float(cosine_distance_matrix(x[None, :], gallery[k][None, :])[0, 0])
            upd = should_update(rule, accepted, confident=not st, anchored=d_orig <= anchor_t)
        if upd:
            G[k] = update_face(G[k], x, alpha)
            windows[cand].add(a.keystroke, is_impostor=impostor)
            updates += 1
            contaminated += impostor
    acc_as = np.array(acc_as, dtype=object)
    stepped = np.array(stepped)
    true = np.array(true, dtype=object)
    half = len(order) // 2
    res = outcomes(acc_as, true, stepped)
    first = outcomes(acc_as[:half], true[:half], stepped[:half])
    second = outcomes(acc_as[half:], true[half:], stepped[half:])
    return {"FRR": res["FRR"], "FAR": res["FAR"], "step_up": res["step_up_rate"],
            "FRR_first": first["FRR"], "FRR_second": second["FRR"],
            "FAR_first": first["FAR"], "FAR_second": second["FAR"],
            "updates": updates, "contaminated": contaminated,
            "key_contamination": float(np.mean([w.contamination() for w in windows.values()]))}


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/lfw")
    parser.add_argument("--cmu", default="data/keystroke/cmu/" + CMU_FILE)
    parser.add_argument("--degrade", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--orders", type=int, default=4, help="ordini casuali per seme")
    args = parser.parse_args()
    root = Path(args.root)

    cmu = cmu_keystroke(args.cmu)
    cache = EmbeddingCache(root / "embeddings_arcface_center.npz")
    lbp = EmbeddingCache(root / "embeddings_lbp_center.npz")
    rows = [r for r in lfw_manifest(root) if r["sample_id"] in cache.vectors and r["sample_id"] in lbp.vectors]
    by_id = {r["sample_id"]: r for r in rows}

    per_run = []
    for seed in args.seeds:
        ds = lfw_cmu_logins(rows, cmu, seed=seed)
        feats = login_features(ds, root, args.degrade, by_id)
        gallery = cache.get(ds.gallery_faces)
        tau_strict, stepup = setup(ds, gallery, feats)
        test = np.flatnonzero([a.split == "test" for a in ds.attempts])
        rng = np.random.default_rng(1000 + seed)
        for o in range(args.orders):
            order = rng.permutation(test)
            r = {p: run_sequence(ds, gallery, feats, cmu, p, stepup, tau_strict, order) for p in RUNS}
            per_run.append({"seed": seed, "order": o, **r})
        print(f"seme {seed} fatto", flush=True)

    keys = per_run[0]["never"].keys()
    mean = {p: {k: float(np.mean([r[p][k] for r in per_run])) for k in keys} for p in RUNS}
    sd = {p: {k: float(np.std([r[p][k] for r in per_run])) for k in keys} for p in RUNS}

    names = {"never": "mai", "naive": "ingenua", "cautious": "prudente", "anchor": "ancora",
             "strict": "severa", "oracle": "oracolo", "naive_recal": "ingenua+rit",
             "anchor_recal": "ancora+rit"}
    print(f"\nSISTEMA COMPLETO, login 1/{args.degrade}, step-up 30% (SRR), FAR 5% sul tuning; "
          f"media su {len(per_run)} sequenze ({len(args.seeds)} semi x {args.orders} ordini)")
    print(f"  {'politica':11s} {'FRR':>14s} {'FAR':>7s} {'step-up':>8s} {'FRR 1a/2a meta':>16s} "
          f"{'aggiorn.':>8s} {'contaminati':>11s}")
    for p in RUNS:
        m, s = mean[p], sd[p]
        print(f"  {names[p]:11s} {m['FRR']:6.1%} +-{s['FRR']:4.1%} {m['FAR']:7.1%} {m['step_up']:8.1%} "
              f"{m['FRR_first']:7.1%} {m['FRR_second']:7.1%} {m['updates']:8.1f} {m['contaminated']:11.2f}")

    out = root / "results_update_system.json"
    out.write_text(json.dumps({"settings": {"degrade": args.degrade, "rate": RATE, "alpha": ALPHA, "strict_rate": STRICT_RATE, "strict_alpha": STRICT_ALPHA, "recal_every": RECAL_EVERY,
                                            "window": KEY_ENROLL, "seeds": args.seeds, "orders": args.orders},
                               "mean": mean, "sd": sd, "per_run": per_run}, indent=2))
    print(f"\nsalvato {out}")


if __name__ == "__main__":
    main()
