"""Tutti i risultati sulla NOSTRA raccolta: Fasi 2, 5, 6a, 6b e 7.

USO (dalla cartella SecondLook)
    uv run python tools/merge_collections.py        unisce le tre raccolte   (una volta)
    uv run python scripts/embed_own.py              vettori delle foto       (una volta)
    uv run python scripts/eval_own.py               tutti i risultati
    uv run python scripts/eval_own.py --phase 6a    una fase sola (6a non usa le foto)

COME SONO USATI I DATI
    sessione 1 = REGISTRAZIONE   5 foto in gallery + template del keystroke da 10 ripetizioni
    sessione 2 = LOGIN           5 foto e 10 ripetizioni per persona
    Con piu' foto in gallery, la distanza da una persona e' quella dalla sua foto PIU' VICINA.

    CHI FA LO SCONOSCIUTO (metodo del corso, BS 01 par. 56): ogni login si legge due volte
        registrato     la persona e' in gallery (18 persone)
        sconosciuto    la persona si toglie dalla gallery (restano 17): chiunque le venga
                       assegnato e' un errore
    ESEMPIO : la foto s07_2_face_01 con s07 in gallery -> "s07", giusto;
              senza s07 -> la persona piu' vicina tra le altre 17, sempre sbagliata

    LOGIN COMPLETO (Fase 6b): ogni ripetizione k = 1..10 va con la foto ((k-1) mod 5) + 1,
        quindi 10 login per persona e ogni foto compare due volte.

    TUNING E TEST: 9 persone regolano le soglie e le altre 9 misurano; con cosi' poche persone
        una divisione sola dipende dal caso, quindi si ripete N_SPLITS volte e si fa la media.

    IMPOSTORI DELLA STESSA POSTAZIONE: persone di pc diversi hanno anche tastiera, webcam e luce
        diverse, quindi si distinguono piu' facilmente. Dove serve si riporta anche il risultato
        con i soli impostori raccolti sullo stesso pc.

COSA SCRIVE : data/own_results/results_own.json (esclusa da git)

MAPPA DELLE CHIAMATE
    main -> load_own -> phase2, phase5, phase6a, phase6b, phase7
    Le formule non sono riscritte: si usano le stesse funzioni di LFW e CMU
    (metrics, srr, matcher, stepup, tuning, zoo, update, eval_srr).
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from eval_keystroke import METHODS, distances
from eval_lfw import distance_matrix
from eval_srr import criteria_scores
from secondlook import REPO_ROOT
from secondlook.eval.datasets import read_manifest
from secondlook.eval.matrices import EmbeddingCache
from secondlook.eval.metrics import auroc, cms_curve, decidability, dir_at_false_alarm, eer, prr
from secondlook.eval.zoo import doddington, user_stats, yager_dunstone
from secondlook.face.quality import pitch_norm, score_pose
from secondlook.face.vector import PARTS
from secondlook.fusion.normalize import fit
from secondlook.fusion.stepup import decide, outcomes
from secondlook.fusion.tuning import TARGET_FAR, choose_w, threshold_at_far, tune_policy
from secondlook.fusion.update import KeystrokeWindow, should_update
from secondlook.keystroke.features import load_keystroke_set
from secondlook.keystroke.matcher import make_template, scores
from secondlook.reliability.srr import critical_phi

ESTIMATORS = ("relative", "density", "margin", "threshold", "weibull", "sp", "si", "sy", "magface")
RATES = np.round(np.linspace(0, 1, 21), 2)       # quote di step-up provate sul tuning
N_SPLITS = 200                       # divisioni tuning/test
LEVELS = (None, 13, 11, 9)           # foto originali, poi volto di 13, 11 e 9 pixel
LABEL = {None: "originali", 13: "volto 13 px", 11: "volto 11 px", 9: "volto 9 px"}
OUT = REPO_ROOT / "data" / "own_results"


# ---------------------------------------------------------------------------
# Dati
# ---------------------------------------------------------------------------

@dataclass
class Own:
    """La nostra raccolta pronta per la valutazione.

    people     i codici, in ordine                       ["s01", ..., "s24"]
    station    la postazione di ogni persona             {"s01": "pc_leo", ...}
    key        key[persona, sessione] = matrice (10 ripetizioni x 91 tempi)
    face       face[livello][persona, sessione] = matrice (5 foto x 3409), None = originali
    same_day   persone con le due sessioni nello stesso giorno
    """

    people: list
    station: dict
    key: dict
    face: dict = field(default_factory=dict)
    same_day: list = field(default_factory=list)


def load_own(root: Path = REPO_ROOT, out: Path = OUT) -> Own:
    """Legge il manifest unito, i tempi delle ripetizioni valide e (se ci sono) i vettori delle foto."""
    rows = read_manifest(root / "data" / "own_all" / "manifest.csv")
    people = sorted({r["subject_id"] for r in rows})
    station = {r["subject_id"]: r["station"] for r in rows}
    ks, _ = load_keystroke_set(rows, root=root)
    key = {(p, s): ks.X[(ks.subject == p) & (ks.session == s)] for p in people for s in (1, 2)}
    days: dict = {}
    for r in rows:
        if r["trait"] == "keystroke":
            rec = json.loads((root / r["path"]).read_text(encoding="utf-8"))
            days.setdefault(r["subject_id"], {})[r["session"]] = rec["recorded_at"][:10]
    own = Own(people, station, key, same_day=[p for p in people if len(set(days[p].values())) == 1])
    for level in LEVELS:
        cache = EmbeddingCache(out / ("vectors.npz" if level is None else f"vectors_px{level}.npz"))
        wanted = {(p, s): [r["sample_id"] for r in rows
                           if (r["subject_id"], r["session"], r["trait"]) == (p, str(s), "face")]
                  for p in people for s in ((1, 2) if level is None else (2,))}
        if all(i in cache.vectors for ids in wanted.values() for i in ids):
            own.face[level] = {k: cache.get(ids).astype(float) for k, ids in wanted.items()}
    return own


def part(v: np.ndarray, name: str) -> np.ndarray:
    """Un pezzo del vettore di una foto: "arcface", "lbp", "quality" o "magface"."""
    a, b = PARTS[name]
    return v[:, a:b]


def face_distances(own: Own, method: str, level) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distanze dei 90 login a volto da tutte le 90 foto in gallery.

    RESTITUISCE : (matrice 90 x 90, persona di ogni login, persona di ogni foto in gallery)
                  un volto non trovato da' una riga di inf (login rifiutato)
    """
    gallery = np.vstack([part(own.face[None][p, 1], method) for p in own.people])
    probes = np.vstack([part(own.face[level][p, 2], method) for p in own.people])
    gid = np.repeat(own.people, [len(own.face[None][p, 1]) for p in own.people])
    pid = np.repeat(own.people, [len(own.face[level][p, 2]) for p in own.people])
    found = ~np.isnan(probes).any(axis=1)
    dist = np.full((len(probes), len(gallery)), np.inf)
    if found.any():
        dist[found] = distance_matrix(probes[found], gallery, method)
    return dist, pid, gid


def per_person(dist: np.ndarray, gid: np.ndarray, people: list) -> np.ndarray:
    """Dalle distanze dalle foto alle distanze dalle PERSONE: per ognuna si tiene la foto piu' vicina.

    ESEMPIO : distanze dalle 5 foto di s07 = [0.31, 0.25, 0.40, 0.28, 0.33] -> 0.25
    """
    return np.column_stack([dist[:, gid == p].min(axis=1) for p in people])


def same_station(own: Own, pid: np.ndarray) -> np.ndarray:
    """Tabella login x persone: True se chi fa il login e la persona hanno usato lo stesso pc."""
    st = np.array([own.station[p] for p in own.people])
    return np.array([own.station[p] for p in pid])[:, None] == st[None, :]


# ---------------------------------------------------------------------------
# Fase 2: il volto
# ---------------------------------------------------------------------------

def phase2(own: Own) -> dict:
    """Verification, closed set e open set, con ArcFace e LBP.

    COME LO CALCOLA IL CODICE
        D = 90 login x 18 persone (foto piu' vicina)
        verification  genuini = D del login dalla propria persona (90),
                      impostori = D da tutte le altre (90 x 17 = 1530)
        closed set    la persona giusta e' al primo posto?
        open set      sconosciuto = lo stesso login con la propria colonna a inf (tolta)
    """
    out = {}
    for method in ("arcface", "lbp"):
        for level in LEVELS:
            if level not in own.face:
                continue
            dist, pid, gid = face_distances(own, method, level)
            D = per_person(dist, gid, own.people)
            mine = pid[:, None] == np.array(own.people)[None, :]
            gen, imp, near = D[mine], D[~mine], D[~mine & same_station(own, pid)]
            ok = np.isfinite(gen)
            U = np.where(mine, np.inf, D)
            res = {"genuine": int(gen.size), "impostor": int(imp.size), "faces_not_found": int((~ok).sum()),
                   "rr": float(cms_curve(D, pid, own.people)[0]) if ok.all()
                   else float(((D.argmin(axis=1) == mine.argmax(axis=1)) & ok).mean())}
            fin = np.isfinite(imp)
            res["eer"], res["eer_threshold"] = eer(gen[ok], imp[fin])
            res["eer_same_station"] = eer(gen[ok], near[np.isfinite(near)])[0]
            res["d_prime"] = decidability(gen[ok], imp[fin])
            res["genuine_mean"], res["genuine_max"] = float(gen[ok].mean()), float(gen[ok].max())
            res["impostor_mean"], res["impostor_min"] = float(imp[fin].mean()), float(imp[fin].min())
            for far in (0.01, 0.05):
                dir_, t, fa = dir_at_false_alarm(D[ok], pid[ok], U[ok], own.people, far)
                res[f"dir_far{round(far * 100)}"] = {"dir": dir_ * ok.mean(), "threshold": t, "far": fa}
            out[f"{method}_{LABEL[level]}"] = res
    return out


# ---------------------------------------------------------------------------
# Fase 5: l'affidabilita'
# ---------------------------------------------------------------------------

def first_stage(own: Own, method: str, level) -> dict:
    """Lo stadio 1 su tutti i login, letti due volte (registrato e sconosciuto).

    COME LO CALCOLA IL CODICE
        riga n        (0..89)    il login n con tutta la gallery
        riga n + 90              lo stesso login con la sua persona tolta dalla gallery
        per ogni riga: candidato, distanza d1 e i 5 criteri sulle distanze; gli indici della
        foto (qualita', MagFace) sono gli stessi nelle due righe, perche' la foto e' la stessa

    RESTITUISCE : dizionario di array lunghi 180: person, unknown, candidate, d1, rel[criterio], quality
    """
    dist, pid, gid = face_distances(own, method, level)
    n = len(pid)
    found = np.isfinite(dist).all(axis=1)
    cand = np.full(2 * n, None, dtype=object)
    d1 = np.full(2 * n, np.inf)
    rel = {k: np.full(2 * n, -np.inf) for k in ESTIMATORS}

    def fill(rows, cols, at):
        """Calcola le righe `rows` con la sola gallery `cols` e le scrive nelle posizioni `at`."""
        sub = dist[np.ix_(rows, cols)]
        cand[at] = gid[cols][sub.argmin(axis=1)]
        d1[at] = sub.min(axis=1)
        for k, v in criteria_scores(sub, gid[cols]).items():
            rel[k][at] = v

    every = np.arange(len(gid))
    rows = np.flatnonzero(found)
    fill(rows, every, rows)
    for p in own.people:
        rows = np.flatnonzero(found & (pid == p))
        if rows.size:
            fill(rows, np.flatnonzero(gid != p), rows + n)
    v = np.vstack([own.face[level][p, 2] for p in own.people])
    q = np.vstack([part(v, "quality")] * 2)
    has = np.r_[found, found]
    rel["si"][has], rel["sy"][has] = q[has, 3], q[has, 4]
    rel["magface"][has] = np.r_[part(v, "magface")[:, 0], part(v, "magface")[:, 0]][has]
    return {"person": np.r_[pid, pid], "unknown": np.r_[np.zeros(n, bool), np.ones(n, bool)],
            "candidate": cand, "d1": d1, "rel": rel, "quality": q, "found": has}


def with_pose(s1: dict, tuning: np.ndarray) -> dict:
    """I criteri, con SP completato: il pitch e' relativo al valore tipico misurato sul TUNING."""
    q, has = s1["quality"], s1["found"]
    rel = dict(s1["rel"])
    sp = np.full(len(has), -np.inf)
    sp[has] = score_pose(q[has, 0], q[has, 1], pitch_norm(q[has, 2], float(np.nanmedian(q[has & tuning, 2]))))
    rel["sp"] = sp
    return {k: np.nan_to_num(np.asarray(x, dtype=float), nan=-np.inf) for k, x in rel.items()}


def splits(people: list, n: int = N_SPLITS):
    """n divisioni a caso delle persone: ogni volta l'insieme di quelle che fanno il tuning (meta')."""
    for seed in range(n):
        yield set(np.random.default_rng(seed).permutation(people)[: len(people) // 2].tolist())


def phase5(own: Own) -> dict:
    """Quanto ogni criterio riconosce le risposte sbagliate del volto.

    COME LO CALCOLA IL CODICE
        giusta = registrato con il candidato giusto; sbagliata = scambio, oppure sconosciuto
        PRR e AUROC: su tutte le risposte (non serve nessuna soglia)
        errori lasciati passare e step-up inutili: confine scelto su 9 persone (critical_phi),
        misurato sulle altre 9, media su N_SPLITS divisioni

    ATTENZIONE : ogni foto compare due volte, una volta con risposta giusta e una con risposta
        sbagliata. Un criterio che guarda SOLO la foto da' lo stesso valore alle due, quindi con
        foto buone non puo' distinguerle per costruzione.
    """
    out = {}
    for method, levels in (("arcface", LEVELS), ("lbp", (None,))):
        for level in levels:
            if level not in own.face:
                continue
            s1 = first_stage(own, method, level)
            correct = ~s1["unknown"] & (s1["candidate"] == s1["person"])
            res = {"right": int(correct.sum()), "wrong": int((~correct).sum()),
                   "swaps": int((~s1["unknown"] & ~correct).sum()), "criteria": {}}
            full = with_pose(s1, np.ones(len(correct), bool))
            low = {k: np.where(np.isfinite(x), x, np.nanmin(x[np.isfinite(x)]) - 1) for k, x in full.items()}
            acc = {k: [] for k in ESTIMATORS}
            for tun_people in splits(own.people):
                tun = np.isin(s1["person"], list(tun_people))
                rel = with_pose(s1, tun)
                for k in ESTIMATORS:
                    x = rel[k]
                    c, _, _ = critical_phi(x[tun & correct], x[tun & ~correct])
                    acc[k].append((c, (x[~tun & ~correct] > c).mean(), (x[~tun & correct] <= c).mean()))
            for k in ESTIMATORS:
                a = np.array(acc[k])
                res["criteria"][k] = {
                    "prr": prr(low[k], correct), "auroc": auroc(low[k][correct], low[k][~correct]),
                    "critical_mean": float(a[:, 0].mean()), "critical_sd": float(a[:, 0].std()),
                    "errors_let_through": float(a[:, 1].mean()), "useless_step_up": float(a[:, 2].mean()),
                    "median_right": float(np.median(low[k][correct])),
                    "median_wrong": float(np.median(low[k][~correct]))}
            out[f"{method}_{LABEL[level]}"] = res
    return out


# ---------------------------------------------------------------------------
# Fase 6a: il keystroke da solo
# ---------------------------------------------------------------------------

def key_matrix(own: Own, method: str = "scaled") -> tuple[np.ndarray, np.ndarray]:
    """Distanze delle ripetizioni della sessione 2 dai template della sessione 1.

    RESTITUISCE : (matrice 180 x 18, persona di ogni riga)
    """
    X = np.vstack([own.key[p, 2] for p in own.people])
    pid = np.repeat(own.people, [len(own.key[p, 2]) for p in own.people])
    return np.column_stack([distances(X, own.key[p, 1], method) for p in own.people]), pid


def phase6a(own: Own) -> dict:
    """Verification 1:1 del keystroke: template dalla sessione 1, prove dalla sessione 2.

    COME LO CALCOLA IL CODICE
        per persona   EER tra le sue 10 prove e quelle degli altri contro il suo template, poi
                      la media (come nell'articolo del CMU): ognuno ha la sua soglia
        globale       un solo EER con tutte le distanze insieme: una soglia uguale per tutti,
                      come nel nostro login
    """
    out = {}
    for method in METHODS:
        D, pid = key_matrix(own, method)
        near = same_station(own, pid)
        gen, imp, eers, eers_near = [], [], {}, {}
        for j, p in enumerate(own.people):
            g, i = D[pid == p, j], D[pid != p, j]
            gen.append(g)
            imp.append(i)
            eers[p] = eer(g, i)[0]
            eers_near[p] = eer(g, D[(pid != p) & near[:, j], j])[0]
        gen, imp = np.concatenate(gen), np.concatenate(imp)
        res = {"eer_per_person": float(np.mean(list(eers.values()))), "eer_sd": float(np.std(list(eers.values()))),
               "eer_same_station": float(np.mean(list(eers_near.values()))),
               "eer_global": eer(gen, imp)[0], "threshold_global": eer(gen, imp)[1],
               "d_prime": decidability(gen, imp), "genuine": int(gen.size), "impostor": int(imp.size),
               "genuine_median": float(np.median(gen)), "impostor_median": float(np.median(imp)),
               "eer_different_days": float(np.mean([v for p, v in eers.items() if p not in own.same_day])),
               "eer_same_day": float(np.mean([eers[p] for p in own.same_day])) if own.same_day else None,
               "by_person": eers}
        if method == "scaled":
            res["nearest_is_right"] = float((np.array(own.people)[D.argmin(axis=1)] == pid).mean())
        out[method] = res
    return out


# ---------------------------------------------------------------------------
# Fase 6b: il login completo
# ---------------------------------------------------------------------------

def logins(own: Own, method: str, level) -> dict:
    """I 360 login completi: 18 persone x 10 ripetizioni, letti due volte.

    COME LO CALCOLA IL CODICE
        la ripetizione k (0..9) va con la foto k mod 5; lo stadio 1 della foto e' gia' calcolato
        in first_stage; il keystroke si confronta SOLO con il template del candidato
    ESEMPIO : s07, ripetizione 6 (k = 6) -> foto 1 (la seconda). Se il volto propone s12, i tempi
              di s07 si confrontano con il template di s12
    """
    s1 = first_stage(own, method, level)
    half = len(s1["person"]) // 2
    templates = {p: make_template(own.key[p, 1]) for p in own.people}
    idx, reps = [], []
    for block in (0, half):
        for p in own.people:
            photos = block + np.flatnonzero(s1["person"][:half] == p)
            for k, x in enumerate(own.key[p, 2]):
                idx.append(photos[k % len(photos)])
                reps.append(x)
    idx = np.array(idx)
    cand = s1["candidate"][idx]
    s_key = np.array([scores(x, templates[c])[0] if c is not None else np.nan for x, c in zip(reps, cand)])
    person, unknown = s1["person"][idx], s1["unknown"][idx]
    return {"s1": s1, "idx": idx, "candidate": cand, "d1": s1["d1"][idx], "s_key": s_key, "person": person,
            "unknown": unknown, "true": np.array([None if u else p for p, u in zip(person, unknown)], dtype=object)}


def one_split(lg: dict, tun_people: set, target: float = TARGET_FAR) -> dict:
    """Regola tutto su 9 persone e misura sulle altre 9."""
    tun = np.isin(lg["person"], list(tun_people))
    s1_tun = np.isin(lg["s1"]["person"], list(tun_people))
    rel_all = {k: v[lg["idx"]] for k, v in with_pose(lg["s1"], s1_tun).items()}
    cand, d1, s_key, unknown, true = (lg[k] for k in ("candidate", "d1", "s_key", "unknown", "true"))
    ok = tun & np.isfinite(d1)
    match = np.array([t is not None and t == c for t, c in zip(true, cand)])
    nf, nk = fit("minmax", d1[ok], genuine=match[ok]), fit("minmax", s_key[ok], genuine=match[ok])
    t_face = threshold_at_far(d1[tun & unknown], target)
    w = choose_w(d1[tun], s_key[tun], unknown[tun], true[tun], cand[tun], t_face, nf, nk, target)

    def run(tau, rel):
        pol = tune_policy(tau, d1[tun], s_key[tun], rel[tun], unknown[tun], t_face, nf, nk, w, target)
        acc, stepped = decide(cand[~tun], d1[~tun], rel[~tun], s_key[~tun], pol)
        o = outcomes(acc, true[~tun], stepped)
        return [o["FRR"], o["FAR"], o["step_up_rate"], o["step_up_rate_genuine"], o["step_up_rate_unknown"]]

    curves = {}
    for k in ESTIMATORS:
        r = np.sort(rel_all[k][tun])
        taus = [-np.inf if q == 0 else np.inf if q == 1 else r[int(round(q * r.size))] for q in RATES]
        curves[k] = [run(t, rel_all[k]) for t in taus]
    return {"w": w, "t_face": t_face, "curves": curves}


def phase6b(own: Own) -> dict:
    """Solo volto, step-up e "sempre entrambi", a FAR 5%, media su N_SPLITS divisioni.

    quota minima : la quota da cui in poi l'FRR resta uguale a quello di "sempre entrambi"
                   (entro 0,1 punti), e a chi viene chiesto il keystroke in quel punto
    """
    out = {}
    names = ("FRR", "FAR", "step_up", "step_up_registered", "step_up_unknown")
    for method, levels in (("arcface", LEVELS), ("lbp", (None,))):
        for level in levels:
            if level not in own.face:
                continue
            lg = logins(own, method, level)
            runs = [one_split(lg, s) for s in splits(own.people)]
            mean = {k: np.mean([r["curves"][k] for r in runs], axis=0) for k in ESTIMATORS}      # quote x misure
            sd = {k: np.std([r["curves"][k] for r in runs], axis=0) for k in ESTIMATORS}
            always = mean["relative"][-1]
            res = {"wrong_candidate": float((lg["candidate"] != lg["person"])[~lg["unknown"]].mean()),
                   "face_only": dict(zip(names, mean["relative"][0].tolist())),
                   "face_only_FRR_sd": float(sd["relative"][0][0]),
                   "always_both": dict(zip(names, always.tolist())),
                   "always_both_FRR_sd": float(sd["relative"][-1][0]),
                   "w_mean": float(np.mean([r["w"] for r in runs])),
                   "t_face_mean": float(np.mean([r["t_face"] for r in runs])),
                   "needed": {}, "curves": {k: v.tolist() for k, v in mean.items()}}
            for k in ESTIMATORS:
                fine = mean[k][:, 0] <= always[0] + 0.001
                i = next(i for i in range(len(RATES)) if fine[i:].all())
                res["needed"][k] = dict(zip(names, mean[k][i].tolist()))
                res["needed"][k]["FRR_at_half"] = float(mean[k][list(RATES).index(0.5), 0])
            out[f"{method}_{LABEL[level]}"] = res
    return out


# ---------------------------------------------------------------------------
# Fase 7: zoo e aggiornamento
# ---------------------------------------------------------------------------

def update_run(own: Own, seed: int) -> dict:
    """Una prova di aggiornamento del template del keystroke dentro la sessione 2.

    COME LO CALCOLA IL CODICE
        soglie   dalla sola sessione 1: FAR 5% per accettare, 1% per essere "sicuri"
        prima    5 login veri + 5 tentativi di un impostore, mescolati: qui il template si aggiorna
        dopo     altri 5 login veri + 5 tentativi dello stesso impostore: qui si misura
        il template e' la finestra delle ultime 10 ripetizioni
    """
    rng = np.random.default_rng(seed)
    P = own.people

    def limits(windows):
        imp = np.concatenate([scores(np.vstack([own.key[q, 1] for q in P if q != p]), windows[p].template) for p in P])
        return threshold_at_far(imp, 0.05), threshold_at_far(imp, 0.01)

    base = {p: KeystrokeWindow(own.key[p, 1], size=len(own.key[p, 1])) for p in P}
    t_acc, t_conf = limits(base)
    attacker = {p: rng.choice([q for q in P if q != p]) for p in P}
    order = {p: rng.permutation(10) for p in P}
    out = {}
    for policy in ("never", "naive", "cautious", "anchor", "anchor_recal", "oracle"):
        win = {p: KeystrokeWindow(own.key[p, 1], size=len(own.key[p, 1])) for p in P}
        rule = policy.removesuffix("_recal")
        for p in P:
            stream = [(x, False) for x in own.key[p, 2][:5]] + [(x, True) for x in own.key[attacker[p], 2][:5]]
            for i in order[p]:
                x, bad = stream[i]
                d = win[p].score(x)
                ok = d <= t_acc
                if (ok and not bad) if rule == "oracle" else should_update(
                        rule, ok, d <= t_conf, anchored=win[p].score_initial(x) <= t_acc):
                    win[p].add(x, is_impostor=bad)
        t = limits(win)[0] if policy.endswith("_recal") else t_acc
        frr = np.mean([[win[p].score(x) > t for x in own.key[p, 2][5:]] for p in P])
        far = np.mean([[win[p].score(x) <= t for x in own.key[attacker[p], 2][5:]] for p in P])
        out[policy] = [float(frr), float(far), float(np.mean([win[p].contamination() for p in P]))]
    return out


def ranks(x) -> np.ndarray:
    """La posizione di ogni valore in classifica (0 = il piu' basso)."""
    return np.argsort(np.argsort(x)).astype(float)


def phase7(own: Own) -> dict:
    """Zoo di volto e keystroke sulle STESSE persone, step-up per classe, aggiornamento del template."""
    D, pid = key_matrix(own)
    key = user_stats(D, pid, own.people)
    out = {"keystroke": {**doddington(key), **yager_dunstone(key)},
           "keystroke_genuine": dict(zip(own.people, key.genuine.tolist()))}

    # invecchiamento: distanza da se' nella stessa sessione (ripetizione tolta dal template) e nella seconda
    within, across = {}, {}
    for p in own.people:
        X = own.key[p, 1]
        within[p] = float(np.mean([scores(X[i], make_template(np.delete(X, i, 0)))[0] for i in range(len(X))]))
        across[p] = float(scores(own.key[p, 2], make_template(X)).mean())
    out["ageing"] = {"same_session": float(np.mean(list(within.values()))),
                     "second_session": float(np.mean(list(across.values()))),
                     "ratio_by_person": {p: across[p] / within[p] for p in own.people}}
    runs = [update_run(own, s) for s in range(N_SPLITS)]
    out["update"] = {k: dict(zip(("FRR", "FAR", "contamination"), np.mean([r[k] for r in runs], axis=0).tolist()))
                     for k in runs[0]}

    for level in LEVELS:
        if level not in own.face:
            continue
        dist, fid, gid = face_distances(own, "arcface", level)
        ok = np.isfinite(dist).all(axis=1)
        face = user_stats(per_person(dist, gid, own.people)[ok], fid[ok], own.people)
        classes = {**doddington(face), **yager_dunstone(face)}
        s1 = first_stage(own, "arcface", level)
        r = s1["rel"]["relative"]
        stepped = r < np.quantile(r[np.isfinite(r)], 0.5)            # meta' dei login: sono meta' sconosciuti
        t = threshold_at_far(s1["d1"][s1["unknown"]], TARGET_FAR)
        reg = ~s1["unknown"]
        rejected = ~((s1["candidate"] == s1["person"]) & (s1["d1"] <= t))
        both = set(doddington(face)["goats"]) & set(out["keystroke"]["goats"])
        out[LABEL[level]] = {
            "face": classes, "face_genuine": dict(zip(own.people, face.genuine.tolist())),
            "goats_in_both": sorted(both),
            "rank_correlation_genuine": float(np.corrcoef(ranks(face.genuine), ranks(key.genuine))[0, 1]),
            "by_class": {c: {"users": len(m),
                             "step_up": float(stepped[reg & np.isin(s1["person"], m)].mean()) if m else None,
                             "rejected_face_only": float(rejected[reg & np.isin(s1["person"], m)].mean()) if m else None}
                         for c, m in classes.items()}}
    return out


# ---------------------------------------------------------------------------
# Stampa
# ---------------------------------------------------------------------------

def show(phase: str, r: dict) -> None:
    """Stampa i numeri principali di una fase."""
    pc = lambda x: "   -  " if x is None else f"{100 * x:5.1f}%"
    if phase == "2":
        print(f"{'':24s} {'EER':>6s} {'EER pc':>7s} {'d-primo':>8s} {'RR':>7s} {'DIR@5%':>7s} {'DIR@1%':>7s} {'soglia@5%':>10s}")
        for k, v in r.items():
            print(f"{k:24s} {pc(v['eer'])} {pc(v['eer_same_station'])} {v['d_prime']:8.2f} {pc(v['rr'])} "
                  f"{pc(v['dir_far5']['dir'])} {pc(v['dir_far1']['dir'])} {v['dir_far5']['threshold']:10.3f}")
        print("EER pc = impostori della stessa postazione")
    elif phase == "5":
        for k, v in r.items():
            print(f"{k}: {v['right']} risposte giuste, {v['wrong']} sbagliate ({v['swaps']} scambi)")
            print(f"  {'criterio':10s} {'PRR':>7s} {'AUROC':>6s} {'errori passati':>15s} {'step-up inutili':>16s} {'confine':>9s}")
            for c, x in v["criteria"].items():
                print(f"  {c:10s} {x['prr']:7.3f} {x['auroc']:6.3f} {pc(x['errors_let_through']):>15s} "
                      f"{pc(x['useless_step_up']):>16s} {x['critical_mean']:9.3f}")
    elif phase == "6a":
        print(f"{'':12s} {'EER persona':>12s} {'stesso pc':>10s} {'EER globale':>12s} {'giorni div.':>12s} {'stesso g.':>10s}")
        for k, v in r.items():
            print(f"{k:12s} {pc(v['eer_per_person']):>12s} {pc(v['eer_same_station']):>10s} {pc(v['eer_global']):>12s} "
                  f"{pc(v['eer_different_days']):>12s} {pc(v['eer_same_day']):>10s}")
        print("per persona (scalata):", "  ".join(f"{p} {100 * e:.0f}%" for p, e in r["scaled"]["by_person"].items()))
    elif phase == "6b":
        for k, v in r.items():
            print(f"{k}: FRR solo volto {pc(v['face_only']['FRR'])}  sempre entrambi {pc(v['always_both']['FRR'])}  "
                  f"(FAR {pc(v['face_only']['FAR'])} e {pc(v['always_both']['FAR'])})  candidato sbagliato {pc(v['wrong_candidate'])}")
            for c in ("relative", "margin", "threshold", "magface"):
                x = v["needed"][c]
                print(f"    {c:10s} per arrivarci: keystroke a {pc(x['step_up_registered'])} dei registrati e "
                      f"{pc(x['step_up_unknown'])} degli sconosciuti;  FRR con quota 50%: {pc(x['FRR_at_half'])}")
    elif phase == "7":
        a = r["ageing"]
        print(f"distanza media dal proprio template: stessa sessione {a['same_session']:.0f}, sessione 2 {a['second_session']:.0f}")
        print("keystroke:", {k: v for k, v in r["keystroke"].items()})
        for k, v in r["update"].items():
            print(f"  aggiornamento {k:13s} FRR {pc(v['FRR'])}  FAR {pc(v['FAR'])}  template sporco {pc(v['contamination'])}")
        for lab in LABEL.values():
            if lab in r:
                x = r[lab]
                print(f"volto, {lab}: capre anche con la tastiera {x['goats_in_both']}, "
                      f"correlazione {x['rank_correlation_genuine']:.2f}")
                for c in ("goats", "lambs", "wolves", "sheep"):
                    b = x["by_class"][c]
                    print(f"    {c:7s} {b['users']:2d} persone  step-up {pc(b['step_up'])}  "
                          f"rifiutati col solo volto {pc(b['rejected_face_only'])}  {' '.join(x['face'][c])}")


PHASES = {"2": phase2, "5": phase5, "6a": phase6a, "6b": phase6b, "7": phase7}
TITLES = {"2": "FASE 2 - il volto da solo", "5": "FASE 5 - l'affidabilita' (SRR e concorrenti)",
          "6a": "FASE 6a - il keystroke da solo", "6b": "FASE 6b - il login completo (FAR 5%)",
          "7": "FASE 7 - zoo e aggiornamento"}


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=tuple(PHASES), help="una fase sola (predefinito: tutte)")
    args = parser.parse_args()
    own = load_own()
    print(f"{len(own.people)} persone; sessioni nello stesso giorno: {', '.join(own.same_day) or 'nessuna'}")
    if None not in own.face:
        print("ATTENZIONE: mancano i vettori delle foto, lancia prima scripts/embed_own.py")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results_own.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    for name in ([args.phase] if args.phase else PHASES):
        if name in ("2", "5", "6b") and None not in own.face:
            continue
        print(f"\n===== {TITLES[name]} =====", flush=True)
        saved[name] = PHASES[name](own)
        show(name, saved[name])
    path.write_text(json.dumps(saved, indent=1))
    print(f"\nsalvato {path}")


if __name__ == "__main__":
    main()
