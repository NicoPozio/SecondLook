"""Sceglie le soglie della demo e le salva in un file (Fase 8).

USO (dalla cartella SecondLook, dopo scripts/embed_own.py)
    uv run python scripts/calibrate_demo.py          (circa un minuto)

QUALI LOGIN SI USANO
    i login della sessione 2 dei 18, letti due volte (registrato e sconosciuto), come in Fase 6b,
    in due versioni: foto normali (360) e foto rovinate, volto a 13 pixel (360)

COSA SCEGLIE, in ordine
    1. phi_bar    solo sulle foto NORMALI: e' il confine che bilancia i due errori (critical_phi).
                  Una foto rovinata avvicina il primo e il secondo candidato, quindi phi scende e
                  lo step-up scatta: e' il comportamento che vogliamo mostrare
    2. t_volto    su tutti gli sconosciuti: col solo volto ne entrerebbe al massimo il 5%
    3. w          il peso del volto che rifiuta meno registrati (choose_w)
    4. t_fuso     su tutti gli sconosciuti: nel sistema intero ne entra al massimo il 5%

NON E' UNA MISURA
    Per la demo si usano tutte e 18 le persone, quindi i conteggi "sugli stessi login" sono
    ottimisti. Per avere un'idea onesta si ripete tutto 200 volte: soglie su 9 persone, conteggi
    sulle altre 9. I risultati della relazione restano quelli di scripts/eval_own.py.

COSA SCRIVE
    data/demo/thresholds.json

MAPPA DELLE CHIAMATE
    main -> load_logins -> eval_own.logins
    main -> calibrate -> critical_phi, threshold_at_far, choose_w, tune_policy
    main -> rates -> srr, decide, outcomes
"""

from __future__ import annotations

import numpy as np

from eval_own import Own, load_own, logins, splits
from secondlook import REPO_ROOT
from secondlook.fusion.config import TAU, LoginConfig
from secondlook.fusion.normalize import fit
from secondlook.fusion.stepup import decide, outcomes
from secondlook.fusion.tuning import TARGET_FAR, choose_w, threshold_at_far, tune_policy
from secondlook.reliability.srr import critical_phi, srr

CONFIG_FILE = REPO_ROOT / "data" / "demo" / "thresholds.json"
KINDS = {"normali": None, "rovinate": 13}            # nome -> larghezza del volto in pixel


def load_logins(own: Own) -> dict:
    """I 720 login (360 con foto normali, 360 rovinate) in array paralleli."""
    parts = []
    for kind, level in KINDS.items():
        lg = logins(own, "arcface", level)
        d = {k: lg[k] for k in ("person", "unknown", "true", "candidate", "d1", "s_key")}
        d["phi"] = lg["s1"]["rel"]["relative"][lg["idx"]]
        d["kind"] = np.full(len(d["d1"]), kind)
        parts.append(d)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    d["right"] = np.array([t is not None and t == c for t, c in zip(d["true"], d["candidate"])])
    return d


def take(d: dict, mask: np.ndarray) -> dict:
    """Solo i login scelti da mask."""
    return {k: v[mask] for k, v in d.items()}


def calibrate(d: dict, target: float = TARGET_FAR) -> LoginConfig:
    """I 4 passi descritti in cima al file, sui login dati."""
    normal = take(d, d["kind"] == "normali")
    phi_bar, _, _ = critical_phi(normal["phi"][normal["right"]], normal["phi"][~normal["right"]])
    d1, s_key, unknown = d["d1"], d["s_key"], d["unknown"]
    nf, nk = fit("minmax", d1), fit("minmax", s_key)
    t_face = threshold_at_far(d1[unknown], target)
    w = choose_w(d1, s_key, unknown, d["true"], d["candidate"], t_face, nf, nk, target)
    policy = tune_policy(TAU, d1, s_key, srr(d["phi"], phi_bar), unknown, t_face, nf, nk, w, target)
    return LoginConfig(phi_bar, policy)


def rates(d: dict, config: LoginConfig) -> dict:
    """Come va il login con quelle soglie, separando foto normali e rovinate (quote da 0 a 1)."""
    out = {}
    for kind in KINDS:
        x = take(d, d["kind"] == kind)
        entered, stepped = decide(x["candidate"], x["d1"], srr(x["phi"], config.phi_bar), x["s_key"], config.policy)
        o = outcomes(entered, x["true"], stepped)
        known = ~x["unknown"]
        out[kind] = {"step_up_registrati": o["step_up_rate_genuine"],
                     "registrati_entrano": 1 - o["FRR"],
                     "entrano_dopo_step_up": float(np.mean((entered == x["true"])[known & stepped])) if (known & stepped).any() else float("nan"),
                     "step_up_sconosciuti": o["step_up_rate_unknown"],
                     "sconosciuti_entrano": o["FAR"]}
    return out


def intruders(d: dict, config: LoginConfig) -> dict:
    """Gli sconosciuti che entrano: {(chi, scambiato per): quante volte}."""
    entered, _ = decide(d["candidate"], d["d1"], srr(d["phi"], config.phi_bar), d["s_key"], config.policy)
    out: dict = {}
    for p, u, e in zip(d["person"], d["unknown"], entered):
        if u and e is not None:
            out[str(p), str(e)] = out.get((str(p), str(e)), 0) + 1
    return out


def show(title: str, r: dict) -> None:
    print(f"\n{title}")
    print(f"  {'':34}{'foto normali':>14}{'foto rovinate':>15}")
    for key in r["normali"]:
        print(f"  {key.replace('_', ' '):34}{r['normali'][key]:>14.1%}{r['rovinate'][key]:>15.1%}")


def main() -> None:
    own = load_own()
    if not {None, 13} <= set(own.face):
        raise SystemExit("mancano i vettori delle foto: prima lanciare scripts/embed_own.py")
    d = load_logins(own)
    config = calibrate(d)
    same = rates(d, config)

    runs = []
    for tuning in splits(own.people):
        tun = np.isin(d["person"], list(tuning))
        runs.append(rates(take(d, ~tun), calibrate(take(d, tun))))
    honest = {k: {m: float(np.nanmean([r[k][m] for r in runs])) for m in same[k]} for k in KINDS}

    config.info = {"persone": len(own.people), "FAR_scelto": TARGET_FAR, "stessi_login": same, "200_divisioni": honest}
    config.save(CONFIG_FILE)
    c = LoginConfig.load(CONFIG_FILE)
    p = c.policy
    print(f"phi_bar   {c.phi_bar:.3f}    sotto o uguale: step-up")
    print(f"t_volto   {p.t_face:.3f}    decide il solo volto: entra se d1 <= t_volto")
    print(f"w         {p.w:.1f}      peso del volto nella fusione")
    print(f"t_fuso    {p.t_fused:.3f}    decide la fusione: entra se S_fuso <= t_fuso")
    print(f"min-max   volto {p.norm_face.a:.3f} - {p.norm_face.b:.3f}   keystroke {p.norm_key.a:.0f} - {p.norm_key.b:.0f}")
    show("sugli stessi login (ottimista)", same)
    show("su persone non usate per le soglie, media di 200 divisioni", honest)
    print("\nsconosciuti che entrano (chi -> scambiato per)")
    for (who, asked), n in sorted(intruders(d, c).items(), key=lambda x: -x[1]):
        print(f"  {who} -> {asked}   {n} volte")
    print(f"\nsalvate in {CONFIG_FILE.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
