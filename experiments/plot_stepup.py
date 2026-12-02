"""Grafico chiave del progetto: secondi controlli contro errore finale (Fase 6b, Domanda 2).

Legge i risultati di scripts/eval_stepup.py e disegna, per ogni metodo del volto, una
figura con:
    colonne   le foto di login: originali e degradate (risoluzione 1/8, 1/10, 1/12)
    righe     criteri sulle DISTANZE dalla gallery (SRR relative e density, margine,
              distanza dalla soglia, Weibull) e criteri sulla sola FOTO (SP, SI, SY, MagFace)
    asse x    quota di login a cui si chiede il keystroke (sul test)
    asse y    FRR finale sul test, con il FAR fissato sul tuning (5%)
    punti     i due riferimenti: "solo volto" (mai keystroke) e "sempre entrambi"
Una curva migliore scende piu' in fretta: errore basso chiedendo il keystroke a pochi.
Ogni curva e' la MEDIA su 5 semi (5 scelte casuali di persone); la fascia chiara e' piu' o
meno una deviazione standard della FRR: dove le fasce di due stimatori si sovrappongono, la
differenza tra loro non e' affidabile.

Uso (dalla cartella SecondLook, dopo eval_stepup.py):
    uv run python experiments/plot_stepup.py
Figure in data/lfw/fig_stepup_<metodo>.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                     # nessuna finestra: si salva su file
import matplotlib.pyplot as plt                           # noqa: E402

LEVELS = {1: "foto di login originali", 8: "risoluzione 1/8 (volto ~13 px)",
          10: "risoluzione 1/10 (volto ~11 px)", 12: "risoluzione 1/12 (volto ~9 px)"}
# colori della palette di riferimento, in ordine fisso; ogni stimatore ha sempre lo stesso colore
FAMILIES = {
    "criteri sulle distanze dalla gallery": [
        ("relative", "SRR relative distance", "#257de0"), ("density", "SRR density ratio", "#f47230"),
        ("margin", "margine top-1/top-2", "#00b894"), ("threshold", "distanza dalla soglia", "#f2a600"),
        ("weibull", "Weibull", "#ee7fac")],
    "criteri sulla sola foto": [
        ("sp", "qualità SP (posa)", "#008a17"), ("si", "qualità SI (luce)", "#6a4ce2"),
        ("sy", "qualità SY (simmetria)", "#ec4647"), ("magface", "MagFace (incertezza appresa)", "#444444")],
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load(root: Path, method: str) -> dict:
    """I risultati di eval_stepup per ogni livello disponibile: {livello: risultati}."""
    out = {}
    for level in LEVELS:
        path = root / f"results_stepup_{method}{'' if level == 1 else f'_degrade{level}'}.json"
        if path.exists():
            out[level] = json.loads(path.read_text())
    return out


def plot(results: dict, method: str, out: Path) -> None:
    """Una figura: righe = famiglie di criteri, colonne = livelli di degradazione."""
    levels = sorted(results)
    fig, axes = plt.subplots(len(FAMILIES), len(levels), figsize=(4.2 * len(levels), 7.6),
                             sharex=True, squeeze=False)
    for row, (family, members) in enumerate(FAMILIES.items()):
        for col, level in enumerate(levels):
            ax, res = axes[row][col], results[level]
            mean = res["mean"]
            for key, label, color in members:
                pts = mean["curves"][key]
                x = [p["step_up_rate"] * 100 for p in pts]
                y = [p["FRR"] * 100 for p in pts]
                sd = [p["FRR_sd"] * 100 for p in pts]
                ax.fill_between(x, [a - b for a, b in zip(y, sd)], [a + b for a, b in zip(y, sd)],
                                color=color, alpha=0.10, lw=0)
                ax.plot(x, y, color=color, lw=2, label=label, solid_capstyle="round")
            ref = mean["references"]
            ax.plot(0, ref["face_only"]["FRR"] * 100, "o", ms=9, mfc="white", mec=INK, mew=1.8,
                    label="solo volto", zorder=5)
            ax.plot(100, ref["always_both"]["FRR"] * 100, "s", ms=8, color=INK, label="sempre entrambi", zorder=5)
            ax.set_xlim(-4, 104)
            ax.set_ylim(0, max(5.0, ax.get_ylim()[1]))       # FRR tutta a 0: asse comunque 0-5%
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=9)
            if row == 0:
                ax.set_title(LEVELS[level], fontsize=11, color=INK)
            if col == 0:
                ax.set_ylabel(f"{family}\nFRR sul test (%)", fontsize=10, color=INK)
            if row == len(FAMILIES) - 1:
                ax.set_xlabel("login con keystroke (%)", fontsize=10, color=INK)
        axes[row][-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)
    first = results[levels[0]]
    far = first["per_seed"][0]["settings"]["target_far"]
    fig.suptitle(f"{method}: secondi controlli contro errore finale (FAR fissato al {far:.0%} sul tuning; "
                 f"media su {first['mean']['n_seeds']} semi; dati provvisori LFW + CMU)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/lfw")
    parser.add_argument("--methods", nargs="+", default=["arcface", "lbp"])
    args = parser.parse_args()
    root = Path(args.root)
    for m in args.methods:
        results = load(root, m)
        if not results:
            print(f"{m}: nessun risultato, esegui prima scripts/eval_stepup.py")
            continue
        out = root / f"fig_stepup_{m}.png"
        plot(results, m, out)
        print(f"salvato {out} (livelli: {sorted(results)})")


if __name__ == "__main__":
    main()
