"""Le figure dei risultati sulla nostra raccolta (Fasi 5, 6b e 7).

Uso (dalla cartella SecondLook, dopo scripts/embed_own.py e scripts/eval_own.py):
    uv run python experiments/plot_own.py
Figure in data/own_results/:
    fig_own_phi.png      phi delle risposte giuste e sbagliate, con foto originali e rovinate
    fig_own_stepup.png   quota di step-up contro FRR: il grafico chiave della Fase 6b
    fig_own_zoo.png      la mappa dello zoo, per il volto e per la tastiera
Non contengono foto ne' vettori, solo distanze medie e i codici dei soggetti (s01, s02, ...).
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                     # nessuna finestra: si salva su file
import matplotlib.pyplot as plt                           # noqa: E402
import numpy as np                                        # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_own import LABEL, OUT, RATES, face_distances, first_stage, key_matrix, load_own, per_person  # noqa: E402
from secondlook.eval.zoo import user_stats, yager_dunstone                                             # noqa: E402

BLUE, ORANGE, GREEN, VIOLET = "#257de0", "#f47230", "#00a37a", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CURVES = (("relative", "SRR relative", BLUE), ("threshold", "distanza dalla soglia", GREEN), ("magface", "MagFace", ORANGE))


def clean(ax) -> None:
    """Assi leggeri, uguali in tutte le figure."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.set_axisbelow(True)


def plot_phi(own, results: dict) -> None:
    """Istogramma di phi (relative distance): giuste contro sbagliate, con il confine medio."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(0, 0.8, 33)
    for ax, level in zip(axes, (None, 13)):
        s = first_stage(own, "arcface", level)
        phi, right = s["rel"]["relative"], ~s["unknown"] & (s["candidate"] == s["person"])
        ax.hist(phi[~right], bins, color=ORANGE, alpha=0.75, label=f"risposte sbagliate ({(~right).sum()})")
        ax.hist(phi[right], bins, color=BLUE, alpha=0.7, label=f"risposte giuste ({right.sum()})")
        limit = results["5"][f"arcface_{LABEL[level]}"]["criteria"]["relative"]["critical_mean"]
        ax.axvline(limit, color=INK, ls="--", lw=1.3)
        ax.text(limit + 0.01, ax.get_ylim()[1] * 0.55, f"confine medio\n{limit:.3f}".replace(".", ","), fontsize=9, color=INK)
        ax.set_title(f"Foto di login: {LABEL[level]}", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("φ (relative distance)", color=MUTED)
        ax.legend(frameon=False, fontsize=9)
        clean(ax)
    axes[0].set_ylabel("login", color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "fig_own_phi.png", dpi=150)


def plot_stepup(results: dict) -> None:
    """FRR contro quota di step-up, un riquadro per ogni livello di foto rovinate."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, level in zip(axes, (13, 11, 9)):
        r = results["6b"][f"arcface_{LABEL[level]}"]
        for key, name, color in CURVES:
            c = np.array(r["curves"][key])
            ax.plot(100 * RATES, 100 * c[:, 0], color=color, lw=2.2, label=name)
        for v, text, x, dy, ha, va in ((r["face_only"]["FRR"], "solo volto", 100, 0.8, "right", "bottom"),
                                       (r["always_both"]["FRR"], "sempre entrambi", 0, -0.8, "left", "top")):
            ax.axhline(100 * v, color=MUTED, ls=":", lw=1)
            ax.text(x, 100 * v + dy, f"{text} {100 * v:.1f}%".replace(".", ","), ha=ha, va=va, fontsize=9, color=INK)
        ax.set_ylim(0, 75)
        ax.set_title(f"Foto di login: {LABEL[level]}", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("login con step-up (%)", color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        clean(ax)
    axes[0].set_ylabel("FRR: registrati rifiutati (%)", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig_own_stepup.png", dpi=150)


def plot_zoo(own) -> None:
    """La mappa di Yager e Dunstone: a destra chi somiglia a se stesso, in alto chi somiglia agli altri."""
    dist, pid, gid = face_distances(own, "arcface", 13)
    key, kid = key_matrix(own)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    data = ((axes[0], user_stats(per_person(dist, gid, own.people), pid, own.people), "Volto, login a 13 pixel"),
            (axes[1], user_stats(key, kid, own.people), "Tastiera"))
    colors = {"chameleons": GREEN, "phantoms": VIOLET, "doves": BLUE, "worms": ORANGE}
    for ax, s, title in data:
        g, i = s.genuine, s.impostor
        gl, gh, il, ih = *np.quantile(g, [0.25, 0.75]), *np.quantile(i, [0.25, 0.75])
        px, py = 0.10 * np.ptp(g), 0.12 * np.ptp(i)
        x0, x1, y0, y1 = g.max() + px, g.min() - px, i.max() + py, i.min() - py      # assi rovesciati
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        corners = {"worms": (x0, gh, il, y1), "chameleons": (gl, x1, il, y1),
                   "phantoms": (x0, gh, y0, ih), "doves": (gl, x1, y0, ih)}
        names = {"worms": "VERMI", "chameleons": "CAMALEONTI", "phantoms": "FANTASMI", "doves": "COLOMBE"}
        classes = yager_dunstone(s)
        for k, (a, b, c, d) in corners.items():
            ax.fill_between([a, b], c, d, color=colors[k], alpha=0.12, lw=0)
            top, left = k in ("worms", "chameleons"), k in ("worms", "phantoms")
            ax.text(x0 if left else x1, y1 if top else y0, f" {names[k]} ", ha="left" if left else "right",
                    va="top" if top else "bottom", fontsize=9.5, fontweight="bold", color=INK)
        for u, a, b in zip(s.users, g, i):
            c = next((colors[k] for k, v in classes.items() if u in v), "#a9a9a9")
            ax.scatter(a, b, s=55, color=c, edgecolor="white", zorder=3)
            ax.annotate(u, (a, b), xytext=(5, 4), textcoords="offset points", fontsize=8.5, color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("somiglia a sé stesso →   (distanza media da sé, asse rovesciato)", color=MUTED)
        clean(ax)
    axes[0].set_ylabel("somiglia agli altri →\n(distanza media dagli altri, asse rovesciato)", color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "fig_own_zoo.png", dpi=150)


def main() -> None:
    warnings.filterwarnings("ignore")
    results = json.loads((OUT / "results_own.json").read_text())
    own = load_own()
    plot_phi(own, results)
    plot_stepup(results)
    plot_zoo(own)
    print(f"salvate fig_own_phi.png, fig_own_stepup.png e fig_own_zoo.png in {OUT}")


if __name__ == "__main__":
    main()
