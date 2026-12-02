"""Grafico dell'aggiornamento del template del keystroke sul CMU (Fase 7).

Legge i risultati di scripts/eval_update.py e disegna tre pannelli affiancati:
    FRR             genuini rifiutati, sessione per sessione
    FAR             tentativi dell'attaccante accettati
    contaminazione  quota della finestra del template fatta di campioni dell'attaccante
Una linea per politica (mai, ingenua, prudente) piu' il riferimento "oracolo", che
aggiorna solo con i genuini (impossibile nella realta'). Ogni linea e' la media su 5 semi,
la fascia chiara e' piu' o meno una deviazione standard.

Uso (dalla cartella SecondLook, dopo eval_update.py):
    uv run python experiments/plot_update.py                 (scala fissa, il default)
    uv run python experiments/plot_update.py --update-scale  (variante con scala ricalcolata)
Figure in data/lfw/fig_update_keystroke[_scale].png e, se c'e' results_update_system.json
(scripts/eval_update_system.py), data/lfw/fig_update_system.png con FRR e FAR per politica.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                     # nessuna finestra: si salva su file
import matplotlib.pyplot as plt                           # noqa: E402

# colori della palette di riferimento, in ordine fisso; "mai" e' il riferimento, in grigio scuro
POLICIES = [("never", "mai (template fisso)", "#444444", "-"),
            ("naive", "ingenua (ogni login accettato)", "#f47230", "-"),
            ("cautious", "prudente (solo login sicuri)", "#257de0", "-"),
            ("anchor", "ancora (sicuri e vicini all'originale)", "#6a4ce2", "-"),
            ("anchor_recal", "ancora + ritaratura soglie", "#f2a600", "-"),
            ("oracle", "oracolo (solo genuini, impossibile)", "#00b894", ":")]
SYSTEM = [("never", "mai"), ("naive", "ingenua"), ("cautious", "prudente"), ("anchor", "ancora"),
          ("strict", "severa"), ("naive_recal", "ingenua\n+ ritaratura"),
          ("anchor_recal", "ancora\n+ ritaratura"), ("oracle", "oracolo")]
PANELS = [("FRR", "FRR: genuini rifiutati"), ("FAR", "FAR: attaccante accettato"),
          ("contamination", "contaminazione del template")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def plot(res: dict, out: Path, title: str) -> None:
    sessions = res["settings"]["sessions"]
    mean = res["mean"]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13.5, 4.2))
    for ax, (metric, label) in zip(axes, PANELS):
        for key, name, color, style in POLICIES:
            if key not in mean:                           # JSON vecchi senza questa politica
                continue
            y = [v * 100 for v in mean[key][metric]]
            sd = [v * 100 for v in mean[key][metric + "_sd"]]
            ax.fill_between(sessions, [a - b for a, b in zip(y, sd)], [a + b for a, b in zip(y, sd)],
                            color=color, alpha=0.10, lw=0)
            ax.plot(sessions, y, style, color=color, lw=2, marker="o", ms=4, label=name)
        ax.set_title(label, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("sessione (giorni diversi)", color=MUTED)
        ax.set_ylabel("%", color=MUTED)
        ax.set_xticks(sessions)
        ax.set_ylim(bottom=0)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(out, dpi=150)
    print(f"salvato {out}")


def plot_system(res: dict, out: Path) -> None:
    """Sistema completo: FRR e FAR per politica, con la linea del FAR obiettivo (5%)."""
    mean, sd = res["mean"], res["sd"]
    keys = [(k, n) for k, n in SYSTEM if k in mean]
    x = range(len(keys))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    width = 0.38
    for off, metric, label, color in ((-width / 2, "FRR", "FRR (genuini rifiutati)", "#257de0"),
                                      (width / 2, "FAR", "FAR (sconosciuti accettati)", "#f47230")):
        vals = [mean[k][metric] * 100 for k, _ in keys]
        err = [sd[k][metric] * 100 for k, _ in keys]
        bars = ax.bar([i + off for i in x], vals, width - 0.04, yerr=err, color=color, label=label,
                      error_kw={"ecolor": MUTED, "lw": 1, "capsize": 2})
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, 1.0, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=8, color="white", fontweight="bold")
    for i, (k, _) in enumerate(keys):
        ax.text(i, -6.2, f"contaminati {mean[k]['contaminated']:.1f}", ha="center", fontsize=8, color=MUTED)
    ax.axhline(5, color=INK, lw=1, ls="--")
    ax.text(-0.55, 5.6, "FAR obiettivo 5%", ha="left", fontsize=8.5, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels([n for _, n in keys], fontsize=9)
    ax.set_ylabel("%", color=MUTED)
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    st = res["settings"]
    ax.set_title(f"Sistema completo (volto LFW 1/{st['degrade']} + keystroke CMU, step-up 30%): "
                 f"aggiornamento dei template, media su {len(st['seeds']) * st['orders']} sequenze "
                 f"(ordine dei login FINTO)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=150)
    print(f"salvato {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/lfw")
    parser.add_argument("--update-scale", action="store_true")
    args = parser.parse_args()
    suffix = "_scale" if args.update_scale else ""
    res = json.loads((Path(args.root) / f"results_update_keystroke{suffix}.json").read_text())
    what = "media e variabilità ricalcolate" if args.update_scale else "media aggiornata, variabilità della registrazione"
    title = (f"Aggiornamento del template del keystroke sul CMU ({what}); "
             f"soglie fisse alla registrazione, un attaccante fisso per persona")
    plot(res, Path(args.root) / f"fig_update_keystroke{suffix}.png", title)
    system = Path(args.root) / "results_update_system.json"
    if system.exists() and not args.update_scale:
        plot_system(json.loads(system.read_text()), Path(args.root) / "fig_update_system.png")


if __name__ == "__main__":
    main()
