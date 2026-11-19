"""Figure 1 (RQ1): WER per accent group, sorted, with 95% intervals, for the best and the worst model.

    python -m analysis.figure1

Best and worst = lowest and highest WER over all speakers. Also checks whether the ranking of the
accent groups is the same across models: the rank correlation of every model's group WERs with the
best model's, and each model's four hardest groups.

Writes analysis/out/figure1.png and .pdf, and analysis/out/ranking.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import style
from analysis.results import MODELS, OUT, REF, accent_groups, groups, hardest


def rank_correlation(a, b):
    """Spearman correlation: the ordinary correlation of the two rankings."""
    return np.corrcoef(a.rank(), b.rank())[0, 1]


def main():
    tables = {m: groups(m) for m in MODELS}
    overall = {m: t.loc["ALL", "wer"] for m, t in tables.items()}
    best = min(overall, key=overall.get)
    worst = max(overall, key=overall.get)
    print(f"best model {best} ({overall[best]:.1%}), worst model {worst} ({overall[worst]:.1%})")

    # Is the ranking of the groups the same for every model?
    best_wer = accent_groups(tables[best]).wer
    rows = []
    for m, t in tables.items():
        wer = accent_groups(t).wer.loc[best_wer.index]
        rows.append({"model": m, "wer_all": overall[m],
                     "rank_corr_with_best": rank_correlation(wer, best_wer),
                     "four_hardest": ", ".join(hardest(t)),
                     "same_four_as_best": set(hardest(t)) == set(hardest(tables[best]))})
    ranking = pd.DataFrame(rows)
    ranking.round(3).to_csv(OUT / "ranking.csv", index=False)
    print(ranking.round(3).to_string(index=False))

    # The figure: groups sorted by the best model's WER, hardest at the top
    style.apply()
    order = accent_groups(tables[best]).sort_values("wer").index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(style.FULL_WIDTH[0], 0.32 * len(order) + 1.2))
    for m, shift in [(best, 0.12), (worst, -0.12)]:
        t = tables[m].loc[order]
        color = style.series_color(m)
        ax.axvline(t.loc[REF, "wer"], color=color, linewidth=0.9, linestyle="--", zorder=1)
        ax.hlines(y + shift, t.wer_lo, t.wer_hi, color=color, linewidth=1.4, zorder=2)
        ax.scatter(t.wer, y + shift, s=30, color=color, edgecolor=style.SURFACE, linewidth=1.0, zorder=3,
                   label=f"{MODELS[m]} ({overall[m]:.1%} overall)")
        # direct label at the end of the top row's interval (the style asks for it: MMS's colour is light)
        ax.text(t.wer_hi.iloc[-1] + 0.01, y[-1] + shift, MODELS[m], va="center", fontsize=8, color=style.INK_2,
                zorder=4, bbox=dict(facecolor=style.SURFACE, edgecolor="none", pad=1))

    t = tables[best].loc[order]
    labels = [f"{g}  ({n} spk{', anecdotal' if a else ''})" for g, n, a in zip(order, t.speakers, t.anecdotal)]
    ax.set_yticks(y, labels)
    for tick, g in zip(ax.get_yticklabels(), order):
        if g == REF:
            tick.set_fontweight("bold")
            tick.set_color(style.INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, None)
    style.pct(ax, "x")
    ax.set_xlabel("WER, dev and test pooled, with 95% speaker-bootstrap interval\n"
                  "(bold: reference group, dashed line: its WER)")
    ax.set_title("WER per accent group for the best and the worst model", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.2, handletextpad=0.3)
    print("wrote", style.save(fig, "figure1", OUT))


if __name__ == "__main__":
    main()
