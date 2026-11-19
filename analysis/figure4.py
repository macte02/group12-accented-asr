"""Figure 4 (RQ3, scale): WER against Whisper size, the reference group against every accent group,
and the relative gap at every size. Does scale close the gap or only lower every line?

    python -m analysis.figure4

Besides the accent groups, two pooled lines: the four hardest groups (highest WER for large-v3,
the same four for every model, see analysis/out/ranking.csv) and all groups outside the reference.

The change from tiny to large-v3 gets a PAIRED interval: every Whisper size is scored on the same
speakers and pipeline.aggregate uses a fixed seed, so resample i draws the same speakers for every size.
A pooled line sums its groups' resamples (each group is resampled on its own, as in Table 1).

Writes analysis/out/figure4.png and .pdf
       analysis/out/scale.csv          every line at every size: WER, gap in points, relative gap
       analysis/out/scale_summary.csv  per line: the gap at tiny and at large-v3 and how much of it closes
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import style
from analysis.results import HARD, OTHERS, OUT, REF, WHISPER_PARAMS, ci, groups, hardest, line_stats

SIZES = list(WHISPER_PARAMS)


def main():
    hard = hardest(groups("whisper-large-v3"))
    accent = sorted(g for g in groups("whisper-large-v3").index if g not in (REF, "ALL", "OTHERS"))
    lines = {g: [g] for g in accent}
    lines[HARD] = hard
    lines[OTHERS] = ["OTHERS"]

    # WER and gaps of every line at every size, point estimates and bootstrap draws
    tables, gap_draws, rel_draws = [], {}, {}
    first = None
    for m in SIZES:
        table, gap_b, rel_b, speakers = line_stats(m, lines)
        first = first or speakers
        assert speakers == first, "every size must be scored on the same speakers"
        table.insert(1, "params_m", WHISPER_PARAMS[m])
        tables.append(table.rename(columns={"group": "line"}))
        for line in lines:
            gap_draws[m, line] = gap_b[line]
            rel_draws[m, line] = rel_b[line]
    scale = pd.concat(tables)
    OUT.mkdir(parents=True, exist_ok=True)
    scale.round(4).to_csv(OUT / "scale.csv", index=False)

    # How much of each gap goes away from tiny to large-v3
    summary = []
    small, big = SIZES[0], SIZES[-1]
    for line in lines:
        a = scale[(scale.model == small) & (scale.line == line)].iloc[0]
        b = scale[(scale.model == big) & (scale.line == line)].iloc[0]
        change_b = gap_draws[big, line] - gap_draws[small, line]
        rel_change_b = rel_draws[big, line] - rel_draws[small, line]
        row = {
            "line": line, "speakers": a.speakers,
            "gap_tiny": a.abs_gap, "gap_large": b.abs_gap,
            "gap_change": b.abs_gap - a.abs_gap, "gap_change_lo": ci(change_b)[0], "gap_change_hi": ci(change_b)[1],
            "share_closed": np.nan, "share_closed_lo": np.nan, "share_closed_hi": np.nan,
            "rel_gap_tiny": a.rel_gap, "rel_gap_large": b.rel_gap,
            "rel_gap_change": b.rel_gap - a.rel_gap,
            "rel_gap_change_lo": ci(rel_change_b)[0], "rel_gap_change_hi": ci(rel_change_b)[1],
        }
        # share of the tiny gap that is closed, only where the tiny gap is clearly above zero
        if a.abs_gap_lo > 0:
            share_b = 1 - gap_draws[big, line] / gap_draws[small, line]
            row["share_closed"] = 1 - b.abs_gap / a.abs_gap
            row["share_closed_lo"], row["share_closed_hi"] = ci(share_b)
        summary.append(row)
    summary = pd.DataFrame(summary).sort_values("gap_tiny", ascending=False)
    summary.round(4).to_csv(OUT / "scale_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))

    figure(scale, accent, hard)


def spread(values, min_gap):
    """Move label positions apart so no two are closer than min_gap (keeps their order)."""
    order = np.argsort(values)
    pos = np.array(values, dtype=float)[order]
    for _ in range(100):
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < min_gap:
                push = (min_gap - (pos[i] - pos[i - 1])) / 2
                pos[i - 1] -= push
                pos[i] += push
    out = np.empty_like(pos)
    out[order] = pos
    return out


def figure(scale, accent, hard):
    style.apply()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(style.FULL_WIDTH[0], 6.4), sharex=True,
                                      height_ratios=[1, 1.3])
    fig.subplots_adjust(hspace=0.25)
    x = [WHISPER_PARAMS[m] for m in SIZES]

    def line_values(line, col):
        return scale[scale.line == line].set_index("model").loc[SIZES, col]

    def end_labels(ax, labels, values, min_gap, size):
        # label every line at its right end, with a thin leader line where a label had to move
        for label, yv, yl in zip(labels, values, spread(values, min_gap)):
            bold = "pooled" in label or label.startswith("Reference")
            ax.plot([x[-1] * 1.02, x[-1] * 1.09], [yv, yl], color=style.AXIS, linewidth=0.6, clip_on=False)
            ax.text(x[-1] * 1.1, yl, label, va="center", fontsize=size, color=style.INK_2,
                    fontweight="bold" if bold else "normal")

    # Top: WER of every group against size
    ref = line_values(accent[0], "ref_wer")
    top.fill_between(x, line_values(accent[0], "ref_wer_lo"), line_values(accent[0], "ref_wer_hi"),
                     color=style.GRID, linewidth=0)
    for g in accent:
        top.plot(x, line_values(g, "wer"), color=style.AXIS, linewidth=1.0)
    top.plot(x, ref, color=style.INK, linewidth=2.2, marker="o", markersize=4)
    top.plot(x, line_values(HARD, "wer"), color=style.INK, linewidth=1.6, linestyle="--", marker="o", markersize=3)
    top.plot(x, line_values(OTHERS, "wer"), color=style.INK_2, linewidth=1.6, linestyle=":", marker="o", markersize=3)
    top.set_ylim(0, None)
    style.pct(top, "y")
    top.set_ylabel("WER, dev and test pooled")
    top.set_title("WER falls for every accent group as Whisper grows", pad=8)
    names = ["Reference group", HARD, OTHERS]
    ends = [ref.iloc[-1], line_values(HARD, "wer").iloc[-1], line_values(OTHERS, "wer").iloc[-1]]
    end_labels(top, names, ends, 0.035, 7.5)

    # Bottom: relative gap of every group against size (0 = the reference group)
    bottom.fill_between(x, line_values(HARD, "rel_gap_lo"), line_values(HARD, "rel_gap_hi"),
                        color=style.GRID, linewidth=0, alpha=0.6)
    bottom.axhline(0, color=style.INK, linewidth=2.2)
    for g in accent:
        bottom.plot(x, line_values(g, "rel_gap"), color=style.AXIS, linewidth=1.0)
    bottom.plot(x, line_values(HARD, "rel_gap"), color=style.INK, linewidth=1.6, linestyle="--",
                marker="o", markersize=3)
    bottom.plot(x, line_values(OTHERS, "rel_gap"), color=style.INK_2, linewidth=1.6, linestyle=":",
                marker="o", markersize=3)
    style.pct(bottom, "y")
    bottom.set_ylabel("Relative gap to the reference group (0)")
    bottom.set_title("but the relative gap stays about the same", pad=8)
    names = accent + [HARD, OTHERS]
    ends = [line_values(g, "rel_gap").iloc[-1] for g in names]
    end_labels(bottom, names, ends, 0.052, 7)

    bottom.set_xscale("log")
    bottom.set_xticks(x, [f"{m.removeprefix('whisper-')}\n{p}M" for m, p in WHISPER_PARAMS.items()])
    bottom.minorticks_off()
    bottom.set_xlim(x[0] / 1.2, x[-1] * 1.08)
    bottom.set_xlabel(f"Whisper size, parameters (log scale). Bands: 95% speaker-bootstrap intervals.\n"
                      f"Four hardest groups: {', '.join(hard)}", fontsize=7.5)
    print("wrote", style.save(fig, "figure4", OUT))


if __name__ == "__main__":
    main()
