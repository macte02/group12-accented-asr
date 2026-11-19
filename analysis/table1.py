"""Table 1 (RQ1): WER and CER per model and accent group, dev and test pooled.

    python -m analysis.table1

Every number comes with its 95% speaker-bootstrap interval, and every absolute number has the
relative gap to the reference group beside it. Needs `python -m pipeline.aggregate <model> all`
for all 7 models first.

Writes analysis/out/table1.csv (every number, one row per model and group)
       analysis/out/table1.md  (a summary table for the report, then one detailed table per model)
"""
import pandas as pd

from analysis.results import HARD, MODELS, OUT, POOLED, REF, accent_groups, groups, hardest, line_stats

COLUMNS = ["speakers", "anecdotal", "utterances", "minutes", "ref_words",
           "wer", "wer_lo", "wer_hi", "abs_gap", "abs_gap_lo", "abs_gap_hi",
           "rel_gap", "rel_gap_lo", "rel_gap_hi",
           "cer", "cer_lo", "cer_hi", "cer_rel_gap", "cer_rel_gap_lo", "cer_rel_gap_hi"]


def row_order(best):
    """Reference group first, then the accent groups from lowest to highest WER of the best model,
    then the pooled rows."""
    others = accent_groups(best).drop(index=REF).sort_values("wer").index
    return [REF] + list(others) + [HARD] + list(POOLED)


def name(group, row):
    label = POOLED.get(group, group)
    if group == REF:
        label += " (reference)"
    if row.anecdotal:
        label += " *"
    return label


def pct(x):
    return f"{100 * x:.1f}"


def gap(x):
    return f"{100 * x:+.0f}%"


def interval(lo, hi):
    return f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def gap_interval(lo, hi):
    return f"[{100 * lo:+.0f}, {100 * hi:+.0f}]"


def main():
    tables = {m: groups(m) for m in MODELS}
    order = row_order(tables["whisper-large-v3"])

    # one more row: the four hardest groups (highest WER for large-v3) pooled
    hard = hardest(tables["whisper-large-v3"])
    for m in MODELS:
        extra = line_stats(m, {HARD: hard})[0].set_index("group")[COLUMNS]
        tables[m] = pd.concat([tables[m], extra])

    rows = []
    for m, t in tables.items():
        for g in order:
            rows.append({"model": m, "group": g, **t.loc[g, COLUMNS].to_dict()})
    full = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT / "table1.csv", index=False)

    lines = ["# Table 1: WER and CER per model and accent group", "",
             "EdAcc dev and test pooled (122 speakers). WER and CER in %. "
             "Relative gap = (group WER - reference WER) / reference WER. "
             "Intervals are 95% speaker-bootstrap intervals (1,000 resamples). "
             "\\* = fewer than 4 speakers, anecdotal. "
             f"{HARD} = the four groups with the highest WER for Whisper large-v3 ({', '.join(hard)}).", "",
             "## Summary: WER (relative gap)", ""]
    best = tables["whisper-large-v3"]
    header = "| Group | Speakers | " + " | ".join(MODELS.values()) + " |"
    lines += [header, "|" + " --- |" * (len(MODELS) + 2)]
    for g in order:
        cells = [f"{pct(t.loc[g, 'wer'])} ({gap(t.loc[g, 'rel_gap'])})" for t in tables.values()]
        lines.append(f"| {name(g, best.loc[g])} | {best.loc[g, 'speakers']} | " + " | ".join(cells) + " |")

    for m, t in tables.items():
        lines += ["", f"## {MODELS[m]}", "",
                  "| Group | Speakers | WER | 95% interval | Gap, points | Relative gap | 95% interval "
                  "| CER | 95% interval | CER relative gap | 95% interval |",
                  "|" + " --- |" * 11]
        for g in order:
            r = t.loc[g]
            lines.append(
                f"| {name(g, r)} | {r.speakers} | {pct(r.wer)} | {interval(r.wer_lo, r.wer_hi)} "
                f"| {100 * r.abs_gap:+.1f} | {gap(r.rel_gap)} | {gap_interval(r.rel_gap_lo, r.rel_gap_hi)} "
                f"| {pct(r.cer)} | {interval(r.cer_lo, r.cer_hi)} "
                f"| {gap(r.cer_rel_gap)} | {gap_interval(r.cer_rel_gap_lo, r.cer_rel_gap_hi)} |")

    (OUT / "table1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "table1.csv", "and", OUT / "table1.md")


if __name__ == "__main__":
    main()
