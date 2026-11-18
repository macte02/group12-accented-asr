"""Speakers, utterances and minutes per accent (and per accent group) in dev and test.

    python -m analysis.accent_counts

Writes data/accent_counts.csv and data/group_counts.csv.
"""
import pandas as pd

from pipeline.edacc import ROOT, load_utterances


def counts(utts, key):
    rows = []
    for name, t in utts.groupby(key):
        row = {key: name}
        for split in ["dev", "test"]:
            s = t[t.split == split]
            row[f"{split}_speakers"] = s.speaker.nunique()
            row[f"{split}_utts"] = len(s)
            row[f"{split}_min"] = round(s.duration.sum() / 60, 1)
        row["all_speakers"] = t.speaker.nunique()
        row["all_min"] = round(t.duration.sum() / 60, 1)
        row["l1s"] = ", ".join(sorted(t.l1.unique()))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("test_speakers", ascending=False)


def main():
    utts = load_utterances()
    by_accent = counts(utts, "accent")
    by_group = counts(utts, "accent_group")
    by_accent.to_csv(ROOT / "data" / "accent_counts.csv", index=False)
    by_group.to_csv(ROOT / "data" / "group_counts.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(by_accent.to_string(index=False))
    print()
    print(by_group.drop(columns="l1s").to_string(index=False))


if __name__ == "__main__":
    main()
