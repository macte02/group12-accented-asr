"""Group-level WER/CER with speaker-bootstrap confidence intervals and the relative gap.

    python -m pipeline.aggregate whisper-small all

Split is dev, test, or all. "all" pools dev and test (no speaker is in both): it doubles the speakers
for the model comparison, which tunes nothing on dev. Anything tuned on dev (the LM weight) is
reported on test only.

Reads scores/<model>.<split>.csv and data/utterances.csv, writes scores/<model>.<split>.groups.csv.

Group WER = total errors / total reference words (never an average of utterance WERs).
Intervals: 1,000 resamples of speakers with replacement inside each group, 95% percentile interval.
Relative gap = (group WER - reference WER) / reference WER, with the reference group's speakers
resampled in the same draw, so its interval includes the uncertainty of both groups.
The same for the absolute gap in WER points (abs_gap) and the relative gap in CER (cer_rel_gap).
Besides the accent groups there are two pooled rows: ALL (every speaker) and OTHERS (every speaker
outside the reference group, i.e. "accented speakers" as one group).
"""
import sys

import numpy as np
import pandas as pd
import yaml

from pipeline.edacc import ROOT, load_utterances

CONFIG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["scoring"]
COUNTS = ["ref_words", "errors", "sub", "del", "ins", "ref_chars", "char_errors"]


def speaker_totals(model, split):
    splits = ["dev", "test"] if split == "all" else [split]
    scores = pd.concat([pd.read_csv(ROOT / "scores" / f"{model}.{s}.csv") for s in splits])
    utts = load_utterances()[["utt_id", "speaker", "accent_group", "duration"]]
    scores = scores.merge(utts, on="utt_id")
    per_speaker = scores.groupby(["accent_group", "speaker"])[COUNTS + ["duration"]].sum()
    per_speaker["utterances"] = scores.groupby(["accent_group", "speaker"]).size()
    return per_speaker.reset_index()


def bootstrap(spk, rng, n):
    """n resampled (errors, words, char_errors, chars) sums for one group's speaker table."""
    idx = rng.integers(0, len(spk), size=(n, len(spk)))
    cols = spk[["errors", "ref_words", "char_errors", "ref_chars"]].to_numpy()
    return cols[idx].sum(axis=1)  # shape (n, 4)


def pooled_groups(spk):
    """Each accent group, then ALL (every speaker) and OTHERS (every speaker outside the reference group)."""
    groups = list(spk.groupby("accent_group")) + [("ALL", spk)]
    others = spk[spk.accent_group != CONFIG["reference_group"]]
    if len(others) < len(spk):
        groups.append(("OTHERS", others))
    return groups


def group_draws(spk):
    """Bootstrap draws for every group in pooled_groups(spk). The seed is fixed, so two models scored
    on the same speakers get the same resamples: their draws are paired."""
    rng = np.random.default_rng(CONFIG["seed"])
    n = CONFIG["bootstrap_resamples"]
    return {g: bootstrap(t, rng, n) for g, t in pooled_groups(spk)}


def aggregate(model, split):
    spk = speaker_totals(model, split)
    ref_name = CONFIG["reference_group"]
    draws = group_draws(spk)

    rows = []
    for g, t in pooled_groups(spk):
        tot = t[COUNTS + ["duration", "utterances"]].sum()
        d = draws[g]
        wer_b, cer_b = d[:, 0] / d[:, 1], d[:, 2] / d[:, 3]
        row = {
            "group": g,
            "speakers": len(t),
            "anecdotal": len(t) < CONFIG["min_speakers"],
            "utterances": int(tot.utterances),
            "minutes": round(tot.duration / 60, 1),
            "ref_words": int(tot.ref_words),
            "wer": tot.errors / tot.ref_words,
            "wer_lo": np.percentile(wer_b, 2.5), "wer_hi": np.percentile(wer_b, 97.5),
            "cer": tot.char_errors / tot.ref_chars,
            "cer_lo": np.percentile(cer_b, 2.5), "cer_hi": np.percentile(cer_b, 97.5),
            "sub_rate": tot["sub"] / tot.ref_words,
            "del_rate": tot["del"] / tot.ref_words,
            "ins_rate": tot["ins"] / tot.ref_words,
        }
        rows.append(row)
    out = pd.DataFrame(rows)

    if ref_name in draws:
        ref = out[out.group == ref_name].iloc[0]
        ref_wer = draws[ref_name][:, 0] / draws[ref_name][:, 1]
        ref_cer = draws[ref_name][:, 2] / draws[ref_name][:, 3]
        out["abs_gap"] = out.wer - ref.wer
        out["rel_gap"] = out.abs_gap / ref.wer
        out["cer_rel_gap"] = (out.cer - ref.cer) / ref.cer
        intervals = {"abs_gap": [], "rel_gap": [], "cer_rel_gap": []}
        for g in out.group:
            wer_b = draws[g][:, 0] / draws[g][:, 1]
            cer_b = draws[g][:, 2] / draws[g][:, 3]
            intervals["abs_gap"].append(wer_b - ref_wer)
            intervals["rel_gap"].append((wer_b - ref_wer) / ref_wer)
            intervals["cer_rel_gap"].append((cer_b - ref_cer) / ref_cer)
        for name, gap_draws in intervals.items():
            out[name + "_lo"] = [np.percentile(b, 2.5) for b in gap_draws]
            out[name + "_hi"] = [np.percentile(b, 97.5) for b in gap_draws]
    else:
        print(f"WARNING: reference group '{ref_name}' not in the scored data, no gaps computed")

    out = out.sort_values("wer").round(4)
    out.to_csv(ROOT / "scores" / f"{model}.{split}.groups.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(aggregate(sys.argv[1], sys.argv[2]).to_string(index=False))
