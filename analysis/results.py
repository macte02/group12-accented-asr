"""Shared bits for role A's tables and figures: model names, reading the per-group results, and
pooling several accent groups into one line."""
import numpy as np
import pandas as pd

from pipeline.aggregate import CONFIG, group_draws, speaker_totals
from pipeline.edacc import ROOT

OUT = ROOT / "analysis" / "out"
REF = CONFIG["reference_group"]

MODELS = {
    "whisper-tiny": "Whisper tiny",
    "whisper-base": "Whisper base",
    "whisper-small": "Whisper small",
    "whisper-medium": "Whisper medium",
    "whisper-large-v3": "Whisper large-v3",
    "wav2vec2-large": "wav2vec 2.0",
    "mms-1b-all": "MMS",
}

# Whisper sizes in millions of parameters
WHISPER_PARAMS = {
    "whisper-tiny": 39,
    "whisper-base": 74,
    "whisper-small": 244,
    "whisper-medium": 769,
    "whisper-large-v3": 1550,
}

HARD = "Four hardest pooled"
OTHERS = "All other groups pooled"
POOLED = {"OTHERS": OTHERS, "ALL": "All speakers"}


def groups(model):
    """Per-group results of one model, dev and test pooled (from pipeline.aggregate <model> all)."""
    return pd.read_csv(ROOT / "scores" / f"{model}.all.groups.csv").set_index("group")


def accent_groups(table):
    """Only the real accent groups: drop the pooled ALL and OTHERS rows."""
    return table.drop(index=list(POOLED))


def hardest(table, n=4):
    """The n accent groups with the highest WER in one model's table."""
    t = accent_groups(table).drop(index=REF)
    return list(t.sort_values("wer", ascending=False).index[:n])


def ci(draws):
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def line_stats(model, lines):
    """WER, CER and the gap to the reference group for "lines" of pooled accent groups, dev and test pooled.

    lines maps a name to a list of accent groups (["OTHERS"] = everyone outside the reference group).
    A line's bootstrap draws are the sum of its groups' draws from pipeline.aggregate, so each group is
    resampled on its own. Returns a table with one row per line, plus each line's draws of the gap in
    points and of the relative gap. The draws of two models line up (same speakers, same seed), so their
    differences give paired intervals.
    """
    spk = speaker_totals(model, "all")
    draws = group_draws(spk)
    ref = spk[spk.accent_group == REF]
    ref_wer = ref.errors.sum() / ref.ref_words.sum()
    ref_cer = ref.char_errors.sum() / ref.ref_chars.sum()
    ref_wer_b = draws[REF][:, 0] / draws[REF][:, 1]
    ref_cer_b = draws[REF][:, 2] / draws[REF][:, 3]

    rows, gap_b, rel_b = [], {}, {}
    for line, names in lines.items():
        if names == ["OTHERS"]:
            s = spk[spk.accent_group != REF]
        else:
            s = spk[spk.accent_group.isin(names)]
        total = sum(draws[g] for g in names)
        wer = s.errors.sum() / s.ref_words.sum()
        cer = s.char_errors.sum() / s.ref_chars.sum()
        wer_b = total[:, 0] / total[:, 1]
        cer_b = total[:, 2] / total[:, 3]
        gap_b[line] = wer_b - ref_wer_b
        rel_b[line] = (wer_b - ref_wer_b) / ref_wer_b
        cer_rel_b = (cer_b - ref_cer_b) / ref_cer_b
        rows.append({
            "model": model, "group": line, "speakers": len(s), "anecdotal": len(s) < CONFIG["min_speakers"],
            "utterances": int(s.utterances.sum()), "minutes": round(s.duration.sum() / 60, 1),
            "ref_words": int(s.ref_words.sum()),
            "wer": wer, "wer_lo": ci(wer_b)[0], "wer_hi": ci(wer_b)[1],
            "ref_wer": ref_wer, "ref_wer_lo": ci(ref_wer_b)[0], "ref_wer_hi": ci(ref_wer_b)[1],
            "abs_gap": wer - ref_wer, "abs_gap_lo": ci(gap_b[line])[0], "abs_gap_hi": ci(gap_b[line])[1],
            "rel_gap": (wer - ref_wer) / ref_wer, "rel_gap_lo": ci(rel_b[line])[0], "rel_gap_hi": ci(rel_b[line])[1],
            "cer": cer, "cer_lo": ci(cer_b)[0], "cer_hi": ci(cer_b)[1],
            "cer_rel_gap": (cer - ref_cer) / ref_cer, "cer_rel_gap_lo": ci(cer_rel_b)[0],
            "cer_rel_gap_hi": ci(cer_rel_b)[1],
        })
    return pd.DataFrame(rows), gap_b, rel_b, spk.speaker.tolist()
