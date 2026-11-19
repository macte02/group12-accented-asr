"""Table 4: what the n-gram LM changes, per accent group, on test.

    python -m analysis.lm_effect wav2vec2-large            # test split (the default)
    python -m analysis.lm_effect wav2vec2-large --split dev --no-figure

Needs both models scored on the same split:
    python -m pipeline.score wav2vec2-large test
    python -m pipeline.score wav2vec2-large-lm test

For every reference word, the alignment without the LM and with it say whether the word was right,
substituted or deleted. Comparing the two, word by word:
    fixed       wrong without the LM, right with it
    introduced  right without the LM, wrong with it
    changed     wrong both times, differently (e.g. a different wrong word)
Insertions have no reference word, so they are compared as counts.

A fixed substitution counts as a near-miss when the wrong word was within 2 letters of the right one
("there" -> "their", "cat" -> "cap"): the kind of error an LM is expected to repair.

The WER change has a 95% interval from a PAIRED speaker bootstrap: each resample draws the group's
speakers with replacement and compares the same speakers with and without the LM.

Writes scores/<model>-lm.<split>.effect.csv and figures/lm_effect.<model>.<split>.pdf/.png.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rapidfuzz.distance import Levenshtein

from pipeline.edacc import ROOT, load_utterances

_ALL_CONFIG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
CONFIG = _ALL_CONFIG["scoring"]
LM_MODEL = _ALL_CONFIG["lm"]["acoustic_model"]
NEAR_MISS_MAX_EDITS = 2


def read_align(path):
    with open(path, encoding="utf-8") as f:
        return {row["utt_id"]: row["ops"] for row in map(json.loads, f)}


def ref_positions(ops):
    """One (status, ref_word, hyp_word) per reference word, in order; insertions left out."""
    return [(op, r, h) for op, r, h in ops if op != "insert"]


def compare(base_ops, lm_ops):
    """Word-level transitions between the two alignments of one utterance."""
    a, b = ref_positions(base_ops), ref_positions(lm_ops)
    if [r for _, r, _ in a] != [r for _, r, _ in b]:
        raise ValueError("the two alignments have different reference words")
    c = Counter()
    for (op_a, ref, hyp_a), (op_b, _, hyp_b) in zip(a, b):
        if op_a != "equal" and op_b == "equal":
            c[f"fixed_{op_a[:3]}"] += 1        # fixed_sub / fixed_del
            if op_a == "substitute" and Levenshtein.distance(ref, hyp_a) <= NEAR_MISS_MAX_EDITS:
                c["fixed_near_miss"] += 1
        elif op_a == "equal" and op_b != "equal":
            c[f"introduced_{op_b[:3]}"] += 1
        elif op_a != "equal" and op_b != "equal" and (op_a, hyp_a) != (op_b, hyp_b):
            c["changed"] += 1
    c["ins_base"] = sum(op == "insert" for op, _, _ in base_ops)
    c["ins_lm"] = sum(op == "insert" for op, _, _ in lm_ops)
    return c


TRANSITIONS = ["fixed_sub", "fixed_del", "fixed_near_miss", "introduced_sub", "introduced_del", "changed",
               "ins_base", "ins_lm"]


def per_utterance(model, split, root=ROOT):
    base = pd.read_csv(Path(root) / "scores" / f"{model}.{split}.csv", keep_default_na=False)
    lm = pd.read_csv(Path(root) / "scores" / f"{model}-lm.{split}.csv", keep_default_na=False)
    both = base.merge(lm, on="utt_id", suffixes=("_base", "_lm"))
    if len(both) != len(base) or len(both) != len(lm):
        print(f"NOTE: comparing the {len(both)} utterances scored in both files "
              f"({len(base)} without LM, {len(lm)} with)")
    if (both.ref_norm_base != both.ref_norm_lm).any():
        raise ValueError("references differ between the two score files: rescore both with the same normalizer")
    a_base = read_align(Path(root) / "align" / f"{model}.{split}.jsonl")
    a_lm = read_align(Path(root) / "align" / f"{model}-lm.{split}.jsonl")
    rows = []
    for u in both.utt_id:
        rows.append({"utt_id": u, **{k: compare(a_base[u], a_lm[u]).get(k, 0) for k in TRANSITIONS}})
    trans = pd.DataFrame(rows, columns=["utt_id"] + TRANSITIONS)
    keep = both[["utt_id", "ref_words_base", "errors_base", "errors_lm", "sub_base", "sub_lm", "del_base", "del_lm"]]
    return keep.rename(columns={"ref_words_base": "ref_words"}).merge(trans, on="utt_id")


def paired_bootstrap(spk, rng, n):
    """Relative WER change (with LM vs without) for n resamples of whole speakers."""
    idx = rng.integers(0, len(spk), size=(n, len(spk)))
    base = spk["errors_base"].to_numpy()[idx].sum(axis=1)
    lm = spk["errors_lm"].to_numpy()[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(base > 0, (lm - base) / base, np.nan)


def effect_table(utt, utts, seed=CONFIG["seed"], n_boot=CONFIG["bootstrap_resamples"]):
    data = utt.merge(utts[["utt_id", "speaker", "accent_group"]], on="utt_id")
    counts = ["ref_words", "errors_base", "errors_lm"] + TRANSITIONS
    spk = data.groupby(["accent_group", "speaker"])[counts].sum().reset_index()
    rng = np.random.default_rng(seed)
    rows = []
    for g, t in list(spk.groupby("accent_group")) + [("ALL", spk)]:
        s = t[counts].sum()
        rel = paired_bootstrap(t, rng, n_boot)
        rows.append({
            "group": g,
            "speakers": len(t),
            "anecdotal": len(t) < CONFIG["min_speakers"],
            "ref_words": int(s.ref_words),
            "wer_no_lm": s.errors_base / s.ref_words,
            "wer_lm": s.errors_lm / s.ref_words,
            "abs_change": (s.errors_lm - s.errors_base) / s.ref_words,
            "rel_change": (s.errors_lm - s.errors_base) / s.errors_base if s.errors_base else np.nan,
            "rel_change_lo": np.nanpercentile(rel, 2.5) if np.isfinite(rel).any() else np.nan,
            "rel_change_hi": np.nanpercentile(rel, 97.5) if np.isfinite(rel).any() else np.nan,
            "fixed": int(s.fixed_sub + s.fixed_del),
            "introduced": int(s.introduced_sub + s.introduced_del),
            "fixed_sub": int(s.fixed_sub), "fixed_del": int(s.fixed_del),
            "introduced_sub": int(s.introduced_sub), "introduced_del": int(s.introduced_del),
            "changed": int(s.changed),
            "ins_no_lm": int(s.ins_base), "ins_lm": int(s.ins_lm),
            "near_miss_share_of_fixed_sub": s.fixed_near_miss / s.fixed_sub if s.fixed_sub else np.nan,
        })
    out = pd.DataFrame(rows)
    # Consistency: the error change must equal fixed/introduced words plus the insertion change.
    check = out.introduced - out.fixed + (out.ins_lm - out.ins_no_lm)
    words = out.ref_words
    if not np.allclose(check / words, out.abs_change, atol=1e-9):
        raise AssertionError("transition counts do not add up to the WER change")
    ref_name = CONFIG["reference_group"]
    order = {ref_name: 0, "ALL": 2}
    out = out.assign(_o=out.group.map(lambda g: order.get(g, 1))).sort_values(["_o", "wer_no_lm"]).drop(columns="_o")
    return out.reset_index(drop=True)


def figure(table, model, split, folder=None):
    import matplotlib.pyplot as plt

    from analysis import style

    style.apply()
    t = table[table.group != "ALL"].sort_values("wer_no_lm")
    fig, ax = plt.subplots(figsize=(style.FULL_WIDTH[0], 0.32 * len(t) + 1.0))
    y = np.arange(len(t))
    color = style.series_color(model)
    ax.hlines(y, t.wer_lm, t.wer_no_lm, color=style.GRID, linewidth=2, zorder=1)
    ax.scatter(t.wer_no_lm, y, s=36, facecolor=style.SURFACE, edgecolor=color, linewidth=1.6, zorder=3,
               label="greedy, no LM")
    ax.scatter(t.wer_lm, y, s=36, color=color, edgecolor=style.SURFACE, linewidth=1.2, zorder=4,
               label="beam search with LM")
    labels = [f"{g}  ({n} spk{', anecdotal' if a else ''})" for g, n, a in zip(t.group, t.speakers, t.anecdotal)]
    ax.set_yticks(y, labels)
    for tick, g in zip(ax.get_yticklabels(), t.group):
        if g == CONFIG["reference_group"]:
            tick.set_fontweight("bold")
            tick.set_color(style.INK)
    ax.grid(axis="y", visible=False)
    style.pct(ax, "x")
    ax.set_xlabel(f"WER on {split}  (bold: reference group)")
    allrow = table[table.group == "ALL"].iloc[0]
    verb = "lowers" if allrow.rel_change < 0 else "raises"
    ax.set_title(f"{model}: the LM {verb} WER by {abs(allrow.rel_change):.0%} "
                 f"({allrow.wer_no_lm:.1%} to {allrow.wer_lm:.1%})", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.2, handletextpad=0.3)
    return style.save(fig, f"lm_effect.{model}.{split}", folder or style.FIGURES)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?", default=LM_MODEL)
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--no-figure", action="store_true")
    a = p.parse_args(argv)
    table = effect_table(per_utterance(a.model, a.split), load_utterances())
    out = ROOT / "scores" / f"{a.model}-lm.{a.split}.effect.csv"
    table.round(4).to_csv(out, index=False)
    show = table[["group", "speakers", "wer_no_lm", "wer_lm", "rel_change", "rel_change_lo", "rel_change_hi",
                  "fixed", "introduced", "ins_no_lm", "ins_lm", "near_miss_share_of_fixed_sub"]]
    pd.set_option("display.width", 200)
    print(show.round(3).to_string(index=False))
    print("wrote", out)
    if not a.no_figure:
        print("wrote", figure(table, a.model, a.split))


if __name__ == "__main__":
    main()
