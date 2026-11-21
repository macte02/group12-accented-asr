"""Analyze outside correlates of ASR errors: word rarity/length, utterance length,
conversational/noise tags, and per-speaker variance."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from wordfreq import zipf_frequency

from analysis import style
from analysis.results import HARD, MODELS, OUT, REF, accent_groups, groups, hardest

CORR_MODELS = ["whisper-large-v3", "wav2vec2-large", "mms-1b-all"]


def analyze_word_features(models: list[str], utt_df: pd.DataFrame, hard_groups: list[str]) -> pd.DataFrame:
    """Compute word error rate (sub + del) by Zipf frequency and character length."""
    utt_map = utt_df.set_index("utt_id")["accent_group"].to_dict()
    freq_cache: dict[str, float] = {}
    rows = []

    for model in models:
        records = []
        for split in ("dev", "test"):
            path = Path(f"align/{model}.{split}.jsonl")
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    grp = utt_map.get(rec["utt_id"])
                    if grp is None:
                        continue
                    bucket = (
                        "Reference (US/UK)"
                        if grp == REF
                        else ("Four hardest pooled" if grp in hard_groups else "Other groups")
                    )
                    for op, rw, _ in rec["ops"]:
                        if op == "insert" or not rw:
                            continue
                        if rw not in freq_cache:
                            freq_cache[rw] = zipf_frequency(rw, "en")
                        records.append((bucket, rw, len(rw), freq_cache[rw], int(op != "equal")))

        wdf = pd.DataFrame(records, columns=["bucket", "word", "char_len", "zipf", "is_err"])
        wdf["freq_bin"] = pd.cut(
            wdf["zipf"],
            bins=[-1.0, 3.5, 5.0, 10.0],
            labels=["Rare (<3.5)", "Mid (3.5–5.0)", "Common (>5.0)"],
        )
        wdf["len_bin"] = pd.cut(
            wdf["char_len"],
            bins=[0, 3, 6, 100],
            labels=["Short (1–3)", "Medium (4–6)", "Long (7+)"],
        )

        for feature_type, col in [("word_frequency", "freq_bin"), ("word_length", "len_bin")]:
            agg = (
                wdf.groupby(["bucket", col], observed=False)
                .agg(total_words=("is_err", "count"), word_err_rate=("is_err", "mean"))
                .reset_index()
                .rename(columns={col: "bin"})
            )
            agg["model"] = model
            agg["feature"] = feature_type
            rows.append(agg)

    return pd.concat(rows, ignore_index=True)


def analyze_utterance_and_tags(models: list[str], utt_df: pd.DataFrame, hard_groups: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlate utterance length with WER and compare clean vs tagged utterances."""
    tags = ["<OVERLAP>", "<LAUGH>", "<NO-SPEECH>", "<DTMF>", "<FOREIGN>"]
    utt = utt_df.copy()
    ref_str = utt["reference"].fillna("")
    for t in tags:
        utt[t] = ref_str.str.contains(t, regex=False)
    utt["any_tag"] = utt[tags].any(axis=1)

    corr_rows = []
    tag_rows = []

    for model in models:
        sc = pd.concat(
            [pd.read_csv(f"scores/{model}.{s}.csv") for s in ("dev", "test")],
            ignore_index=True,
        )
        df = utt.merge(sc, on="utt_id", how="inner")
        df["utt_wer"] = df["errors"] / df["ref_words"]

        rho_words, p_words = spearmanr(df["ref_words"], df["utt_wer"])
        rho_dur, p_dur = spearmanr(df["duration"], df["utt_wer"])
        corr_rows.append({
            "model": model,
            "spearman_ref_words_vs_wer": round(float(rho_words), 4),
            "p_words": float(p_words),
            "spearman_duration_vs_wer": round(float(rho_dur), 4),
            "p_duration": float(p_dur),
            "median_wer_short_1to3w": round(float(df[df["ref_words"] <= 3]["utt_wer"].median()), 4),
            "median_wer_long_15plusw": round(float(df[df["ref_words"] >= 15]["utt_wer"].median()), 4),
        })

        for label, mask in [
            ("Clean (no tags)", ~df["any_tag"]),
            ("Any acoustic/speech tag", df["any_tag"]),
            ("Contains <OVERLAP>", df["<OVERLAP>"]),
            ("Contains <LAUGH>", df["<LAUGH>"]),
            ("Contains <FOREIGN> or <DTMF>", df["<FOREIGN>"] | df["<DTMF>"]),
        ]:
            sub = df[mask]
            if sub.empty:
                continue
            tag_rows.append({
                "model": model,
                "condition": label,
                "utterances": len(sub),
                "ref_words": int(sub["ref_words"].sum()),
                "pooled_wer": round(float(sub["errors"].sum() / sub["ref_words"].sum()), 4),
            })

    return pd.DataFrame(corr_rows), pd.DataFrame(tag_rows)


def analyze_speaker_spread(utt_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-speaker pooled WER across all 122 speakers for key models."""
    rows = []
    for model in CORR_MODELS:
        sc = pd.concat(
            [pd.read_csv(f"scores/{model}.{s}.csv") for s in ("dev", "test")],
            ignore_index=True,
        )
        df = utt_df.merge(sc, on="utt_id", how="inner")
        spk = (
            df.groupby(["accent_group", "speaker"], as_index=False)
            .agg(utterances=("utt_id", "count"), ref_words=("ref_words", "sum"), errors=("errors", "sum"))
        )
        spk["speaker_wer"] = spk["errors"] / spk["ref_words"]
        spk["model"] = model
        rows.append(spk)
    return pd.concat(rows, ignore_index=True)


def plot_correlations(word_df: pd.DataFrame, spk_df: pd.DataFrame, order: list[str]) -> None:
    """2-panel figure: (A) Word rarity vs error rate, (B) Per-speaker WER spread by accent."""
    style.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 4.1), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Word frequency bins (Reference vs Four hardest pooled)
    wf = word_df[
        (word_df["feature"] == "word_frequency")
        & (word_df["model"].isin(["whisper-large-v3", "wav2vec2-large"]))
        & (word_df["bucket"].isin(["Reference (US/UK)", "Four hardest pooled"]))
    ]
    bins = ["Rare (<3.5)", "Mid (3.5–5.0)", "Common (>5.0)"]
    x = np.arange(len(bins))

    for model in ["whisper-large-v3", "wav2vec2-large"]:
        color = style.series_color(model)
        for bucket, ls, marker, suffix in [
            ("Reference (US/UK)", "--", "o", " (ref)"),
            ("Four hardest pooled", "-", "s", " (hardest 4)"),
        ]:
            sub = wf[(wf["model"] == model) & (wf["bucket"] == bucket)].set_index("bin").loc[bins]
            ax1.plot(
                x,
                sub["word_err_rate"].to_numpy(),
                linestyle=ls,
                marker=marker,
                color=color,
                label=f"{MODELS[model]}{suffix}",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(bins)
    ax1.set_title("A. Error rate by word frequency")
    ax1.set_ylabel("Word error rate (sub + del)")
    style.pct(ax1, axis="y", decimals=0)
    ax1.legend(loc="upper right", fontsize=7.5)

    # Panel B: Speaker-level WER distribution for Whisper large-v3
    w_spk = spk_df[spk_df["model"] == "whisper-large-v3"]
    labels = [
        "US & Southern British (reference)" if g == REF else ("Middle Eastern *" if g == "Middle Eastern" else g)
        for g in order
    ]
    rng = np.random.default_rng(42)

    for idx, g in enumerate(order):
        vals = w_spk[w_spk["accent_group"] == g]["speaker_wer"].to_numpy()
        jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax2.scatter(
            vals,
            np.full_like(vals, idx, dtype=float) + jitter,
            color=style.series_color("whisper-large-v3"),
            alpha=0.75,
            s=22,
            zorder=3,
        )
        med = float(np.median(vals))
        ax2.plot([med, med], [idx - 0.3, idx + 0.3], color=style.INK, linewidth=1.8, zorder=4)

    ax2.set_yticks(np.arange(len(order)))
    ax2.set_yticklabels(labels)
    ax2.get_yticklabels()[0].set_fontweight("bold")
    ax2.axhspan(-0.45, 0.45, color="#c9c9c9", zorder=0)
    ref_med = float(w_spk[w_spk["accent_group"] == REF]["speaker_wer"].median())
    ax2.axvline(ref_med, color=style.MUTED, linestyle="--", linewidth=1.0, zorder=1)
    ax2.set_xlabel("Speaker WER (bold: reference group; dashed: ref median)")
    ax2.invert_yaxis()
    ax2.set_title("B. Speaker WER spread (Whisper large-v3)")
    ax2.set_xlabel("Speaker WER (vertical tick = median)")
    style.pct(ax2, axis="x", decimals=0)

    fig.tight_layout()
    out_pdf = style.save(fig, "correlations")
    plt.close(fig)
    print(f"Saved figure to {out_pdf} (and .png)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    utt_df = pd.read_csv("data/utterances.csv")

    best_table = groups("whisper-large-v3")
    hard_groups = hardest(best_table)
    others = accent_groups(best_table).drop(index=REF).sort_values("wer").index
    group_order = [REF] + list(others)

    # 1. Word frequency and word length
    word_df = analyze_word_features(CORR_MODELS, utt_df, hard_groups)
    word_df.to_csv(OUT / "correlations_words.csv", index=False)
    print("=== WORD FREQUENCY & LENGTH ERROR RATES (%) ===")
    w_view = word_df[word_df["bucket"].isin(["Reference (US/UK)", "Four hardest pooled"])].copy()
    w_view["word_err_pct"] = (100 * w_view["word_err_rate"]).round(1)
    print(w_view[["model", "feature", "bin", "bucket", "total_words", "word_err_pct"]].to_string(index=False))

    # 2. Utterance length correlations & conversational/noise tags
    corr_df, tag_df = analyze_utterance_and_tags(CORR_MODELS, utt_df, hard_groups)
    corr_df.to_csv(OUT / "correlations_utterance.csv", index=False)
    tag_df.to_csv(OUT / "correlations_tags.csv", index=False)
    print("\n=== UTTERANCE LENGTH CORRELATION ===")
    print(corr_df.to_string(index=False))
    print("\n=== CONVERSATIONAL & NOISE TAG IMPACT (POOLED WER) ===")
    t_view = tag_df.copy()
    t_view["pooled_wer_pct"] = (100 * t_view["pooled_wer"]).round(1)
    print(t_view[["model", "condition", "utterances", "pooled_wer_pct"]].to_string(index=False))

    # 3. Speaker-level WER spread
    spk_df = analyze_speaker_spread(utt_df)
    spk_df.to_csv(OUT / "speaker_wers.csv", index=False)
    spk_summary = (
        spk_df[spk_df["model"] == "whisper-large-v3"]
        .groupby("accent_group")["speaker_wer"]
        .agg(speakers="count", min="min", median="median", max="max")
        .loc[group_order]
    )
    print("\n=== SPEAKER WER SPREAD FOR WHISPER LARGE-V3 (%) ===")
    print((100 * spk_summary).round(1).to_string())

    # 4. Save 2-panel figure
    plot_correlations(word_df, spk_df, group_order)


if __name__ == "__main__":
    main()