"""Break down WER into Substitutions, Deletions, and Insertions across accent groups."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import style
from analysis.results import HARD, MODELS, OUT, REF, accent_groups, groups, hardest

KEY_MODELS = ["whisper-large-v3", "whisper-small", "wav2vec2-large", "mms-1b-all"]
LM_PAIRS = [
    ("wav2vec2-large", "wav2vec2-large-lm"),
    ("mms-1b-all", "mms-1b-all-lm"),
]


def scan_alignment_artifacts(model: str, splits: tuple[str, ...]) -> pd.DataFrame:
    """Count disfluency repeat deletions and short-clip hallucinations from align/*.jsonl."""
    rows = []
    for split in splits:
        path = Path(f"align/{model}.{split}.jsonl")
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                ops = rec["ops"]
                ref_seq = [(op, rw) for op, rw, _ in ops if op != "insert"]
                n_ref = len(ref_seq)
                n_ins = sum(1 for op, _, _ in ops if op == "insert")

                # Repeated-word deletion (e.g. "i i" -> "i")
                disf_del = 0
                for i, (op, rw) in enumerate(ref_seq):
                    if op == "delete":
                        prev_same = i > 0 and ref_seq[i - 1][1] == rw
                        next_same = i + 1 < n_ref and ref_seq[i + 1][1] == rw
                        if prev_same or next_same:
                            disf_del += 1

                # Hallucination burst on very short utterances (<=2 ref words, >=4 inserted)
                halluc_ins = n_ins if (n_ref <= 2 and n_ins >= 4) else 0

                rows.append({
                    "utt_id": rec["utt_id"],
                    "disfluency_del": disf_del,
                    "hallucination_ins": halluc_ins,
                })
    return pd.DataFrame(rows)


def load_model_scores(model: str, splits: tuple[str, ...], utt_df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for split in splits:
        p = Path(f"scores/{model}.{split}.csv")
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        return pd.DataFrame()
    sc = pd.concat(parts, ignore_index=True)
    art = scan_alignment_artifacts(model, splits)
    if not art.empty:
        sc = sc.merge(art, on="utt_id", how="left")
    else:
        sc["disfluency_del"] = 0
        sc["hallucination_ins"] = 0
    return utt_df.merge(sc, on="utt_id", how="inner")


def summarize_sdi(df: pd.DataFrame, model: str, hard_groups: list[str]) -> pd.DataFrame:
    """Aggregate S/D/I counts and per-100-word rates per accent group + pooled rows."""
    buckets = [(g, gdf) for g, gdf in df.groupby("accent_group")]
    buckets.append((HARD, df[df["accent_group"].isin(hard_groups)]))
    buckets.append(("All groups", df))

    rows = []
    for group_name, gdf in buckets:
        rw = int(gdf["ref_words"].sum())
        s = int(gdf["sub"].sum())
        d = int(gdf["del"].sum())
        ins = int(gdf["ins"].sum())
        err = s + d + ins
        disf = int(gdf["disfluency_del"].sum())
        halluc = int(gdf["hallucination_ins"].sum())

        rows.append({
            "model": model,
            "group": group_name,
            "speakers": int(gdf["speaker"].nunique()),
            "ref_words": rw,
            "wer": err / rw,
            "sub_rate": s / rw,
            "del_rate": d / rw,
            "ins_rate": ins / rw,
            "sub_share": s / err if err else 0.0,
            "del_share": d / err if err else 0.0,
            "ins_share": ins / err if err else 0.0,
            "disfluency_del_pct_of_del": (disf / d) if d else 0.0,
            "halluc_ins_pct_of_ins": (halluc / ins) if ins else 0.0,
        })
    return pd.DataFrame(rows)


def plot_error_types(summary_df: pd.DataFrame, order: list[str]) -> None:
    """3-panel horizontal dot/bar chart comparing Sub, Del, and Ins rates across models."""
    style.apply()
    plot_models = ["whisper-large-v3", "wav2vec2-large", "mms-1b-all"]
    labels = [
            "US & Southern British (reference)" if g == REF else ("Middle Eastern *" if g == "Middle Eastern" else g)
            for g in order
        ]
    y = np.arange(len(order))

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 4.3), sharey=True)
    panels = [
        ("sub_rate", "Substitutions"),
        ("del_rate", "Deletions"),
        ("ins_rate", "Insertions"),
    ]

    for ax, (col, title) in zip(axes, panels):
        for m in plot_models:
            sub = summary_df[summary_df["model"] == m].set_index("group").loc[order]
            ax.plot(
                sub[col].to_numpy(),
                y,
                marker="o",
                linestyle="-",
                linewidth=1.2,
                markersize=5,
                color=style.series_color(m),
                label=MODELS[m],
            )
        ax.set_title(title)
        style.pct(ax, axis="x", decimals=0)
        ax.invert_yaxis()

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    for ax in axes:
        ax.axhspan(-0.45, 0.45, color="#c9c9c9", zorder=0)
    axes[0].set_xlabel("Errors per reference word")
    axes[1].set_xlabel("Errors per reference word")
    axes[2].set_xlabel("Errors per reference word")
    axes[2].legend(loc="lower right")

    fig.tight_layout()
    out_pdf = style.save(fig, "error_types")
    plt.close(fig)
    print(f"Saved figure to {out_pdf} (and .png)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    utt_df = pd.read_csv("data/utterances.csv")

    best_table = groups("whisper-large-v3")
    hard_groups = hardest(best_table)
    others = accent_groups(best_table).drop(index=REF).sort_values("wer").index
    group_order = [REF] + list(others)

    # 1. Pooled dev + test S/D/I breakdown across all 7 models
    all_summaries = []
    for m in MODELS:
        df_m = load_model_scores(m, ("dev", "test"), utt_df)
        if not df_m.empty:
            all_summaries.append(summarize_sdi(df_m, m, hard_groups))

    sdi_all = pd.concat(all_summaries, ignore_index=True)
    sdi_all.to_csv(OUT / "error_types_all.csv", index=False)

    print("=== POOLED (ALL GROUPS) ERROR BREAKDOWN ===")
    pooled_view = sdi_all[sdi_all["group"].isin([REF, HARD, "All groups"]) & sdi_all["model"].isin(KEY_MODELS)].copy()
    for c in ("wer", "sub_rate", "del_rate", "ins_rate", "disfluency_del_pct_of_del", "halluc_ins_pct_of_ins"):
        pooled_view[c] = (100 * pooled_view[c]).round(1)
    print(pooled_view[["model", "group", "wer", "sub_rate", "del_rate", "ins_rate",
                       "disfluency_del_pct_of_del", "halluc_ins_pct_of_ins"]].to_string(index=False))

    # 2. Test-only S/D/I shift from adding the 4-gram LM
    lm_rows = []
    for base_m, lm_m in LM_PAIRS:
        df_base = load_model_scores(base_m, ("test",), utt_df)
        df_lm = load_model_scores(lm_m, ("test",), utt_df)
        if df_base.empty or df_lm.empty:
            continue
        s_base = summarize_sdi(df_base, base_m, hard_groups).set_index("group")
        s_lm = summarize_sdi(df_lm, lm_m, hard_groups).set_index("group")
        for g in [REF, HARD, "All groups"]:
            lm_rows.append({
                "base_model": base_m,
                "group": g,
                "wer_before": round(100 * s_base.loc[g, "wer"], 1),
                "wer_after": round(100 * s_lm.loc[g, "wer"], 1),
                "sub_delta_pts": round(100 * (s_lm.loc[g, "sub_rate"] - s_base.loc[g, "sub_rate"]), 2),
                "del_delta_pts": round(100 * (s_lm.loc[g, "del_rate"] - s_base.loc[g, "del_rate"]), 2),
                "ins_delta_pts": round(100 * (s_lm.loc[g, "ins_rate"] - s_base.loc[g, "ins_rate"]), 2),
            })

    if lm_rows:
        lm_df = pd.DataFrame(lm_rows)
        lm_df.to_csv(OUT / "error_types_lm_test.csv", index=False)
        print("\n=== 4-GRAM LM ERROR-TYPE REDUCTION ON TEST (PERCENTAGE POINTS) ===")
        print(lm_df.to_string(index=False))

    # 3. Plot S/D/I rates across the 13 accent groups
    plot_error_types(sdi_all, group_order)


if __name__ == "__main__":
    main()