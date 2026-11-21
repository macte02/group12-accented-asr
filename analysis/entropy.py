"""Compute inter- and intra-accent Shannon & Renyi entropy for EdAcc."""

from pathlib import Path
import numpy as np
import pandas as pd


def shannon_entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    pos = counts[counts > 0]
    if pos.size == 0:
        return 0.0
    p = pos / pos.sum()
    return float(-np.sum(p * np.log2(p)))


def renyi_entropy(counts: np.ndarray, alpha: float) -> float:
    if np.isclose(alpha, 1.0):
        return shannon_entropy(counts)
    counts = np.asarray(counts, dtype=float)
    pos = counts[counts > 0]
    if pos.size == 0:
        return 0.0
    p = pos / pos.sum()
    return float((1.0 / (1.0 - alpha)) * np.log2(np.sum(p ** alpha)))


def divergence_from_uniform(counts: np.ndarray) -> tuple[float, float]:
    """Return (Jensen-Shannon divergence in bits, Total Variation Distance) vs uniform."""
    counts = np.asarray(counts, dtype=float)
    k = counts.size
    if k == 0 or counts.sum() == 0:
        return 0.0, 0.0
    p = counts / counts.sum()
    q = np.full(k, 1.0 / k)
    m = 0.5 * (p + q)

    mask = p > 0
    kl_pm = float(np.sum(p[mask] * np.log2(p[mask] / m[mask])))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    jsd = 0.5 * (kl_pm + kl_qm)
    tvd = float(0.5 * np.sum(np.abs(p - q)))
    return jsd, tvd


def summarize_distribution(counts: np.ndarray, label: str, unit: str) -> dict:
    k = len(counts)
    h1 = shannon_entropy(counts)
    h_max = float(np.log2(k)) if k > 1 else np.nan
    h_norm = h1 / h_max if k > 1 else np.nan
    h05 = renyi_entropy(counts, 0.5)
    h2 = renyi_entropy(counts, 2.0)
    jsd, tvd = divergence_from_uniform(counts)
    return {
        "level": label,
        "unit": unit,
        "num_categories": k,
        "total": float(np.sum(counts)),
        "shannon_H": round(h1, 3),
        "max_H_log2K": round(h_max, 3),
        "normalized_H": round(h_norm, 3),
        "renyi_H_0.5": round(h05, 3),
        "renyi_H_2.0": round(h2, 3),
        "js_div_uniform": round(jsd, 3),
        "tvd_uniform": round(tvd, 3),
    }


def load_scored_utterances() -> pd.DataFrame:
    utt = pd.read_csv("data/utterances.csv")
    scored_parts = [
        pd.read_csv(f"scores/whisper-large-v3.{split}.csv")[["utt_id", "ref_words"]]
        for split in ("dev", "test")
    ]
    scored = pd.concat(scored_parts, ignore_index=True)
    return utt.merge(scored, on="utt_id", how="inner")


def main() -> None:
    out_dir = Path("analysis/out")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_scored_utterances()
    print(f"Loaded {len(df):,} scored utterances across {df['speaker'].nunique()} speakers.\n")

    # 1. Inter-accent diversity (13 accent groups and 32 raw accents)
    inter_rows = []
    for col, label in [("accent_group", "13 Accent Groups"), ("accent", "32 Raw Accents")]:
        grouped = df.groupby(col, as_index=False).agg(
            utterances=("utt_id", "count"),
            ref_words=("ref_words", "sum"),
            duration_sec=("duration", "sum"),
            speakers=("speaker", "nunique"),
        )
        for unit in ("utterances", "ref_words", "duration_sec", "speakers"):
            inter_rows.append(summarize_distribution(grouped[unit].to_numpy(), label, unit))

    inter_df = pd.DataFrame(inter_rows)
    inter_df.to_csv(out_dir / "entropy_inter.csv", index=False)
    print("=== INTER-ACCENT ENTROPY & SKEW (POOLED DEV + TEST) ===")
    print(inter_df.to_string(index=False))

    # 2. Intra-accent diversity (speaker balance & L1 variety within each accent group)
    intra_rows = []
    for group, gdf in df.groupby("accent_group"):
        spk_counts = gdf.groupby("speaker")["ref_words"].sum().to_numpy()
        l1_counts = gdf.groupby("l1")["ref_words"].sum().to_numpy()
        n_spk = len(spk_counts)
        h_spk = shannon_entropy(spk_counts)
        h_spk_norm = round(h_spk / np.log2(n_spk), 3) if n_spk > 1 else np.nan

        intra_rows.append({
            "accent_group": group,
            "speakers": n_spk,
            "anecdotal": n_spk < 4,
            "utterances": len(gdf),
            "ref_words": int(gdf["ref_words"].sum()),
            "duration_min": round(gdf["duration"].sum() / 60.0, 1),
            "speaker_H": round(h_spk, 3),
            "speaker_evenness": h_spk_norm,
            "num_l1s": len(l1_counts),
            "l1_H": round(shannon_entropy(l1_counts), 3),
        })

    intra_df = pd.DataFrame(intra_rows).sort_values("speakers", ascending=False)
    intra_df.to_csv(out_dir / "entropy_intra.csv", index=False)
    print("\n=== INTRA-ACCENT DIVERSITY (BY ACCENT GROUP) ===")
    print(intra_df.to_string(index=False))


if __name__ == "__main__":
    main()