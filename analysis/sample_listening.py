"""Generate a stratified sample of error utterances for the team listening session."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from analysis.results import OUT, REF

TARGET_COUNTS = {
    "Jamaican English": 6,
    "Vietnamese": 6,
    "Nigerian English": 6,
    "Other East & Southeast Asian": 6,
    REF: 6,
    "Indian English": 4,
    "Other African English": 4,
    "Spanish & Latin American": 4,
    "Irish & Scottish English": 4,
}


def load_substitutions(model: str) -> dict[str, list[str]]:
    """Map utt_id -> list of 'ref_word -> hyp_word' strings for substitutions."""
    sub_map: dict[str, list[str]] = {}
    for split in ("dev", "test"):
        path = Path(f"align/{model}.{split}.jsonl")
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                subs = [f"{rw} -> {hw}" for op, rw, hw in rec["ops"] if op == "substitute"]
                sub_map[rec["utt_id"]] = subs
    return sub_map


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    utt = pd.read_csv("data/utterances.csv")

    w_sc = pd.concat(
        [pd.read_csv(f"scores/whisper-large-v3.{s}.csv") for s in ("dev", "test")],
        ignore_index=True,
    ).rename(columns={"hyp_norm": "whisper_large_hyp", "errors": "whisper_errors", "sub": "whisper_sub"})

    c_sc = pd.concat(
        [pd.read_csv(f"scores/wav2vec2-large.{s}.csv") for s in ("dev", "test")],
        ignore_index=True,
    ).rename(columns={"hyp_norm": "wav2vec2_hyp", "errors": "wav2vec2_errors", "sub": "wav2vec2_sub"})

    df = (
        utt.merge(w_sc[["utt_id", "ref_words", "ref_norm", "whisper_large_hyp", "whisper_errors", "whisper_sub"]], on="utt_id")
        .merge(c_sc[["utt_id", "wav2vec2_hyp", "wav2vec2_errors", "wav2vec2_sub"]], on="utt_id")
    )

    # Filter for clean, informative sentences (5-22 words, no overlap/foreign/dtmf tags, >=1 substitution)
    bad_tags = ("<OVERLAP>", "<FOREIGN>", "<DTMF>", "<NO-SPEECH>")
    ref_raw = df["reference"].fillna("")
    has_bad_tag = pd.Series(False, index=df.index)
    for tag in bad_tags:
        has_bad_tag = has_bad_tag | ref_raw.str.contains(tag, regex=False)

    clean = df[
        (~has_bad_tag)
        & (df["ref_words"].between(5, 22))
        & ((df["whisper_sub"] >= 1) | (df["wav2vec2_sub"] >= 2))
    ].copy()

    w_subs = load_substitutions("whisper-large-v3")
    c_subs = load_substitutions("wav2vec2-large")
    clean["whisper_subs"] = clean["utt_id"].map(lambda u: "; ".join(w_subs.get(u, [])))
    clean["wav2vec2_subs"] = clean["utt_id"].map(lambda u: "; ".join(c_subs.get(u, [])))

    rng = np.random.default_rng(42)
    sampled_rows = []
    team_members = ["Role A", "Role B", "Role C"]

    for group, n_target in TARGET_COUNTS.items():
        gdf = clean[clean["accent_group"] == group].copy()
        if gdf.empty:
            continue
        # Shuffle deterministically, then pick at most 2 utterances per speaker for diversity
        gdf = gdf.iloc[rng.permutation(len(gdf))]
        speaker_counts: dict[str, int] = {}
        picked = []
        for _, row in gdf.iterrows():
            spk = row["speaker"]
            if speaker_counts.get(spk, 0) >= 2:
                continue
            speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
            picked.append(row)
            if len(picked) == n_target:
                break
        sampled_rows.extend(picked)

    sample_df = pd.DataFrame(sampled_rows).reset_index(drop=True)
    sample_df["assigned_to"] = [team_members[i % len(team_members)] for i in range(len(sample_df))]
    sample_df["error_category"] = ""  # e.g. Vowel/consonant shift | Word boundary/reduction | Rare/OOV word | Disfluency | Noise/mumble
    sample_df["listening_notes"] = ""

    cols = [
        "utt_id", "split", "accent_group", "accent", "l1", "speaker", "duration",
        "ref_norm", "whisper_large_hyp", "whisper_subs", "wav2vec2_hyp", "wav2vec2_subs",
        "assigned_to", "error_category", "listening_notes",
    ]
    out_path = OUT / "listening_sample.csv"
    sample_df[cols].to_csv(out_path, index=False)

    print(f"Wrote {len(sample_df)} stratified utterances to {out_path}\n")
    print(sample_df.groupby(["accent_group", "assigned_to"]).size().unstack(fill_value=0).to_string())
    print("\n=== PREVIEW OF FIRST 5 SAMPLE UTTERANCES ===")
    print(sample_df[["utt_id", "accent_group", "ref_norm", "whisper_subs"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()