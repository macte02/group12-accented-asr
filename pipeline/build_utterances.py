"""Build data/utterances.csv, one row per EdAcc utterance in dev and test.

    python -m pipeline.build_utterances

The accent_group column comes from data/accent_groups.csv (accent -> group).
Accents missing from that file keep their own label as the group.
"""
import io

import pandas as pd
import soundfile as sf

from pipeline.edacc import ROOT, SPLITS, UTTERANCES_CSV, load_split, utt_id

GROUPS_CSV = ROOT / "data" / "accent_groups.csv"
L1_ENGLISH_CSV = ROOT / "data" / "l1_english.csv"


def read_mapping(path, key, value):
    if not path.exists():
        return {}
    table = pd.read_csv(path, keep_default_na=False)
    return dict(zip(table[key], table[value]))


def main():
    groups = read_mapping(GROUPS_CSV, "accent", "accent_group")
    l1_english = read_mapping(L1_ENGLISH_CSV, "l1", "l1_english")
    rows = []
    for split in SPLITS:
        ds = load_split(split)
        for i, ex in enumerate(ds):
            info = sf.info(io.BytesIO(ex["audio"]["bytes"]))
            rows.append({
                "utt_id": utt_id(split, i),
                "split": split,
                "speaker": ex["speaker"],
                "conversation": ex["speaker"].rsplit("-", 1)[0],
                "accent": ex["accent"],
                "accent_group": groups.get(ex["accent"], ex["accent"]),
                "raw_accent": ex["raw_accent"],
                "l1": ex["l1"],
                "l1_english": l1_english.get(ex["l1"], ""),
                "gender": ex["gender"],
                "duration": round(info.frames / info.samplerate, 3),
                "reference": ex["text"],
            })
        print(split, sum(r["split"] == split for r in rows), "utterances")
    pd.DataFrame(rows).to_csv(UTTERANCES_CSV, index=False)
    print("wrote", UTTERANCES_CSV)


if __name__ == "__main__":
    main()
