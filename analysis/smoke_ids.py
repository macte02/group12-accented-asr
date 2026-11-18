"""Pick the week-1 test sets: 200 random utterances per split with a non-empty normalized reference.

    python -m analysis.smoke_ids

Writes data/smoke200.dev.txt and data/smoke200.test.txt.
"""
from pipeline.edacc import ROOT, load_utterances
from pipeline.normalize import normalize

utts = load_utterances()
for split in ["dev", "test"]:
    pool = utts[(utts.split == split) & (utts.reference.map(normalize) != "")]
    ids = sorted(pool.sample(200, random_state=0).utt_id)
    (ROOT / "data" / f"smoke200.{split}.txt").write_text("\n".join(ids) + "\n")
    print(split, len(ids), "ids,", round(pool[pool.utt_id.isin(ids)].duration.sum() / 60, 1), "minutes")
