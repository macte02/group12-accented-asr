"""Score one model on one split.

    python -m pipeline.score whisper-small dev

Reads  hyp/<model>.<split>.jsonl   (one line per utterance: {"utt_id", "hyp", "runtime"})
Writes scores/<model>.<split>.csv  (per-utterance counts, word and character level)
       align/<model>.<split>.jsonl (word alignment per utterance, for the error analysis)

Utterances whose normalized reference is empty are not scored.
"""
import json
import sys

import jiwer
import pandas as pd

from pipeline.edacc import ROOT, load_utterances
from pipeline.normalize import normalize


def read_hyps(model, split):
    path = ROOT / "hyp" / f"{model}.{split}.jsonl"
    with open(path, encoding="utf-8") as f:
        return {row["utt_id"]: row["hyp"] for row in map(json.loads, f)}


def word_ops(out):
    """jiwer alignment chunks -> one [op, ref_word, hyp_word] per aligned position."""
    ref, hyp = out.references[0], out.hypotheses[0]
    ops = []
    for c in out.alignments[0]:
        if c.type in ("equal", "substitute"):
            for r, h in zip(ref[c.ref_start_idx:c.ref_end_idx], hyp[c.hyp_start_idx:c.hyp_end_idx]):
                ops.append([c.type, r, h])
        elif c.type == "delete":
            ops += [["delete", r, ""] for r in ref[c.ref_start_idx:c.ref_end_idx]]
        else:
            ops += [["insert", "", h] for h in hyp[c.hyp_start_idx:c.hyp_end_idx]]
    return ops


def score(model, split):
    utts = load_utterances()
    utts = utts[utts.split == split]
    hyps = read_hyps(model, split)
    missing = sum(u not in hyps for u in utts.utt_id)
    if missing:
        print(f"WARNING: {missing} of {len(utts)} {split} utterances have no hypothesis and are not scored")

    rows, aligns, skipped = [], [], 0
    for u in utts.itertuples():
        if u.utt_id not in hyps:
            continue
        ref, hyp = normalize(u.reference), normalize(hyps[u.utt_id])
        if not ref:
            skipped += 1
            continue
        w = jiwer.process_words(ref, hyp)
        c = jiwer.process_characters(ref, hyp)
        rows.append({
            "utt_id": u.utt_id,
            "ref_words": w.hits + w.substitutions + w.deletions,
            "hits": w.hits, "sub": w.substitutions, "del": w.deletions, "ins": w.insertions,
            "errors": w.substitutions + w.deletions + w.insertions,
            "ref_chars": c.hits + c.substitutions + c.deletions,
            "char_errors": c.substitutions + c.deletions + c.insertions,
            "ref_norm": ref, "hyp_norm": hyp,
        })
        aligns.append({"utt_id": u.utt_id, "ops": word_ops(w)})

    scores = pd.DataFrame(rows)
    scores.to_csv(ROOT / "scores" / f"{model}.{split}.csv", index=False)
    with open(ROOT / "align" / f"{model}.{split}.jsonl", "w", encoding="utf-8") as f:
        for a in aligns:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    wer = scores.errors.sum() / scores.ref_words.sum()
    print(f"{model} {split}: {len(scores)} utterances scored, {skipped} with empty reference skipped, WER {wer:.2%}")
    return scores


if __name__ == "__main__":
    score(sys.argv[1], sys.argv[2])
