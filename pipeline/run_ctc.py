"""Run a CTC model (wav2vec 2.0 or MMS) on a split.

    python -m pipeline.run_ctc wav2vec2-large dev
    python -m pipeline.run_ctc mms-1b-all test --ids data/smoke200.test.txt

Writes
    hyp/<model>.<split>.jsonl                 greedy (no LM) hypotheses, same format as Whisper's
    cache/logprobs/<model>.<split>/<id>.npy   frame log-probabilities (float16), input to the LM step

The model names and Hugging Face ids are in config.yaml (ctc_models), chunking in config.yaml (ctc).
Rerunning the same command resumes: utterances already in the hyp file are skipped.
--fresh starts over. --no-cache skips saving log-probs (the LM step then cannot use this run).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from pipeline.ctc import chunked_logprobs, greedy_text, lm_labels, load_ctc, make_forward, prepare, vocab_list
from pipeline.edacc import ROOT
from pipeline.runlog import HypWriter, split_ids

CONFIG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))


def cache_dir(model_name, split, root=ROOT):
    return Path(root) / "cache" / "logprobs" / f"{model_name}.{split}"


def write_labels(cache, tokenizer):
    """Save the LM decoder's labels next to the cached log-probs, so the LM step needs no model files."""
    Path(cache).mkdir(parents=True, exist_ok=True)
    try:
        labels, cols = lm_labels(tokenizer)
    except ValueError as e:
        print(f"WARNING: no LM labels for this vocabulary ({e}); greedy results are unaffected")
        return
    info = {"labels": labels, "columns": cols.tolist(), "vocab": vocab_list(tokenizer)}
    (Path(cache) / "labels.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


def transcribe_all(audio, forward, feature_extractor, tokenizer, out, cache=None, chunk=None, log_every=200):
    """Core loop, separate from model loading so it can be tested with a small model.

    audio  iterable of (utt_id, 16 kHz float32 array)
    out    an open HypWriter
    cache  folder for .npy log-probs, or None
    """
    chunk = chunk or CONFIG["ctc"]
    if cache is not None:
        write_labels(cache, tokenizer)
    n = 0
    for uid, wav in audio:
        start = time.perf_counter()
        lp = chunked_logprobs(prepare(wav, feature_extractor), forward, chunk_s=chunk["chunk_s"],
                              stride_s=chunk["stride_s"], max_batch=chunk["max_windows_per_batch"])
        text = greedy_text(lp, tokenizer)
        if cache is not None:
            tmp = Path(cache) / f"{uid}.tmp.npy"
            np.save(tmp, lp.astype(np.float16))
            tmp.replace(Path(cache) / f"{uid}.npy")   # never leave a half-written cache file
        out.write({"utt_id": uid, "hyp": text, "runtime": round(time.perf_counter() - start, 3)})
        n += 1
        if n % log_every == 0:
            print(n, "done", flush=True)
    return n


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=sorted(CONFIG["ctc_models"]))
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--ids", help="text file with one utt_id per line (default: whole split)")
    p.add_argument("--fresh", action="store_true", help="delete earlier output and start over")
    p.add_argument("--no-cache", action="store_true", help="do not save log-probs for the LM step")
    args = p.parse_args(argv)

    import torch

    from pipeline.edacc import iter_audio

    spec = CONFIG["ctc_models"][args.model]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = split_ids(args.split, args.ids)
    hyp_path = ROOT / "hyp" / f"{args.model}.{args.split}.jsonl"
    with HypWriter(hyp_path, fresh=args.fresh) as out:
        todo = [u for u in ids if u not in out.done]
        print(f"{args.model} {args.split}: {len(out.done)} already done, {len(todo)} to go, on {device}")
        if not todo:
            return
        model, fe, tok = load_ctc(spec["hf_id"], spec.get("target_lang"), device)
        cache = None if args.no_cache else cache_dir(args.model, args.split)
        transcribe_all(iter_audio(args.split, todo), make_forward(model, device), fe, tok, out, cache)
    print("wrote", hyp_path)


if __name__ == "__main__":
    main()
