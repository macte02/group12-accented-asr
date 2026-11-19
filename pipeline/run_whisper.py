"""Run a Whisper size on a split and write hyp/whisper-<size>.<split>.jsonl.

    python -m pipeline.run_whisper small dev --ids data/smoke200.dev.txt
    python -m pipeline.run_whisper large-v3 test

Decoding settings come from config.yaml. Each line holds the utterance id, the raw hypothesis
and the runtime in seconds.

Rerunning the same command resumes: utterances already in the hyp file are skipped, so a crash
four hours into a run costs minutes, not hours. --fresh deletes the file and starts over.
"""
import argparse
import time

import yaml

from pipeline.edacc import ROOT
from pipeline.runlog import HypWriter, split_ids

CONFIG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
DECODING = {**CONFIG["decoding"], "temperature": tuple(CONFIG["decoding"]["temperature"])}


def transcribe_all(audio, model, out, fp16, seed=CONFIG["seed"], log_every=50):
    """Core loop, separate from model loading so it can be tested without a real Whisper."""
    import torch

    n = 0
    for uid, wav in audio:
        torch.manual_seed(seed)  # reset before every utterance: temperature retries are reproducible
        start = time.perf_counter()
        result = model.transcribe(wav, fp16=fp16, **DECODING)
        out.write({"utt_id": uid, "hyp": result["text"].strip(), "runtime": round(time.perf_counter() - start, 3)})
        n += 1
        if n % log_every == 0:
            print(n, "done", flush=True)
    return n


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("size")
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--ids", help="text file with one utt_id per line (default: whole split)")
    p.add_argument("--fresh", action="store_true", help="delete earlier output and start over")
    args = p.parse_args(argv)

    import torch
    import whisper

    from pipeline.edacc import iter_audio

    ids = split_ids(args.split, args.ids)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = ROOT / "hyp" / f"whisper-{args.size}.{args.split}.jsonl"
    with HypWriter(out_path, fresh=args.fresh) as out:
        todo = [u for u in ids if u not in out.done]
        print(f"whisper-{args.size} {args.split}: {len(out.done)} already done, {len(todo)} to go, on {device}")
        if not todo:
            return
        # Load on the CPU, then move: whisper.load_model(device="cuda") briefly holds the checkpoint AND the
        # model on the GPU, which does not fit large-v3 on a 10 GB card. Same weights either way.
        model = whisper.load_model(args.size, device="cpu").to(device)
        transcribe_all(iter_audio(args.split, todo), model, out, fp16=(device == "cuda"))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
