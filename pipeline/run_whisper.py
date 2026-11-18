"""Run a Whisper size on a split and write hyp/whisper-<size>.<split>.jsonl.

    python -m pipeline.run_whisper small dev --ids data/smoke200.txt

Decoding settings come from config.yaml. Each line holds the utterance id, the raw hypothesis
and the runtime in seconds. Role B owns the full runs; this is the same format they write.
"""
import argparse
import json
import time

import torch
import whisper
import yaml

from pipeline.edacc import ROOT, iter_audio

CONFIG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
DECODING = {**CONFIG["decoding"], "temperature": tuple(CONFIG["decoding"]["temperature"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("size")
    p.add_argument("split")
    p.add_argument("--ids", help="text file with one utt_id per line (default: whole split)")
    args = p.parse_args()

    ids = open(ROOT / args.ids).read().split() if args.ids else None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(args.size, device=device)
    out_path = ROOT / "hyp" / f"whisper-{args.size}.{args.split}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for n, (uid, wav) in enumerate(iter_audio(args.split, ids), 1):
            torch.manual_seed(CONFIG["seed"])
            start = time.perf_counter()
            result = model.transcribe(wav, fp16=(device == "cuda"), **DECODING)
            row = {"utt_id": uid, "hyp": result["text"].strip(), "runtime": round(time.perf_counter() - start, 3)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 50 == 0:
                print(n, "done")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
