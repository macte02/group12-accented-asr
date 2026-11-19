"""How far the runs are, and roughly how long the rest will take.

    python -m pipeline.progress

For every model in config.yaml and both splits: utterances done, and the remaining time estimated from
the speed so far (seconds of computing per second of audio, times the audio that is left).
"""
import json
from pathlib import Path

import pandas as pd
import yaml

from pipeline.edacc import ROOT, load_utterances


def model_names(config):
    return [f"whisper-{s}" for s in config["whisper_sizes"]] + list(config.get("ctc_models", {}))


def progress(utts, names, root=ROOT):
    rows = []
    for name in names:
        for split in ("dev", "test"):
            part = utts[utts.split == split]
            path = Path(root) / "hyp" / f"{name}.{split}.jsonl"
            runtime, done = {}, set()
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            r = json.loads(line)
                        except ValueError:
                            continue          # a half-written last line while a run is going
                        done.add(r["utt_id"])
                        runtime[r["utt_id"]] = r.get("runtime", 0.0)
            is_done = part.utt_id.isin(done)
            audio_done = part.loc[is_done, "duration"].sum()
            audio_left = part.loc[~is_done, "duration"].sum()
            speed = sum(runtime.values()) / audio_done if audio_done else float("nan")
            rows.append({
                "model": name, "split": split, "done": int(is_done.sum()), "total": len(part),
                "percent": round(100 * is_done.mean(), 1),
                "hours_left": round(speed * audio_left / 3600, 1) if audio_done else None,
            })
    return pd.DataFrame(rows)


def main():
    config = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    table = progress(load_utterances(), model_names(config))
    print(table.to_string(index=False))
    known = table.hours_left.dropna()
    if len(known):
        print(f"\nestimated hours left for runs that have started: {known.sum():.1f} "
              "(runs not started yet are not counted)")


if __name__ == "__main__":
    main()
