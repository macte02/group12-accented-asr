"""Export the 46 sampled listening utterances as standalone 16 kHz WAV files."""

from pathlib import Path
import wave
import numpy as np
import pandas as pd

from pipeline.edacc import iter_audio


def main() -> None:
    sample = pd.read_csv("analysis/out/listening_sample.csv")
    clip_dir = Path("analysis/out/listening_clips")
    clip_dir.mkdir(parents=True, exist_ok=True)

    for split, gdf in sample.groupby("split"):
        ids = gdf["utt_id"].tolist()
        for utt_id, audio in iter_audio(split, ids):
            pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
            out_wav = clip_dir / f"{utt_id}.wav"
            with wave.open(str(out_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm16.tobytes())

    print(f"Exported {len(sample)} WAV clips to {clip_dir}")


if __name__ == "__main__":
    main()