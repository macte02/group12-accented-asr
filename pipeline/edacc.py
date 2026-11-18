"""Loading EdAcc: the metadata table (data/utterances.csv) and 16 kHz audio by utterance id.

Everyone loads audio through iter_audio(), so every role works on the same utterances with the same ids.
Audio decoding is done here with soundfile + scipy instead of the datasets Audio feature,
which keeps the loader independent of the datasets version and of ffmpeg.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from datasets import Audio, load_dataset
from scipy.signal import resample_poly

DATASET = "edinburghcstr/edacc"
SPLITS = {"dev": "validation", "test": "test"}  # our split name -> EdAcc split name
TARGET_SR = 16000
ROOT = Path(__file__).resolve().parent.parent
UTTERANCES_CSV = ROOT / "data" / "utterances.csv"


def load_split(split):
    """EdAcc split as a datasets.Dataset with the audio left as raw bytes."""
    ds = load_dataset(DATASET, split=SPLITS[split])
    return ds.cast_column("audio", Audio(decode=False))


def utt_id(split, index):
    """Stable id: our split name + the row index inside EdAcc's split."""
    return f"{split}-{index:05d}"


def decode(audio_bytes):
    """Raw audio bytes -> mono float32 array at 16 kHz."""
    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != TARGET_SR:
        g = np.gcd(sr, TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, sr // g).astype(np.float32)
    return wav


def iter_audio(split, ids=None):
    """Yield (utt_id, 16 kHz float32 array) for a split, optionally only for the given ids."""
    ds = load_split(split)
    wanted = None if ids is None else set(ids)
    rows = range(len(ds)) if wanted is None else sorted(int(i.split("-")[1]) for i in wanted)
    for i in rows:
        yield utt_id(split, i), decode(ds[i]["audio"]["bytes"])


def load_utterances():
    """The shared metadata table, with ids and text read as strings."""
    return pd.read_csv(UTTERANCES_CSV, dtype={"utt_id": str, "reference": str}, keep_default_na=False)
