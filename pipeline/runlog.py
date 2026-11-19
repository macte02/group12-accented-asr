"""Crash-safe hypothesis files: append one line per utterance and resume where a run stopped.

A full run is hours long (Whisper large-v3 on dev + test: about 4 to 5 h on an RTX 4090). If it dies
at utterance 9,000, rerunning the same command must continue from 9,001, not start again.

    with HypWriter(path) as out:
        todo = [u for u in ids if u not in out.done]
        for uid, wav in iter_audio(split, todo):
            out.write({"utt_id": uid, "hyp": text, "runtime": seconds})

Every line is flushed as soon as it is written. A half-written last line (the process was killed
mid-write) is cut off when the file is reopened, so the file always stays valid JSON lines.
"""
import json
import os
from pathlib import Path


class HypWriter:
    def __init__(self, path, fresh=False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if fresh and self.path.exists():
            self.path.unlink()
        self.done = self._repair_and_read()
        self._f = None

    def _repair_and_read(self):
        """Ids already in the file. Cuts off a trailing partial line, if any."""
        if not self.path.exists():
            return set()
        done, good_bytes = set(), 0
        with open(self.path, "rb") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    if not line.endswith(b"\n"):
                        raise ValueError("unterminated last line")
                except ValueError:
                    break
                done.add(row["utt_id"])
                good_bytes += len(line)
        if good_bytes != self.path.stat().st_size:
            with open(self.path, "r+b") as f:
                f.truncate(good_bytes)
        return done

    def __enter__(self):
        self._f = open(self.path, "a", encoding="utf-8")
        return self

    def write(self, row):
        if row["utt_id"] in self.done:
            raise ValueError(f"{row['utt_id']} is already in {self.path}")
        self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())
        self.done.add(row["utt_id"])

    def __exit__(self, *exc):
        self._f.close()
        return False


def split_ids(split, ids_file=None, root=None):
    """The utterance ids a run should cover: the --ids file, or the whole split from utterances.csv."""
    from pipeline.edacc import ROOT, load_utterances

    root = Path(root) if root else ROOT
    if ids_file:
        return Path(root, ids_file).read_text(encoding="utf-8").split()
    utts = load_utterances()
    return utts.loc[utts.split == split, "utt_id"].tolist()
