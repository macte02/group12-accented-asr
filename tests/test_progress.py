import json

import pandas as pd

from pipeline.progress import model_names, progress


def test_progress_counts_and_estimates(tmp_path):
    utts = pd.DataFrame({"utt_id": ["dev-0", "dev-1", "dev-2", "dev-3", "test-0"],
                         "split": ["dev"] * 4 + ["test"], "duration": [10.0, 10.0, 20.0, 40.0, 5.0]})
    (tmp_path / "hyp").mkdir()
    with open(tmp_path / "hyp" / "m.dev.jsonl", "w") as f:
        f.write(json.dumps({"utt_id": "dev-0", "hyp": "a", "runtime": 2.0}) + "\n")
        f.write(json.dumps({"utt_id": "dev-1", "hyp": "b", "runtime": 3.0}) + "\n")
        f.write('{"utt_id": "dev-2", "hy')                      # run in progress: half-written line
    t = progress(utts, ["m"], root=tmp_path).set_index("split")
    assert (t.loc["dev", "done"], t.loc["dev", "total"], t.loc["dev", "percent"]) == (2, 4, 50.0)
    # 5 s of computing for 20 s of audio = 0.25; 60 s of audio left -> 15 s
    assert t.loc["dev", "hours_left"] == round(15 / 3600, 1)
    assert t.loc["test", "done"] == 0 and pd.isna(t.loc["test", "hours_left"])


def test_model_names_cover_every_run():
    config = {"whisper_sizes": ["tiny", "large-v3"], "ctc_models": {"wav2vec2-large": {}, "mms-1b-all": {}}}
    assert model_names(config) == ["whisper-tiny", "whisper-large-v3", "wav2vec2-large", "mms-1b-all"]
