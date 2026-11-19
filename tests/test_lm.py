"""Role B: LM files, alpha/beta tuning and LM decoding, on a toy LM and synthetic log-probs.

The toy acoustic scores prefer "KAT" over "CAT" by a small margin; the toy LM only knows CAT.
So greedy decoding gets one word in three wrong, and the tuned LM decoder must fix it.
"""
import gzip
import io
import json

import numpy as np
import pytest

pytest.importorskip("kenlm")
pytest.importorskip("pyctcdecode")

from pipeline import lm_decode  # noqa: E402

ARPA = """\\data\\
ngram 1=6
ngram 2=4

\\1-grams:
-1.0\t<s>\t-0.5
-1.0\t</s>
-0.7\tTHE\t-0.3
-0.8\tCAT\t-0.3
-0.9\tSAT\t-0.3
-2.0\t<unk>

\\2-grams:
-0.2\t<s> THE
-0.2\tTHE CAT
-0.2\tCAT SAT
-0.2\tSAT </s>

\\end\\
"""
LABELS = ["", " ", "T", "H", "E", "C", "A", "S", "K"]


def logprobs(text, confusion=True):
    """Two frames per character (label, blank). At 'C', K scores slightly higher than C."""
    rows = []
    for ch in text:
        v = np.full(len(LABELS), -9.0)
        v[LABELS.index(ch)] = -0.1
        if confusion and ch == "C":
            v[LABELS.index("C")], v[LABELS.index("K")] = -1.0, -0.5
        rows.append(v)
        b = np.full(len(LABELS), -9.0)
        b[0] = -0.05
        rows.append(b)
    return np.array(rows, dtype=np.float32)


@pytest.fixture()
def root(tmp_path):
    lm = tmp_path / "data" / "lm"
    lm.mkdir(parents=True)
    (lm / "toy.arpa").write_text(ARPA)
    (lm / "toy.unigrams.txt").write_text("THE\nCAT\nSAT\n")
    for split in ("dev", "test"):
        cache = lm_decode.cache_dir("m", split, tmp_path)
        cache.mkdir(parents=True)
        # vocab has an extra <unk> column (index 9) that the labels leave out
        (cache / "labels.json").write_text(json.dumps({"labels": LABELS, "columns": list(range(len(LABELS)))}))
        for i in range(4):
            lp = np.concatenate([logprobs("THE CAT SAT"), np.full((22, 1), -20.0, dtype=np.float32)], axis=1)
            np.save(cache / f"{split}-{i:05d}.npy", lp.astype(np.float16))
    return tmp_path


REFS = {f"{s}-{i:05d}": "THE CAT SAT" for s in ("dev", "test") for i in range(4)}


def test_read_unigrams_plain_and_gz(tmp_path):
    (tmp_path / "a.arpa").write_text(ARPA)
    with gzip.open(tmp_path / "a.arpa.gz", "wt") as f:
        f.write(ARPA)
    assert lm_decode.read_unigrams(tmp_path / "a.arpa") == ["THE", "CAT", "SAT"]
    assert lm_decode.read_unigrams(tmp_path / "a.arpa.gz") == ["THE", "CAT", "SAT"]


def test_download_unpacks_and_lists_unigrams(tmp_path, monkeypatch):
    monkeypatch.setattr(lm_decode.shutil, "which", lambda name: None)   # no build_binary installed
    payload = gzip.compress(ARPA.encode())
    files = lm_decode.download("toy", "https://example.invalid/toy.arpa.gz", root=tmp_path,
                               opener=lambda url: io.BytesIO(payload))
    assert files["arpa"].read_text() == ARPA
    assert files["unigrams"].read_text().split() == ["THE", "CAT", "SAT"]
    assert lm_decode.lm_path("toy", tmp_path) == files["arpa"]
    assert not files["arpa"].with_suffix(".arpa.gz").exists()
    with pytest.raises(FileNotFoundError, match="download"):
        lm_decode.lm_path("missing", tmp_path)


def test_greedy_makes_the_confusion_and_lm_fixes_it():
    dec = lm_decode.build_decoder(LABELS, None, None, 0.5, 1.0)        # beam search, no LM
    assert dec.decode(logprobs("THE CAT SAT")) == "THE KAT SAT"


def test_tune_picks_an_lm_setting_that_beats_greedy(root):
    params, table = lm_decode.tune("m", "toy", REFS, root=root, alphas=[0.05, 1.0], betas=[0.0, 1.0],
                                   n=3, beam_width=10, jobs=1, seed=0)
    greedy = table[table.decoding == "greedy, no LM"].wer.item()
    assert greedy == pytest.approx(1 / 3)
    assert params["tuning_wer"] == 0.0 and params["alpha"] in (0.05, 1.0)
    assert len(params["tuning_ids"]) == 3 and all(u.startswith("dev-") for u in params["tuning_ids"])
    assert (root / "scores" / "m-lm.tuning.csv").exists()
    saved = json.loads((root / "scores" / "m-lm.params.json").read_text())
    assert saved["lm"] == "toy" and saved["greedy_wer_same_utterances"] == pytest.approx(1 / 3)


def test_decode_writes_both_splits_and_resumes(root):
    lm_decode.tune("m", "toy", REFS, root=root, alphas=[1.0], betas=[1.0], n=4, beam_width=10)
    lm_decode.decode("m", ("dev", "test"), root=root, beam_width=10, batch=3)
    for split in ("dev", "test"):
        rows = [json.loads(x) for x in (root / "hyp" / f"m-lm.{split}.jsonl").read_text().splitlines()]
        assert [r["hyp"] for r in rows] == ["THE CAT SAT"] * 4
        assert {r["utt_id"] for r in rows} == {f"{split}-{i:05d}" for i in range(4)}
    before = (root / "hyp" / "m-lm.test.jsonl").read_text()
    lm_decode.decode("m", ("test",), root=root, beam_width=10)            # nothing left: file unchanged
    assert (root / "hyp" / "m-lm.test.jsonl").read_text() == before


def test_parallel_decoding_matches_sequential(root):
    dec = lm_decode.build_decoder(LABELS, root / "data" / "lm" / "toy.arpa", ["THE", "CAT", "SAT"], 0.7, 1.0)
    lps = [logprobs("THE CAT SAT"), logprobs("THE SAT", confusion=False)] * 3
    assert lm_decode.decode_many(dec, lps, 10, jobs=2) == lm_decode.decode_many(dec, lps, 10, jobs=1)


def test_pooled_wer_matches_scorer_definition():
    # 1 error in a 1-word utterance and 0 in a 9-word one: pooled 1/10, not the mean 0.5.
    # The empty-after-normalization reference (<LAUGH>) is skipped, as in the scorer.
    refs = ["HELLO", "WE WENT TO THE PARK AND SAW THE DUCKS", "<LAUGH>"]
    hyps = ["Yellow.", "We went to the park, and saw the ducks.", "ha"]
    assert lm_decode.pooled_wer(refs, hyps) == pytest.approx(1 / 10)


def test_merged_label_groups_are_used(root):
    """A labels.json with "groups": a second C column is merged into C, so C now beats K."""
    cache = lm_decode.cache_dir("m", "dev", root)
    groups = [[i] for i in range(len(LABELS))]
    groups[LABELS.index("C")] = [LABELS.index("C"), len(LABELS)]      # column 9 is another C variant
    (cache / "labels.json").write_text(json.dumps({"labels": LABELS, "groups": groups}))
    lp = logprobs("THE CAT SAT")
    variant = np.full((lp.shape[0], 1), -20.0, dtype=np.float32)
    variant[lp[:, LABELS.index("C")] == -1.0] = -1.0                    # same score as C where C is spoken
    np.save(cache / "dev-00009.npy", np.concatenate([lp, variant], axis=1).astype(np.float16))
    labels, g = lm_decode.load_labels("m", "dev", root)
    merged = lm_decode.load_logprobs("m", "dev", "dev-00009", g, root)
    assert merged.shape[1] == len(LABELS)
    row = merged[lp[:, LABELS.index("C")] == -1.0][0]
    assert np.isclose(row[LABELS.index("C")], np.log(2 * np.exp(-1.0)), atol=1e-2)   # -0.31 > K's -0.5
    dec = lm_decode.build_decoder(LABELS, None, None, 0.5, 1.0)
    assert dec.decode(merged) == "THE CAT SAT"


def test_labels_command_writes_files_without_rerunning(root, tmp_path, monkeypatch):
    from transformers import Wav2Vec2CTCTokenizer

    import pipeline.ctc

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "e": 5, "\u0131": 6, "i": 7}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    tok = Wav2Vec2CTCTokenizer(str(tmp_path / "vocab.json"))
    monkeypatch.setattr(pipeline.ctc, "load_tokenizer", lambda hf_id, target_lang=None: tok)
    for split in ("dev", "test"):
        (lm_decode.cache_dir("mms-1b-all", split, root)).mkdir(parents=True)
    written = lm_decode.write_labels("mms-1b-all", root=root)
    assert len(written) == 2
    info = json.loads((lm_decode.cache_dir("mms-1b-all", "test", root) / "labels.json").read_text())
    assert info["labels"] == ["", " ", "E", "I"] and info["groups"] == [[0], [4], [5], [6, 7]]
