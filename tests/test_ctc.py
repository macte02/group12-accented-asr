"""Role B: chunked CTC inference, labels for the LM decoder, the CTC runner and crash-safe hyp files.

Uses a tiny randomly initialised wav2vec 2.0 (no download) to exercise the real model code path.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from pipeline.ctc import (chunked_logprobs, greedy_text, lm_labels, make_forward, prepare,  # noqa: E402
                          window_bounds)
from pipeline.runlog import HypWriter  # noqa: E402

W2V_VOCAB = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "E": 5, "T": 6, "A": 7, "'": 8}


def tokenizer(tmp_path, vocab=W2V_VOCAB, **kw):
    from transformers import Wav2Vec2CTCTokenizer

    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(vocab))
    return Wav2Vec2CTCTokenizer(str(path), **kw)


def tiny_model(vocab_size):
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    cfg = Wav2Vec2Config(vocab_size=vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, conv_dim=(16,) * 7, num_conv_pos_embeddings=16,
                         num_conv_pos_embedding_groups=2, feat_extract_norm="layer", do_stable_layer_norm=True)
    torch.manual_seed(0)
    return Wav2Vec2ForCTC(cfg).eval()


def feature_extractor():
    from transformers import Wav2Vec2FeatureExtractor

    return Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True)


# ---------------------------------------------------------------- chunking
@pytest.mark.parametrize("n", [100, 320_000, 320_001, 756_800, 8_576_800])
def test_kept_regions_tile_the_segment(n):
    bounds = window_bounds(n, 320_000, 40_000)
    kept = [(s + dl, e - dr) for s, e, dl, dr in bounds]
    assert kept[0][0] == 0 and kept[-1][1] == n
    for (a0, a1), (b0, b1) in zip(kept, kept[1:]):
        assert a1 == b0                       # no gap, no overlap
    assert all(e - s <= 320_000 for s, e, _, _ in bounds)


def test_stitching_is_exact_with_a_position_model():
    """Fake model: each 20 ms frame outputs the absolute position of its first sample.
    After stitching, frames must count up by exactly one frame with no gap or repeat."""
    def forward(batch):
        frames = batch.shape[1] // 320
        return batch[:, : frames * 320 : 320][:, :, None].astype(np.float64)

    n = 536 * 16000 + 12_345                        # EdAcc's longest segment, plus an odd tail
    out = chunked_logprobs(np.arange(n, dtype=np.float64), forward, chunk_s=20, stride_s=2.5, max_batch=3)
    pos = out[:, 0]
    assert pos[0] == 0
    assert np.all(np.diff(pos) == 320)
    assert len(pos) == n // 320 or len(pos) == n // 320 - 1


def test_real_model_chunked_matches_full_length(tmp_path):
    tok = tokenizer(tmp_path)
    fwd = make_forward(tiny_model(len(W2V_VOCAB)))
    fe = feature_extractor()
    for secs in (0.03, 3.0, 47.3):
        x = prepare(np.random.default_rng(1).standard_normal(int(secs * 16000)).astype(np.float32) * 0.1, fe)
        lp = chunked_logprobs(x, fwd, chunk_s=20, stride_s=2.5)
        full = fwd(np.pad(x, (0, max(0, 1600 - len(x))))[None])[0]
        assert lp.shape[1] == len(W2V_VOCAB)
        assert abs(lp.shape[0] - full.shape[0]) <= 2
        assert np.allclose(np.exp(lp).sum(axis=1), 1, atol=1e-4)   # real log-probabilities
    assert isinstance(greedy_text(lp, tok), str)


# ---------------------------------------------------------------- labels
def test_labels_for_wav2vec2(tmp_path):
    labels, groups = lm_labels(tokenizer(tmp_path))
    assert labels == ["", " ", "E", "T", "A", "'"]
    assert groups == [[0], [4], [5], [6], [7], [8]]


def test_labels_for_lowercase_mms_style_vocab(tmp_path):
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "e": 5, "t": 6, "'": 7}
    labels, groups = lm_labels(tokenizer(tmp_path, vocab))
    assert labels == ["", " ", "E", "T", "'"]


def test_labels_merge_tokens_that_upper_case_alike(tmp_path):
    """MMS's English vocabulary has two tokens that both upper-case to "I" (e.g. "i" and dotless "ı")."""
    from pipeline.ctc import merged_tokens

    vocab = {"<pad>": 0, "|": 1, "a": 2, "A": 3, "\u0131": 4, "i": 5, "e": 6}
    tok = tokenizer(tmp_path, vocab, unk_token="<pad>")
    labels, groups = lm_labels(tok)
    assert labels == ["", " ", "A", "I", "E"]
    assert groups == [[0], [1], [2, 3], [4, 5], [6]]
    assert merged_tokens(tok) == {"A": ["a", "A"], "I": ["\u0131", "i"]}


def test_merge_columns_adds_probabilities():
    from pipeline.ctc import merge_columns

    p = np.array([[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])
    out = merge_columns(np.log(p), [[0], [1, 3], [2]])
    assert np.allclose(np.exp(out), [[0.1, 0.6, 0.3], [0.25, 0.5, 0.25]])
    assert np.allclose(np.exp(out).sum(axis=1), 1)
    plain = merge_columns(np.log(p), [[2], [0]])            # no merging: just picks columns
    assert np.allclose(np.exp(plain), p[:, [2, 0]])


def test_greedy_never_emits_special_tokens(tmp_path):
    tok = tokenizer(tmp_path)
    lp = np.full((6, len(W2V_VOCAB)), -10.0)
    for t, best in enumerate([3, 6, 0, 1, 7, 2]):     # <unk>, T, blank, <s>, A, </s> win their frames
        lp[t, best] = 0.0
    lp[:, 6] = np.maximum(lp[:, 6], -1.0)              # T is the runner-up everywhere
    text = greedy_text(lp, tok)
    assert "<" not in text and set(text) <= set("TA ")


def test_greedy_keeps_double_letters(tmp_path):
    tok = tokenizer(tmp_path)
    ids = [6, 6, 0, 6, 4, 7]                           # T T <blank> T | A  ->  "TT A"
    lp = np.full((len(ids), len(W2V_VOCAB)), -10.0)
    lp[np.arange(len(ids)), ids] = 0.0
    assert greedy_text(lp, tok) == "TT A"


# ---------------------------------------------------------------- runner
def test_transcribe_all_writes_hyps_cache_and_resumes(tmp_path):
    from pipeline.run_ctc import transcribe_all

    tok = tokenizer(tmp_path)
    fwd = make_forward(tiny_model(len(W2V_VOCAB)))
    fe = feature_extractor()
    rng = np.random.default_rng(0)
    audio = [(f"dev-{i:05d}", rng.standard_normal(int(s * 16000)).astype(np.float32) * 0.1)
             for i, s in enumerate([1.0, 2.5, 47.3])]
    chunk = {"chunk_s": 20.0, "stride_s": 2.5, "max_windows_per_batch": 2}
    hyp, cache = tmp_path / "hyp" / "m.dev.jsonl", tmp_path / "cache"

    with HypWriter(hyp) as out:
        assert transcribe_all(audio[:2], fwd, fe, tok, out, cache, chunk) == 2
    with HypWriter(hyp) as out:                         # second run: resumes after the first two
        todo = [a for a in audio if a[0] not in out.done]
        assert [u for u, _ in todo] == ["dev-00002"]
        transcribe_all(todo, fwd, fe, tok, out, cache, chunk)

    rows = [json.loads(line) for line in hyp.read_text().splitlines()]
    assert [r["utt_id"] for r in rows] == ["dev-00000", "dev-00001", "dev-00002"]
    assert all(set(r) == {"utt_id", "hyp", "runtime"} for r in rows)
    lp = np.load(cache / "dev-00002.npy")
    assert lp.dtype == np.float16 and abs(lp.shape[0] - 47.3 * 50) <= 3
    info = json.loads((cache / "labels.json").read_text())
    assert info["labels"][0] == "" and len(info["groups"]) == len(info["labels"])
    assert not list(cache.glob("*.tmp.npy"))


# ---------------------------------------------------------------- crash-safe hyp files
def test_hyp_writer_repairs_a_half_written_line(tmp_path):
    p = tmp_path / "h.jsonl"
    p.write_text('{"utt_id": "a", "hyp": "x", "runtime": 1}\n{"utt_id": "b", "hy', encoding="utf-8")
    with HypWriter(p) as out:
        assert out.done == {"a"}
        out.write({"utt_id": "b", "hyp": "y", "runtime": 1})
        with pytest.raises(ValueError):
            out.write({"utt_id": "a", "hyp": "again", "runtime": 1})
    assert [json.loads(line)["utt_id"] for line in p.read_text().splitlines()] == ["a", "b"]
    with HypWriter(p, fresh=True) as out:
        assert out.done == set()
    assert not p.read_text()


def test_split_ids_reads_ids_file(tmp_path):
    from pipeline.runlog import split_ids

    (tmp_path / "ids.txt").write_text("dev-00001\ndev-00007\n")
    assert split_ids("dev", "ids.txt", root=tmp_path) == ["dev-00001", "dev-00007"]
