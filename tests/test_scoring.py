"""Checks on the alignment output and the bootstrap used in aggregation."""
import jiwer
import numpy as np
import pandas as pd

from pipeline.aggregate import CONFIG, bootstrap, pooled_groups
from pipeline.score import word_ops


def test_word_ops_lists_every_position():
    out = jiwer.process_words("the cat sat on the mat", "the bat sat the mat today")
    assert word_ops(out) == [
        ["equal", "the", "the"],
        ["substitute", "cat", "bat"],
        ["equal", "sat", "sat"],
        ["delete", "on", ""],
        ["equal", "the", "the"],
        ["equal", "mat", "mat"],
        ["insert", "", "today"],
    ]


def test_empty_hypothesis_is_all_deletions():
    out = jiwer.process_words("one two three", "")
    assert out.deletions == 3
    assert [op for op, _, _ in word_ops(out)] == ["delete"] * 3


def test_bootstrap_resamples_whole_speakers():
    # two speakers: every resample is some mix of whole speakers, so WER can only be 0, 0.5 or 1
    spk = pd.DataFrame({"errors": [0, 10], "ref_words": [10, 10], "char_errors": [0, 5], "ref_chars": [50, 50]})
    draws = bootstrap(spk, np.random.default_rng(0), 200)
    wer = draws[:, 0] / draws[:, 1]
    assert draws.shape == (200, 4)
    assert set(np.round(wer, 3)) <= {0.0, 0.5, 1.0}


def test_others_is_everyone_outside_the_reference_group():
    ref = CONFIG["reference_group"]
    spk = pd.DataFrame({"accent_group": [ref, ref, "Vietnamese", "Indian English"], "speaker": ["a", "b", "c", "d"]})
    groups = dict(pooled_groups(spk))
    assert list(groups["ALL"].speaker) == ["a", "b", "c", "d"]
    assert list(groups["OTHERS"].speaker) == ["c", "d"]
