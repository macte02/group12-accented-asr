"""Role B: the LM effect table (Table 4), end to end through the shared scorer, and the Whisper runner loop."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis.lm_effect import compare, effect_table, figure, per_utterance

REF_GROUP = "US & Southern British"


def test_compare_counts_word_level_transitions():
    base = [["equal", "the", "the"], ["substitute", "cat", "cap"], ["delete", "sat", ""],
            ["insert", "", "uh"], ["substitute", "on", "in"], ["equal", "a", "a"], ["substitute", "mat", "map"]]
    lm = [["equal", "the", "the"], ["equal", "cat", "cat"], ["delete", "sat", ""],
          ["substitute", "on", "an"], ["substitute", "a", "the"], ["substitute", "mat", "map"]]
    c = compare(base, lm)
    assert c["fixed_sub"] == 1 and c["fixed_near_miss"] == 1      # cat->cap is 1 edit away
    assert c["introduced_sub"] == 1                                # a was right, now wrong
    assert c["changed"] == 1                                       # on: in -> an
    assert c["fixed_del"] == 0 and c["introduced_del"] == 0        # sat deleted both times: unchanged
    assert (c["ins_base"], c["ins_lm"]) == (1, 0)


def test_compare_refuses_mismatched_references():
    with pytest.raises(ValueError):
        compare([["equal", "a", "a"]], [["equal", "b", "b"]])


def write_project(root, refs, base_hyps, lm_hyps, speakers, groups):
    (root / "data").mkdir()
    for d in ("hyp", "scores", "align"):
        (root / d).mkdir()
    ids = [f"test-{i:05d}" for i in range(len(refs))]
    pd.DataFrame({
        "utt_id": ids, "split": "test", "speaker": speakers, "conversation": "C1",
        "accent": groups, "accent_group": groups, "raw_accent": "", "l1": "", "l1_english": "",
        "gender": "", "duration": 3.0, "reference": refs,
    }).to_csv(root / "data" / "utterances.csv", index=False)
    for name, hyps in (("m", base_hyps), ("m-lm", lm_hyps)):
        with open(root / "hyp" / f"{name}.test.jsonl", "w") as f:
            for u, h in zip(ids, hyps):
                f.write(json.dumps({"utt_id": u, "hyp": h, "runtime": 0.1}) + "\n")


@pytest.fixture()
def project(tmp_path, monkeypatch):
    import pipeline.edacc
    import pipeline.score

    refs = ["THE CAT SAT ON THE MAT", "I WENT HOME", "<LAUGH>", "WE MET THERE",
            "THE CAT SAT ON THE MAT", "I WENT HOME", "WE MET THERE", "SHE SAID NO"]
    base = ["The cap sat on the mat.", "I went home.", "ha", "We met their.",
            "The cap sat on a mat.", "I want home home.", "We met there.", "She said no."]
    lm = ["The cat sat on the mat.", "I went home.", "ha", "We met there.",
          "The cat sat on a mat.", "I want home.", "We met here.", "She said no."]
    speakers = ["S1", "S1", "S1", "S2", "N1", "N1", "N2", "N2"]
    groups = [REF_GROUP] * 4 + ["Nigerian English"] * 4
    write_project(tmp_path, refs, base, lm, speakers, groups)
    monkeypatch.setattr(pipeline.score, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline.edacc, "UTTERANCES_CSV", tmp_path / "data" / "utterances.csv")
    pipeline.score.score("m", "test")
    pipeline.score.score("m-lm", "test")
    return tmp_path


def test_effect_table_end_to_end(project):
    from pipeline.edacc import load_utterances

    utt = per_utterance("m", "test", root=project)
    assert len(utt) == 7                                           # <LAUGH> is not scored
    t = effect_table(utt, load_utterances(), n_boot=200).set_index("group")
    ref, nig, alln = t.loc[REF_GROUP], t.loc["Nigerian English"], t.loc["ALL"]
    # reference: 12 words; cap->cat and their->there fixed (both within 2 letters: near-misses)
    assert ref.ref_words == 12 and ref.wer_no_lm == pytest.approx(2 / 12) and ref.wer_lm == 0
    assert ref.fixed == 2 and ref.introduced == 0 and ref.near_miss_share_of_fixed_sub == 1.0
    # Nigerian: 15 words; errors cap, the->a, went->want, extra "home" = 4. The LM fixes cap,
    # removes the extra "home", keeps the->a and want, and introduces there->here: 3.
    assert nig.fixed == 1 and nig.introduced == 1 and (nig.ins_no_lm, nig.ins_lm) == (1, 0)
    assert nig.wer_no_lm == pytest.approx(4 / 15) and nig.wer_lm == pytest.approx(3 / 15)
    assert nig.rel_change == pytest.approx(-1 / 4)
    # all: 27 words, 6 errors -> 3, matching the scorer's printed 22.22% and 11.11%
    assert alln.ref_words == 27 and alln.wer_no_lm == pytest.approx(6 / 27) and alln.rel_change == -0.5
    assert ref.rel_change_lo <= ref.rel_change <= ref.rel_change_hi
    assert list(t.index)[0] == REF_GROUP and list(t.index)[-1] == "ALL"


def test_figure_is_written(project, tmp_path):
    from pipeline.edacc import load_utterances

    t = effect_table(per_utterance("m", "test", root=project), load_utterances(), n_boot=50)
    figure(t.assign(group=t.group), "wav2vec2-large", "test", folder=tmp_path / "figs")
    assert (tmp_path / "figs" / "lm_effect.wav2vec2-large.test.pdf").stat().st_size > 1000
    assert (tmp_path / "figs" / "lm_effect.wav2vec2-large.test.png").exists()


def test_no_change_gives_zero_interval():
    utt = pd.DataFrame({"utt_id": ["a", "b", "c"], "ref_words": [10, 10, 10], "errors_base": [1, 2, 3],
                        "errors_lm": [1, 2, 3], **{k: 0 for k in ["fixed_sub", "fixed_del", "fixed_near_miss",
                        "introduced_sub", "introduced_del", "changed", "ins_base", "ins_lm"]}})
    utts = pd.DataFrame({"utt_id": ["a", "b", "c"], "speaker": ["x", "y", "z"], "accent_group": [REF_GROUP] * 3})
    row = effect_table(utt, utts, n_boot=100).set_index("group").loc[REF_GROUP]
    assert row.rel_change == 0 and row.rel_change_lo == 0 and row.rel_change_hi == 0
    assert bool(row.anecdotal) is True                             # 3 speakers < 4


def test_whisper_loop_resets_seed_and_resumes(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from pipeline import run_whisper
    from pipeline.runlog import HypWriter

    seeds = []
    monkeypatch.setattr(torch, "manual_seed", lambda s: seeds.append(s))

    class FakeWhisper:
        def transcribe(self, wav, fp16, **decoding):
            assert decoding["beam_size"] == 5 and decoding["temperature"][0] == 0.0
            assert decoding["condition_on_previous_text"] is False
            return {"text": f"  {len(wav)} samples "}

    audio = [(f"dev-{i:05d}", np.zeros(16000 * (i + 1), dtype=np.float32)) for i in range(3)]
    path = tmp_path / "whisper-x.dev.jsonl"
    with HypWriter(path) as out:
        run_whisper.transcribe_all(audio[:2], FakeWhisper(), out, fp16=False)
    with HypWriter(path) as out:
        run_whisper.transcribe_all([a for a in audio if a[0] not in out.done], FakeWhisper(), out, fp16=False)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert [r["hyp"] for r in rows] == ["16000 samples", "32000 samples", "48000 samples"]
    assert seeds == [0, 0, 0]
