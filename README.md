# Group 12: ASR on heavily accented English

Shared pipeline for the project. Everyone scores through it, so every number in the report is comparable.
Nobody computes WER their own way.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            (Linux/Mac: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pipeline.build_utterances
python -m pytest tests
```

`build_utterances` downloads EdAcc (about 7 GB, into the Hugging Face cache) the first time.

## Layout

| Path | What | Who writes it |
| --- | --- | --- |
| `data/utterances.csv` | one row per utterance: id, split, speaker, conversation, accent, accent group, l1, L1 English, gender, duration, reference | A |
| `data/accent_groups.csv` | accent label -> accent group (see below) | A |
| `hyp/<model>.<split>.jsonl` | one line per utterance: `{"utt_id", "hyp", "runtime"}`, raw model output | B |
| `scores/<model>.<split>.csv` | per-utterance word and character counts, normalized texts | `pipeline.score` |
| `align/<model>.<split>.jsonl` | word alignment per utterance: `[op, ref_word, hyp_word]` with op = equal, substitute, delete, insert | `pipeline.score` |
| `scores/<model>.<split>.groups.csv` | WER/CER per accent group with 95% intervals and the relative gap | `pipeline.aggregate` |
| `analysis/` | scripts that make the report's tables and figures | everyone |
| `config.yaml` | decoding settings, reference group, bootstrap settings | change here only |

Splits are called `dev` (EdAcc validation) and `test`. Utterance ids are `<split>-<row index in EdAcc's split>`,
e.g. `dev-00042`.

## Running a model and scoring it

```
python -m pipeline.run_whisper small dev --ids data/smoke200.dev.txt
python -m pipeline.score whisper-small dev
python -m pipeline.score whisper-small test
python -m pipeline.aggregate whisper-small all
```

Any model runner just has to write `hyp/<model>.<split>.jsonl` in the format above.
Load audio with `pipeline.edacc.iter_audio(split, ids)`: it yields `(utt_id, 16 kHz float32 array)`
for EdAcc's own segments.

## Which split each result uses

- Model comparison and error analysis (RQ1, RQ2, the Whisper scale part of RQ3): dev and test pooled,
  `aggregate <model> all`. No model is tuned on dev, and pooling doubles the speakers from 60 to 122,
  so most accent groups get enough speakers to report.
- The LM experiment (Table 4): the LM weight is tuned on dev, so its results are reported on test only.

## Rules the scorer follows

- Normalization (`pipeline/normalize.py`) runs only at scoring time, on references and hypotheses alike:
  Whisper's EnglishTextNormalizer (case, punctuation, spelling variants, numbers, contractions, uh/um),
  EdAcc's tags removed, `IGNORE_TIME_SEGMENT_IN_SCORING` segments dropped. Tested in `tests/test_normalize.py`,
  including 20 real EdAcc references.
- Two additions to Whisper's normalizer, both found while testing on EdAcc:
  - "a hundred" becomes "one hundred" first, because Whisper's normalizer otherwise leaves "a 100%" against
    Whisper's own "100%". It is skipped right after another number word ("a ten a hundred").
  - "oh" and the letter "o" stay words. Whisper's normalizer reads both as zero ("oh my god" -> "0 my god",
    "o'neal" -> "0 neal"). In EdAcc "OH" is always the interjection, and "or" heard as "oh" should show up
    as a near-miss in the error analysis, not as "or -> 0". A spoken "zero" still becomes "0".
- Utterances whose normalized reference is empty (only tags, only fillers, ignored) are not scored.
- Group WER = total errors / total reference words, never an average of utterance WERs.
- 95% intervals: 1,000 bootstrap resamples of speakers within each group.
- Relative gap = (group WER - reference WER) / reference WER, reported beside every absolute number.
- Groups with fewer than 4 speakers are marked `anecdotal`.

## Decoding (role B)

`config.yaml` uses Whisper's standard decoding: beam search at temperature 0, and a retry at higher
temperatures only when the output looks like a repetition loop (compression ratio above 2.4) or has low
confidence. The seed is reset before every utterance, so reruns give the same text. With temperature 0 alone,
Whisper small got stuck in loops on 5 of 200 dev utterances ("it is it is ..." 86 times on a 3-word utterance,
"don't forget to subscribe ..." for "okay"), and those 5 held 197 of its 857 errors.

## Week-1 check

Whisper small and large-v3 on 200 random utterances per split (`data/smoke200.dev.txt`, `data/smoke200.test.txt`),
with the decoding above and the final normalizer.

| Model | Dev WER | Test WER | Pooled WER, 95% interval | Errors (sub / del / ins) | Runtime, 400 utterances on an RTX 4090 |
| --- | --- | --- | --- | --- | --- |
| Whisper small | 22.0% | 17.8% | 19.5% (16.3 to 23.1%) | 645 / 728 / 255 | 4.3 min |
| Whisper large-v3 | 17.0% | 13.4% | 14.9% (12.0 to 17.9%) | 412 / 681 / 149 | 7.2 min |

- The EdAcc paper reports Whisper large at 16.4% dev and 19.7% test. Our dev sample matches. The test sample
  comes out lower, which can be the 200-utterance sample or large-v3 being newer than the paper's model.
  The full test run will tell.
- The retry settings stopped the repetition loops (Whisper small's worst utterance went from 86 inserted words
  to 10). What is left is Whisper small inventing YouTube outros on very short clips: "yeah" became
  "that is all for this video thanks for watching ...", "okay" became "do not forget to subscribe ...".
  That is a model behavior, not a settings problem, and belongs in the error analysis as hallucination.
- Deletions are the largest error type for both models.
- At large-v3's speed, all 33 h of dev + test take about 4 to 5 h on one RTX 4090.

## Things to know about EdAcc

- 122 speakers in 61 conversations, no speaker in both splits. Dev 15.8 h, test 16.9 h of segments.
- The reference group is 17 Mainstream US and 11 Southern British speakers when dev and test are pooled.
  Test alone has only 2 Southern British speakers, so a test-only reference would be mostly US English.
- Tags in the references: `<LAUGH>`, `<DTMF>`, `<OVERLAP>`, `<NO-SPEECH>`, `<FOREIGN>`, `<BREATH>`, `<COUGH>`,
  `<RING>`, `<LIPSMACK>`, `<CLICK>`. `<DTMF>` and `<FOREIGN>` replace stretches of audio that may still contain
  speech, so a model can be charged insertions there. They are kept, as in the EdAcc paper.
- Some segments are long: 641 utterances are over 30 s and the longest is 536 s. Whisper handles them with its
  30 s windows. wav2vec 2.0 and MMS need chunked inference for these, or they run out of GPU memory.
- Whisper leaves out repeated words and false starts ("i i i", "the the"), which count as deletions.
  Worth tagging in the error analysis so they are not read as accent errors.

## Accent groups

Groups merge EdAcc's 32 accent labels by region. Counts per accent and group are in `data/accent_counts.csv`
and `data/group_counts.csv`.

| Group | Accents | Speakers, dev + test | Test only |
| --- | --- | --- | --- |
| US & Southern British (reference) | Mainstream US, Southern British | 28 | 11 |
| Other European | Italian, French, German, Dutch, European | 15 | 3 |
| Spanish & Latin American | Spanish, Catalan, Latin American, Latin, Brazilian | 13 | 8 |
| Irish & Scottish English | Irish, Scottish | 11 | 5 |
| Vietnamese | Vietnamese | 10 | 6 |
| Eastern European | Bulgarian, Lithuanian, Romanian, Eastern European | 9 | 6 |
| Other East & Southeast Asian | Chinese, Indonesian, Indonesian English, Japanese | 8 | 3 |
| Jamaican English | Jamaican | 6 | 4 |
| Nigerian English | Nigerian | 5 | 5 |
| Indian English | Indian | 5 | 3 |
| Other African English | Kenyan, Ghanaian, South African | 5 | 3 |
| Unknown | Don't know | 4 | 2 |
| Middle Eastern | Israeli, Egyptian | 3, anecdotal | 1 |
