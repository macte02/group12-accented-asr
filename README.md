# Group 12: ASR on heavily accented English

Shared pipeline for the project. Everyone scores through it, so every number in
the report is comparable. Nobody computes WER their own way.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            (Linux/Mac: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pipeline.build_utterances
python -m pytest tests
```

`build_utterances` downloads EdAcc (about 7 GB, into the Hugging Face cache) the
first time.

## Layout

| Path                                           | What                                                                                                                       | Who writes it        |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| `data/utterances.csv`                          | one row per utterance: id, split, speaker, conversation, accent, accent group, l1, L1 English, gender, duration, reference | A                    |
| `data/accent_groups.csv`                       | accent label -> accent group (see below)                                                                                   | A                    |
| `hyp/<model>.<split>.jsonl`                    | one line per utterance: `{"utt_id", "hyp", "runtime"}`, raw model output                                                   | B                    |
| `scores/<model>.<split>.csv`                   | per-utterance word and character counts, normalized texts                                                                  | `pipeline.score`     |
| `align/<model>.<split>.jsonl`                  | word alignment per utterance: `[op, ref_word, hyp_word]` with op = equal, substitute, delete, insert                       | `pipeline.score`     |
| `scores/<model>.<split>.groups.csv`            | WER/CER per accent group with 95% intervals and the relative gap                                                           | `pipeline.aggregate` |
| `analysis/`                                    | scripts that make the report's tables and figures                                                                          | everyone             |
| `analysis/style.py`                            | the shared look of every figure (colours, fonts, saving)                                                                   | B                    |
| `cache/logprobs/<model>.<split>/`              | frame log-probabilities of the CTC models, input to the LM step (not in git)                                               | B                    |
| `scores/<model>-lm.tuning.csv`, `.params.json` | the LM's alpha/beta grid on dev and the chosen values                                                                      | B                    |
| `scores/<model>-lm.test.effect.csv`            | Table 4: WER with and without the LM per accent group                                                                      | B                    |
| `figures/`                                     | report figures, PDF and PNG                                                                                                | everyone             |
| `config.yaml`                                  | decoding settings, reference group, bootstrap settings                                                                     | change here only     |

Splits are called `dev` (EdAcc validation) and `test`. Utterance ids are
`<split>-<row index in EdAcc's split>`, e.g. `dev-00042`.

## Running a model and scoring it

```
python -m pipeline.run_whisper small dev --ids data/smoke200.dev.txt
python -m pipeline.score whisper-small dev
python -m pipeline.score whisper-small test
python -m pipeline.aggregate whisper-small all
```

Any model runner just has to write `hyp/<model>.<split>.jsonl` in the format
above. Load audio with `pipeline.edacc.iter_audio(split, ids)`: it yields
`(utt_id, 16 kHz float32 array)` for EdAcc's own segments.

## Which split each result uses

- Model comparison and error analysis (RQ1, RQ2, the Whisper scale part of RQ3):
  dev and test pooled, `aggregate <model> all`. No model is tuned on dev, and
  pooling doubles the speakers from 60 to 122, so most accent groups get enough
  speakers to report.
- The LM experiment (Table 4): the LM weight is tuned on dev, so its results are
  reported on test only.

## Rules the scorer follows

- Normalization (`pipeline/normalize.py`) runs only at scoring time, on
  references and hypotheses alike: Whisper's EnglishTextNormalizer (case,
  punctuation, spelling variants, numbers, contractions, uh/um), EdAcc's tags
  removed, `IGNORE_TIME_SEGMENT_IN_SCORING` segments dropped. Tested in
  `tests/test_normalize.py`, including 20 real EdAcc references.
- Two additions to Whisper's normalizer, both found while testing on EdAcc:
  - "a hundred" becomes "one hundred" first, because Whisper's normalizer
    otherwise leaves "a 100%" against Whisper's own "100%". It is skipped right
    after another number word ("a ten a hundred").
  - "oh" and the letter "o" stay words. Whisper's normalizer reads both as zero
    ("oh my god" -> "0 my god", "o'neal" -> "0 neal"). In EdAcc "OH" is always
    the interjection, and "or" heard as "oh" should show up as a near-miss in
    the error analysis, not as "or -> 0". A spoken "zero" still becomes "0".
- Utterances whose normalized reference is empty (only tags, only fillers,
  ignored) are not scored.
- Group WER = total errors / total reference words, never an average of
  utterance WERs.
- 95% intervals: 1,000 bootstrap resamples of speakers within each group.
- Relative gap = (group WER - reference WER) / reference WER, reported beside
  every absolute number.
- Groups with fewer than 4 speakers are marked `anecdotal`.

## Decoding (role B)

`config.yaml` uses Whisper's standard decoding: beam search at temperature 0,
and a retry at higher temperatures only when the output looks like a repetition
loop (compression ratio above 2.4) or has low confidence. The seed is reset
before every utterance, so reruns give the same text. With temperature 0 alone,
Whisper small got stuck in loops on 5 of 200 dev utterances ("it is it is ..."
86 times on a 3-word utterance, "don't forget to subscribe ..." for "okay"), and
those 5 held 197 of its 857 errors.

## Role B: all model runs and the LM experiment

### Install

On the GPU machine (model runs), the Setup above plus nothing else:
`transformers` is in requirements.txt.

On the machine that runs the LM step (CPU only; Linux, macOS or WSL; KenLM is
hard to build on plain Windows):

```
pip install --no-deps pyctcdecode && pip install pygtrie hypothesis
pip download --no-deps --no-binary :all: kenlm
tar xzf kenlm-0.3.0.tar.gz && cd kenlm-0.3.0
pip install cython && cython --cplus python/kenlm.pyx -o python/kenlm.cpp && pip install . && cd ..
```

pyctcdecode is installed without its dependencies because its metadata pins
numpy<2; it runs fine on numpy 2. pip will print "pyctcdecode 0.5.0 requires
numpy<2.0.0": that warning is expected and harmless. KenLM's PyPI package ships
C++ generated for older Pythons and fails to compile on Python 3.13;
regenerating it with Cython, as above, fixes that. Optional: KenLM's
`build_binary` tool on your PATH makes the download step also write a binary LM,
which loads much faster.

### 1. Smoke run first (200 utterances per split, as for Whisper)

```
python -m pipeline.run_ctc wav2vec2-large dev --ids data/smoke200.dev.txt
python -m pipeline.score wav2vec2-large dev
```

The EdAcc paper reports 33.4% dev / 36.1% test WER for wav2vec 2.0, so the smoke
number should be in that range. Check the runtime per utterance in the hyp file
before starting the full runs.

### 2. Full runs (each command resumes if interrupted; the smoke utterances are not redone)

```
python -m pipeline.run_whisper tiny dev        (and test; then base, small, medium, large-v3)
python -m pipeline.run_ctc wav2vec2-large dev  (and test)
python -m pipeline.run_ctc mms-1b-all dev      (and test)
python -m pipeline.score <model> <split>       (for each)
python -m pipeline.aggregate <model> all
```

- Rerunning a command after a crash continues where it stopped. `--fresh` starts
  over: use it if you change decoding or chunking settings after a run has
  started, so one file never mixes two settings.
- wav2vec 2.0 and MMS cut segments longer than 20 s into overlapping windows
  (2.5 s of context dropped at each inner edge) and join the windows' centres,
  so the 536 s segments fit in GPU memory. If a long segment still runs out of
  memory, lower `ctc.max_windows_per_batch` in config.yaml.
- Greedy decoding (no LM) is the CTC models' entry in the model comparison. The
  same run saves frame log-probabilities under `cache/` (about 0.4 GB for
  wav2vec 2.0, dev + test) for the LM step.
- MMS writes lower case, wav2vec 2.0 upper case; the normalizer makes them
  comparable.

### 3. The LM experiment (Table 4)

```
python -m pipeline.lm_decode download            # LibriSpeech 4-gram from OpenSLR into data/lm/ (1.3 GB)
python -m pipeline.lm_decode tune wav2vec2-large # alpha/beta grid on 1,000 random dev utterances
python -m pipeline.lm_decode decode wav2vec2-large
python -m pipeline.score wav2vec2-large-lm test
python -m analysis.lm_effect wav2vec2-large      # Table 4 + figures/lm_effect.wav2vec2-large.test.pdf
```

- Copy `cache/logprobs/wav2vec2-large.*` to the LM machine if it is not the GPU
  machine.
- `tune` decodes 1,000 dev utterances for each of the 30 alpha/beta pairs in
  config.yaml and keeps the pair with the lowest pooled WER (same normalizer and
  counting as the scorer). It warns if the best pair is on the edge of the grid:
  widen the grid in config.yaml and tune again. The grid and the greedy WER on
  the same utterances are saved in `scores/wav2vec2-large-lm.tuning.csv`.
- If the 4-gram is too big for the machine's memory, `download --fallback` gets
  the pruned 3-gram (34 MB) and `tune --lm librispeech-3gram-pruned` uses it.
  Say which LM was used in the report.
- Decoding uses all CPU cores but one; if it ever hangs, add `--jobs 1`.
- `analysis.lm_effect` compares the two alignments word by word: errors the LM
  fixed, errors it introduced, how many of the fixed substitutions were
  near-misses (2 letters or fewer apart), and the WER change per group with a
  paired speaker-bootstrap interval.

### Running on Paniikki (Aalto's GPU computer lab)

What we learned running all of this on Paniikki machine `smith` (RTX 3080, 10
GB):

- Students cannot write to `/l` there, so the scripts put everything on the same
  local disk under `/var/tmp/<username>`: the Python environment, EdAcc's audio,
  the models and all outputs. It belongs to that one machine and is not backed
  up: always come back to the same machine, and copy results home or push them
  to git.
- On Aalto desktops `$USER` can be your email address; the scripts use `id -un`
  (your real username).
- **Logging out stops every job you started**, tmux included, and lingering is
  not allowed. So runs only happen while you are logged in (a locked screen is
  fine). Everything resumes, so this only costs time.
- Whisper large-v3 fits on 10 GB only when loaded on the CPU first and then
  moved to the GPU (`run_whisper.py` does this). All 14 runs below took about
  one and a half lab days.

```
mkdir -p /var/tmp/$(id -un) && cd /var/tmp/$(id -un)
git clone git@github.com:macte02/group12-accented-asr.git group12
cd group12
bash scripts/paniikki_setup.sh               # once: environment, PyTorch, tests (about 15 min)
source scripts/paniikki_env.sh               # in every new terminal
bash scripts/run_all.sh                      # the whole queue; leave this terminal open
python -m pipeline.progress                  # in a second terminal: done / total and hours left
tail logs/queue.log                          # what the queue is doing
```

### Full runs (dev 9,014 and test 8,537 scored utterances, all 7 models)

| Model                             | Dev WER | Test WER |
| --------------------------------- | ------- | -------- |
| Whisper tiny                      | 29.55%  | 30.81%   |
| Whisper base                      | 23.83%  | 25.64%   |
| Whisper small                     | 20.10%  | 21.02%   |
| Whisper medium                    | 17.74%  | 19.06%   |
| Whisper large-v3                  | 16.16%  | 17.16%   |
| wav2vec 2.0 large (greedy, no LM) | 35.54%  | 37.24%   |
| MMS 1B all (greedy, no LM)        | 39.21%  | 40.88%   |

The EdAcc paper reports Whisper large at 16.4% / 19.7% and wav2vec 2.0 at 33.4%
/ 36.1% (dev / test). Per-group results with intervals:
`scores/<model>.all.groups.csv`.

## Week-1 check

Whisper small and large-v3 on 200 random utterances per split
(`data/smoke200.dev.txt`, `data/smoke200.test.txt`), with the decoding above and
the final normalizer.

| Model            | Dev WER | Test WER | Pooled WER, 95% interval | Errors (sub / del / ins) | Runtime, 400 utterances on an RTX 4090 |
| ---------------- | ------- | -------- | ------------------------ | ------------------------ | -------------------------------------- |
| Whisper small    | 22.0%   | 17.8%    | 19.5% (16.3 to 23.1%)    | 645 / 728 / 255          | 4.3 min                                |
| Whisper large-v3 | 17.0%   | 13.4%    | 14.9% (12.0 to 17.9%)    | 412 / 681 / 149          | 7.2 min                                |

- The EdAcc paper reports Whisper large at 16.4% dev and 19.7% test. Our dev
  sample matches. The test sample comes out lower, which can be the
  200-utterance sample or large-v3 being newer than the paper's model. The full
  test run will tell.
- The retry settings stopped the repetition loops (Whisper small's worst
  utterance went from 86 inserted words to 10). What is left is Whisper small
  inventing YouTube outros on very short clips: "yeah" became "that is all for
  this video thanks for watching ...", "okay" became "do not forget to subscribe
  ...". That is a model behavior, not a settings problem, and belongs in the
  error analysis as hallucination.
- Deletions are the largest error type for both models.
- At large-v3's speed, all 33 h of dev + test take about 4 to 5 h on one
  RTX 4090.

## Things to know about EdAcc

- 122 speakers in 61 conversations, no speaker in both splits. Dev 15.8 h, test
  16.9 h of segments.
- The reference group is 17 Mainstream US and 11 Southern British speakers when
  dev and test are pooled. Test alone has only 2 Southern British speakers, so a
  test-only reference would be mostly US English.
- Tags in the references: `<LAUGH>`, `<DTMF>`, `<OVERLAP>`, `<NO-SPEECH>`,
  `<FOREIGN>`, `<BREATH>`, `<COUGH>`, `<RING>`, `<LIPSMACK>`, `<CLICK>`.
  `<DTMF>` and `<FOREIGN>` replace stretches of audio that may still contain
  speech, so a model can be charged insertions there. They are kept, as in the
  EdAcc paper.
- Some segments are long: 641 utterances are over 30 s and the longest is 536 s.
  Whisper handles them with its 30 s windows. wav2vec 2.0 and MMS need chunked
  inference for these, or they run out of GPU memory.
- Whisper leaves out repeated words and false starts ("i i i", "the the"), which
  count as deletions. Worth tagging in the error analysis so they are not read
  as accent errors.

## Accent groups

Groups merge EdAcc's 32 accent labels by region. Counts per accent and group are
in `data/accent_counts.csv` and `data/group_counts.csv`.

| Group                             | Accents                                            | Speakers, dev + test | Test only |
| --------------------------------- | -------------------------------------------------- | -------------------- | --------- |
| US & Southern British (reference) | Mainstream US, Southern British                    | 28                   | 11        |
| Other European                    | Italian, French, German, Dutch, European           | 15                   | 3         |
| Spanish & Latin American          | Spanish, Catalan, Latin American, Latin, Brazilian | 13                   | 8         |
| Irish & Scottish English          | Irish, Scottish                                    | 11                   | 5         |
| Vietnamese                        | Vietnamese                                         | 10                   | 6         |
| Eastern European                  | Bulgarian, Lithuanian, Romanian, Eastern European  | 9                    | 6         |
| Other East & Southeast Asian      | Chinese, Indonesian, Indonesian English, Japanese  | 8                    | 3         |
| Jamaican English                  | Jamaican                                           | 6                    | 4         |
| Nigerian English                  | Nigerian                                           | 5                    | 5         |
| Indian English                    | Indian                                             | 5                    | 3         |
| Other African English             | Kenyan, Ghanaian, South African                    | 5                    | 3         |
| Unknown                           | Don't know                                         | 4                    | 2         |
| Middle Eastern                    | Israeli, Egyptian                                  | 3, anecdotal         | 1         |

## Role C: Error analysis and diversity metrics

Each script reads `data/utterances.csv`, `scores/`, and `align/`, writes summary
tables to `analysis/out/`, and saves report figures to `figures/` (`.pdf` and
`.png`):

```
python -m analysis.entropy           # inter- and intra-accent Shannon/Rényi entropy -> analysis/out/entropy_*.csv
python -m analysis.error_types       # S/D/I breakdown, disfluency/hallucination rates, LM shift -> figures/error_types.pdf
python -m analysis.correlations      # Zipf word rarity, utterance length, tags, speaker spread -> figures/correlations.pdf
python -m analysis.sample_listening  # stratified 46-utterance sample -> analysis/out/listening_sample.csv
```

To export the 46 sampled utterances as 16 kHz mono WAV files for team listening
(requires cached EdAcc audio; excluded from git by `*.wav` in `.gitignore`):

```
python -m analysis.export_listening_clips
```
