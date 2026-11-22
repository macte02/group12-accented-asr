# Role C: corpus diversity, error analysis (RQ2) and qualitative sample

Draft. Every number below comes from the generated files in `analysis/out/` and `figures/`. The commands that make them are listed at the end.

## Dataset diversity and balance

To check whether merging EdAcc's 32 accent labels into 13 regional groups produces a reasonably balanced test set, and whether any accent group is dominated by a single speaker, we compute Shannon entropy $H$, Rényi entropy $H_\alpha$ ($\alpha \in \{0.5, 2.0\}$), and Total Variation Distance (TVD) from a uniform distribution. The results are in `analysis/out/entropy_inter.csv` and `analysis/out/entropy_intra.csv`.

Across the 32 raw accents (17,551 scored utterances, 305,088 reference words, 31.6 hours, 122 speakers), utterance-level Shannon entropy is 4.55 bits out of $\log_2 32 = 5.00$ bits (normalized entropy 0.909), and TVD from uniform is 0.343, meaning 34.3% of utterances would have to move between accents to make all raw labels equal. Grouping into 13 regional buckets raises normalized utterance entropy to 0.963 (3.56 out of 3.70 bits) and cuts utterance TVD nearly in half to 0.175.

Speaker counts are more skewed than utterance counts. Across the 13 groups, speaker-level normalized entropy is 0.924 and TVD is 0.247. Rényi entropy drops from 3.56 bits at $\alpha = 0.5$ (which weights rare groups) to 3.15 bits at $\alpha = 2.0$ (which weights large groups), reflecting that US & Southern British has 28 speakers (18.3% of all reference words) while smaller groups have 3 to 6 speakers.

Within each group, utterances are well distributed across speakers. Normalized speaker evenness is between 0.888 and 0.985 in 11 of the 13 groups, including the four hardest groups: Jamaican English (6 speakers, evenness 0.985), Other East & Southeast Asian (8 speakers, evenness 0.984), Vietnamese (10 speakers, evenness 0.965), and Nigerian English (5 speakers, evenness 0.843). Only Middle Eastern has fewer than 4 speakers (3 speakers, evenness 0.956) and is marked anecdotal. Single-language groups such as Vietnamese, Jamaican English, and Nigerian English have zero L1 entropy (1 native language), whereas composite regional groups such as Other East & Southeast Asian span up to 5 L1s (L1 entropy 1.97 bits).

## RQ2: error types across accents and models

Figure 2 (`figures/error_types.pdf`, numbers in `analysis/out/error_types_all.csv`) splits WER into substitutions, deletions, and insertions per 100 reference words for `Whisper large-v3`, `wav2vec 2.0`, and `MMS` on dev and test pooled.

Whisper and the CTC models fail in opposite ways. `Whisper large-v3` is deletion-dominated across all groups (8.6% deletions, 5.8% substitutions, and 2.3% insertions overall; `Whisper small` shows the same pattern at 9.1% deletions, 7.7% substitutions, and 3.7% insertions). Because Whisper has an autoregressive text decoder, it rarely outputs phonetic nonsense; instead, it drops unstressed function words or skips repeated-word disfluencies. By contrast, greedy `wav2vec 2.0` and `MMS` are heavily substitution-dominated (20.6% substitutions vs. 13.1% deletions for `wav2vec 2.0`, and 22.0% vs. 16.1% for `MMS`), because acoustic vowel and consonant shifts turn directly into misrecognized words without a language model.

On the four hardest groups pooled, `Whisper large-v3` rises from 15.5% to 22.0% WER (+6.5 points). Of those 6.5 extra errors per 100 reference words, +3.2 points are substitutions (5.0% to 8.2%), +2.7 points are deletions (8.0% to 10.7%), and +0.6 points are insertions (2.5% to 3.1%). Deletions remain the largest single error type in the hardest groups (10.7% vs. 8.2% substitutions), while substitutions show the largest relative jump (+64% vs. +34% for deletions). On `wav2vec 2.0`, substitutions account for +10.0 points of the +13.3-point gap (18.7% to 28.7%).

Individual hard groups do not all fail for the same reason. For `Whisper large-v3`, Vietnamese spikes in both deletions (about 15%) and substitutions (about 9%), whereas Jamaican English actually has slightly fewer deletions (about 7.5%) than US & Southern British (about 8.0%), and its gap comes from substitutions (about 10%) and insertions (about 3.8%).

Two conversational and model artifacts account for a substantial share of raw deletions and insertions across all accents:

1. Repeated-word disfluency deletions: when speakers stutter or repeat a word (such as `"i i"` reduced to `"i"`), Whisper cleans up the repetition, which counts as a deletion. These repeat deletions make up 17.1% of all deletions in `Whisper large-v3` (17.4% in `Whisper small`), compared to 9.2% in `wav2vec 2.0` and 11.2% in `MMS`.
2. Short-clip hallucinations: on utterances with at most 2 reference words where a model inserts 4 or more words (such as YouTube outro phrases on `"yeah"` or `"okay"`), hallucination bursts make up 25.1% of all insertions in `Whisper small`. Scaling to `Whisper large-v3` cuts that share to 6.2% (and it is 0.7% in `wav2vec 2.0`).

Adding the LibriSpeech 4-gram LM on test (`analysis/out/error_types_lm_test.csv`) reduces errors almost entirely by fixing substitutions. On `wav2vec 2.0`, test substitutions drop by 3.79 points overall (from 37.2% to 33.4% total WER) and by 5.21 points on the four hardest groups pooled, while deletions rise slightly (+0.45 points on the four hardest groups) and insertions barely move (-0.09 points). On `MMS`, test substitutions drop by 6.33 points overall (8.90 points on the four hardest groups) while deletions increase by 1.73 points (2.90 points on the four hardest groups), because the LM suppresses uncertain phonetic guesses rather than outputting wrong words.

## RQ2: outside factors (word rarity, utterance length, tags and speakers)

To test whether the accent gap is driven by vocabulary, utterance length, background noise, or a few outlier speakers rather than accent itself, we examine four external correlates (`analysis/out/correlations_words.csv`, `correlations_utterance.csv`, `correlations_tags.csv`, `speaker_wers.csv`, and Figure 3 in `figures/correlations.pdf`).

First, word rarity strongly affects error rates (`wordfreq` English Zipf frequency, counting substitutions plus deletions per reference word; Figure 3A). For `Whisper large-v3`, rare words ($\text{Zipf} < 3.5$, such as proper nouns and specialized terms) fail 45.4% of the time in the four hardest groups vs. 29.8% in the reference group, compared to 21.0% vs. 12.0% for mid-frequency words ($\text{Zipf } 3.5\text{--}5.0$) and 18.1% vs. 12.8% for common words ($\text{Zipf} > 5.0$). On `wav2vec 2.0`, rare words fail 82.3% of the time in the four hardest groups (64.7% in the reference group), compared to 42.8% vs. 30.7% for common words. Crucially, the relative accent gap holds across every frequency tier, including everyday common words.

Second, word length affects Whisper and CTC models in opposite directions. On `Whisper large-v3`, short words (1 to 3 letters) have the highest error rate (19.5% in the hardest four groups, 14.2% in reference) and long words (7 or more letters) have the lowest (15.1% and 9.2%), because Whisper's decoder easily reconstructs multi-syllable words from context while dropping short unstressed function words. On `wav2vec 2.0` and `MMS`, medium and long words fail more often (49.5% to 53.5% in the hardest four) than short words (40.9% to 45.3%) because character-level CTC struggles with longer spellings.

Third, short conversational turns have much higher per-utterance WER. Utterance word count correlates negatively with utterance WER across all models (Spearman $\rho = -0.21$ for `Whisper large-v3`, $\rho = -0.67$ for `wav2vec 2.0`, and $\rho = -0.70$ for `MMS`, all $p < 10^{-175}$). For `Whisper large-v3`, median utterance WER is 66.7% on 1 to 3 word turns (100.0% for both CTC models) vs. 11.5% on turns of 15 or more words (30.0% for `wav2vec 2.0`, 33.3% for `MMS`).

Fourth, conversational and acoustic tags explain local error spikes on tagged clips, not the corpus-wide accent gap. Most of the dataset (15,191 of 17,551 utterances, 86.6%) has no tags at all, and its pooled WER is 16.5% on `Whisper large-v3` (35.8% on `wav2vec 2.0`). Clips with `<OVERLAP>` (422 utterances) jump to 22.2% on `Whisper large-v3` and 44.9% on `wav2vec 2.0`, and clips with `<FOREIGN>` or `<DTMF>` (594 utterances) reach 21.5% and 42.6%. Clips with `<LAUGH>` (1,371 utterances) have lower WER (13.9% on `Whisper large-v3`) because laughter typically occurs in simple social phrases and the tag itself is stripped before scoring.

Fifth, speaker-level WER distributions (Figure 3B) confirm that high error rates in the four hardest groups are spread across speakers rather than caused by one outlier. For `Whisper large-v3`, the US & Southern British speaker median is 13.5% (range 5.4% to 26.1%). All four hardest groups have much higher speaker medians: Vietnamese at 28.6% (15.5% to 44.9%, where even the easiest speaker sits above the reference median), Other East & Southeast Asian at 21.0% (12.0% to 31.5%), Jamaican English at 20.5% (7.7% to 41.6%), and Nigerian English at 20.1% (12.4% to 24.0%).

## Qualitative error listening

To inspect concrete failure modes by ear, `analysis/sample_listening.py` draws a stratified sample of 46 utterances (`analysis/out/listening_sample.csv`): 6 each from the four hardest groups and US & Southern British, and 4 each from Indian English, Irish & Scottish English, Other African English, and Spanish & Latin American. Clips are restricted to clean sentences of 5 to 22 words without `<OVERLAP>`, `<FOREIGN>`, `<DTMF>`, or `<NO-SPEECH>` tags, with at least one word substitution and at most 2 clips per speaker, split evenly across Role A (16), Role B (15), and Role C (15).

Initial inspection of the Jamaican English sample already illustrates two distinct error mechanisms:

- Phonetic consonant/vowel shift (`dev-07619`): reference `"cause boarding is very expensive"` becomes `"his wording is very expensive"` in `Whisper large-v3`, where consonant gliding and vowel shift turn `boarding` into a phonetically close English word (`wording`).
- Language-model regularization over dialect grammar (`test-07155`): reference `"the storage on my phone not so wonderful"` becomes `"the storage on my phone is so wonderful"`, where Whisper replaces dialectal zero-copula negation (`not`) with standard English (`is`), reversing the speaker's meaning.

Team annotation of all 46 clips into five categories (`Phonological shift`, `Dialect grammar / LM bias`, `Word boundary / reduction`, `Rare / OOV word`, and `Disfluency / acoustic artifact`) will supply the final qualitative table for the report.

## Numbers for the closing sentence

From Role C's RQ2 results (for `Whisper large-v3` on dev and test pooled):

- Overall in Whisper, deletions are the largest single error type (8.6% deletions vs. 5.8% substitutions and 2.3% insertions across all speakers; 10.7% deletions vs. 8.2% substitutions and 3.1% insertions in the four hardest groups).
- Looking specifically at the +6.5-point WER gap between the four hardest groups and the reference group, +3.2 points (49%) are substitutions, +2.7 points (42%) are deletions, and +0.6 points (9%) are insertions. On CTC models (`wav2vec 2.0`), substitutions make up 75% of the gap (+10.0 of +13.3 points).

A possible version combining Roles A, B, and C: "The gap is about 6.5 points of WER for the four hardest accent groups, consisting mostly of substitutions and deletions (+3.2 and +2.7 points on Whisper large-v3), going from Whisper tiny to large-v3 closes about half of it in points but almost none of it relative to the reference group, and the 4-gram LM closes roughly 10% to 13% of CTC errors by fixing substitutions without closing the relative accent gap."

## How the exhibits are made

```
python -m analysis.entropy                 Entropy tables  -> analysis/out/entropy_inter.csv, entropy_intra.csv
python -m analysis.error_types             Figure 2        -> figures/error_types.pdf, .png, error_types_all.csv, error_types_lm_test.csv
python -m analysis.correlations            Figure 3        -> figures/correlations.pdf, .png, correlations_words.csv, correlations_utterance.csv, correlations_tags.csv, speaker_wers.csv
python -m analysis.sample_listening        Listening sheet -> analysis/out/listening_sample.csv
python -m analysis.export_listening_clips  46 WAV clips    -> analysis/out/listening_clips/*.wav
```