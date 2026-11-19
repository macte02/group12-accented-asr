# Role A: data, evaluation, RQ1 and model scale

Draft. Every number below comes from the generated files in analysis/out/ and scores/. The commands that make them are listed at the end.

## Data

We use the Edinburgh International Accents of English Corpus, EdAcc. It is about 40 hours of Zoom conversations between two people, with 51 first languages. We use its dev and test splits. Together they have 61 conversations and 122 speakers, and no speaker is in both splits. Dev has 9,848 segments, 15.8 hours, and test has 9,289 segments, 16.9 hours. We keep EdAcc's own segments and resample the audio from 32 kHz to 16 kHz. We never feed whole conversations to a model, because Whisper tends to invent text on long audio and silence.

After normalization, 834 dev references and 752 test references are empty because they only held tags, fillers or ignored stretches. These are not scored. That leaves 9,014 dev and 8,537 test utterances, about 31.6 hours.

EdAcc gives every speaker an accent label assigned by linguists. There are 32 labels and many of them have only one or two speakers, which is too few to say anything about. So we merged the labels by region into 13 groups, for example Italian, French, German, Dutch and European into Other European. The mapping is in data/accent_groups.csv and the speaker and minute counts per group are in data/group_counts.csv, made by analysis/accent_counts.py. L1 varieties of English like Irish, Scottish, Jamaican, Nigerian and Indian English stay as their own groups, so we can see whether being a first language variety matters. Speakers labelled "Don't know" form the group Unknown.

The reference group is Mainstream US and Southern British English, 28 speakers when dev and test are pooled, 17 US and 11 Southern British. These are the varieties most English ASR training data comes from. We do not call this group non accented, because everyone has an accent. The test split alone has only 2 Southern British speakers, so a test only reference group would be mostly US English. This is one reason we pool the splits.

Groups with fewer than 4 speakers are marked anecdotal. After pooling only Middle Eastern is anecdotal, with 3 speakers. Most other groups still have only 5 to 15 speakers, so their intervals are wide.

## Evaluation method

All models are scored by one shared pipeline, so every number in the report is comparable.

Normalization runs only at scoring time and is the same for references and hypotheses. It is Whisper's EnglishTextNormalizer, which handles case, punctuation, spelling variants, numbers and contractions and drops fillers like uh and um. On top of that we remove EdAcc's tags like LAUGH and BREATH, drop segments marked IGNORE_TIME_SEGMENT_IN_SCORING, and drop tokens with no letter or digit. While testing on EdAcc we found two problems with Whisper's normalizer and added two fixes.

1. "a hundred" is turned into "one hundred" first. Otherwise a reference "a hundred percent" becomes "a 100%" while Whisper's own output becomes "100%", and that counts as an error. This is skipped right after another number word, as in "a ten a hundred".
2. "oh" and the letter "o" stay words. Whisper's normalizer reads both as zero, so "oh my god" becomes "0 my god" and "o'neal" becomes "0 neal". In EdAcc "OH" is always the interjection. A spoken "zero" still becomes 0.

The normalizer has unit tests, including 20 real EdAcc references.

Scoring uses jiwer. For every utterance we save the number of correct words, substitutions, deletions and insertions, and the word alignment that the error analysis reads. CER is computed from the same normalized text.

The WER of a group is the total number of errors divided by the total number of reference words in the group. It is not the average of utterance WERs, so a short "yeah" counts as one word and not as a whole utterance.

The utterances of one speaker are not independent, so the 95% intervals come from a speaker bootstrap. In each of 1,000 resamples we draw the speakers of each group with replacement, compute the group WER again, and take the 2.5 and 97.5 percentiles. The seed is fixed at 0.

The relative gap of a group is (group WER - reference WER) / reference WER. We report it next to every absolute number, because a better model can shrink the gap in points while the relative gap stays the same. In each resample the reference speakers are drawn again too, so the interval of the gap includes the uncertainty of both groups. The gap in points, group WER - reference WER, and the relative gap in CER get intervals the same way.

Besides the 13 groups we report two pooled groups. "Four hardest pooled" is the four groups with the highest WER for Whisper large-v3, which turn out to be the same four for all 7 models. "All other groups pooled" is all 94 speakers outside the reference group.

For the scale analysis every Whisper size is scored on the same speakers with the same seed, so resample number i draws the same speakers for every size. The change from tiny to large-v3 is computed inside each resample, which gives a paired interval for it.

Nothing in the model comparison, the error analysis or the scale analysis is tuned on dev. So these use dev and test pooled, which gives 122 speakers instead of about 60 per split. The LM experiment tunes its weights on dev, so it is reported on test only, in Table 4.

As a sanity check we compared our overall WERs with the EdAcc paper. Whisper large-v3 gets 16.2% on dev and 17.2% on test. The paper reports 16.4% and 19.7% for Whisper large. Dev matches and test is 2.5 points lower, which can be because large-v3 is a newer model than the one in the paper. wav2vec 2.0 gets 35.5% and 37.2%, against 33.4% and 36.1% in the paper. That is 1 to 2 points higher but in the same range. Our normalizer and our chunking of long segments differ from the paper's setup, which could explain this, but we did not check it.

## RQ1: how big is the gap

Table 1. WER and CER per model and accent group, dev and test pooled, with 95% speaker bootstrap intervals, the number of speakers and the relative gap to the reference group. File: analysis/out/table1.md, all numbers in analysis/out/table1.csv.

Figure 1. WER per accent group for the best model, Whisper large-v3, and the worst, MMS, dev and test pooled. Lines are 95% speaker bootstrap intervals and the dashed lines are the reference group's WER. Groups are sorted by the large-v3 WER. File: analysis/out/figure1.pdf.

Over all speakers Whisper large-v3 is the best model with 16.7% WER, followed by medium 18.4%, small 20.6%, base 24.8% and tiny 30.2%. The CTC models without an LM are much worse, wav2vec 2.0 with 36.4% and MMS with 40.1%.

The main result is that there is no single accent gap. If we pool all 94 speakers outside the reference group, large-v3 gets 16.9% against 15.5% for the reference group. That is 1.4 points, a relative gap of +9%, and the 95% interval goes from -4% to +27%, so it includes zero. The same is true for every model. The pooled relative gap of all other groups is between +4% and +11% for all 7 models and its interval always includes zero.

Instead the gap sits in four groups. For large-v3 these are Vietnamese with 27.1% WER and a relative gap of +75% (interval +38% to +120%), Other East & Southeast Asian with 21.0% and +35% (+7% to +73%), Jamaican English with 21.0% and +36% (-12% to +105%) and Nigerian English with 20.0% and +29% (+8% to +53%). Jamaican English has only 6 speakers, so its interval is very wide. Pooled, these four groups have 29 speakers and a WER of 22.0%. That is 6.5 points above the reference group (3.5 to 9.8) and a relative gap of +42% (+21% to +69%).

The ranking of the groups is almost the same for every model. The same four groups are the four hardest for all 7 models, and the rank correlation between each model's group WERs and large-v3's is between 0.96 and 0.99 (analysis/out/ranking.csv). So the hardest accents are hard for every model we tried, not just for one architecture.

The other groups are close to the reference group. Spanish & Latin American, Eastern European, Other African English and Unknown are 1 to 2 points above it for large-v3, and their intervals include zero. Some groups are even below it. Other European gets 13.3% for large-v3, a relative gap of -14% (-26% to +3%), and for Whisper tiny and base, wav2vec 2.0 and MMS it is clearly below the reference, by about 16% to 20%. Indian English gets 12.5% (-19%, interval -49% to +21%) and Irish & Scottish English 13.9% (-10%). Middle Eastern is lowest at 12.1% but has only 3 speakers.

Two things differ from what we expected. First, the EdAcc paper lists Indian English among the hardest accents. In our data Indian English is below the reference group for every model, but it has only 5 speakers and a wide interval, so we cannot say much about it. Jamaican and Nigerian English are hard here too, which matches the paper. Second, being a first language variety of English does not make an accent easy. Jamaican and Nigerian English are L1 varieties and among the hardest, while Irish & Scottish English sit at or below the reference.

CER gives the same picture. For the four hardest groups pooled the relative gap in CER is +42% for large-v3, the same as in WER, and for the single groups the two relative gaps of large-v3 are within 8 points of each other.

Our RQ1 hypothesis had two parts. "Every model is worse on accented speech" holds for the four hardest groups, for all 7 models, but not for accented speech in general. "wav2vec 2.0 has the largest relative gap" is not supported. For the four hardest groups pooled the relative gap is +38% for wav2vec 2.0, +33% for MMS and between +37% and +47% for the Whisper sizes, and the intervals overlap a lot. In points wav2vec 2.0 does have the largest gap, 13.3 points against 6.5 for large-v3. But its reference WER is already 34.9%, so relative to that the gap is about the same size as Whisper's.

## RQ3: does a bigger Whisper close the gap

Figure 4. Top: WER against Whisper size for every accent group, from tiny, 39M parameters, to large-v3, 1550M, on a log scale. Bottom: the relative gap of every group to the reference group at each size. The band in the top panel is the reference group's 95% interval and the band in the bottom panel is the interval of the four hardest groups pooled. File: analysis/out/figure4.pdf, numbers in analysis/out/scale.csv and analysis/out/scale_summary.csv.

Going from tiny to large-v3 lowers the WER of every group. The reference group goes from 28.0% to 15.5% and the four hardest groups pooled from 40.5% to 22.0%. Most of the drop happens between tiny and small. From medium to large-v3 the lines only move by about 2 points.

In points the gap of the four hardest groups shrinks from 12.5 to 6.5. The change is -6.0 points with a paired interval of -8.8 to -3.1, so large-v3 closes 48% of the tiny gap (34% to 63%). But the relative gap barely moves. It is +45% for tiny and +42% for large-v3, and the change of -3 points has an interval of -15 to +11. On the way it dips to +37% for small and then goes back up. So a bigger model lowers every line by about the same factor. The gap in points gets smaller because all the WERs get smaller, not because the accented groups gain more than the reference group.

The single groups do not all move the same way. Nigerian English is the only group where the relative gap clearly shrinks, from +43% to +29% (change -15 points, -33 to -0.4). Jamaican English goes from +52% to +36%, but the interval of that change includes zero. Vietnamese goes the other way. Its gap in points only shrinks from 14.4 to 11.6, and its relative gap grows from +52% to +75% (change +23 points, +5 to +45). So for Vietnamese speakers the larger models help less than for the reference group. Other East & Southeast Asian stays about the same, +32% to +35%. Spanish & Latin American speakers also gain a bit less than the reference group, from +1% to +11%.

Our RQ3 hypothesis was that scale lowers WER for everyone but closes the relative gap only partly. The first part holds. For the second part, scale closes about half of the gap in points but almost none of the relative gap for the four hardest groups pooled. It does close part of the relative gap for Nigerian and maybe Jamaican English, and it makes it bigger for Vietnamese.

## Numbers for the closing sentence

The plan asks for one sentence of the form "The gap is X points of WER, it consists mostly of [error type], going from Whisper tiny to large-v3 closes Y% of it and the LM closes Z%." From role A's results:

- X: for the four hardest groups pooled the gap is 6.5 points of WER with Whisper large-v3 (95% interval 3.5 to 9.8), a relative gap of +42%. With Whisper tiny it is 12.5 points. All other accented speakers together are only 1.4 points behind the reference group, which is not significant.
- Y: going from tiny to large-v3 closes 48% of the gap in points (34% to 63%), but the relative gap only goes from +45% to +42%.
- The error type comes from role C's RQ2 results and Z from role B's Table 4.

A possible version: "The gap is about 6.5 points of WER for the four hardest accent groups, it consists mostly of [error type], going from Whisper tiny to large-v3 closes about half of it in points but almost none of it relative to the reference group, and the LM closes Z%."

## How the exhibits are made

```
python -m pipeline.score <model> dev
python -m pipeline.score <model> test
python -m pipeline.aggregate <model> all     for all 7 models
python -m analysis.table1                    Table 1   -> analysis/out/table1.md, table1.csv
python -m analysis.figure1                   Figure 1  -> analysis/out/figure1.pdf, .png, ranking.csv
python -m analysis.figure4                   Figure 4  -> analysis/out/figure4.pdf, .png, scale.csv, scale_summary.csv
```
