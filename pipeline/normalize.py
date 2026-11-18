"""Text normalization, applied to references and hypotheses alike, only at scoring time.

Whisper's EnglishTextNormalizer handles casing, punctuation, spelling variants, numbers
("ELEVEN" -> "11") and fillers (uh, um, hmm), and drops anything inside <...>, [...] or (...).
On top of that, EdAcc segments marked IGNORE_TIME_SEGMENT_IN_SCORING are dropped:
normalize() returns "" for them and the scorer skips every utterance whose reference is empty.

One addition to Whisper's normalizer: "a hundred" becomes "one hundred" first. Whisper's number
normalizer turns "a hundred percent" into "a 100%" but "100%" into "100%", which would charge
a deletion for pure formatting (24 EdAcc references say "a hundred/thousand/million").
It is skipped right after another number word, where "ten one hundred" would merge into "10100".

Second addition: "oh" and the letter "o" stay words. Whisper's number normalizer reads both as zero
("oh my god" -> "0 my god", "three oh well" -> "30 well", "shaquille o'neal" -> "0 neal"). In EdAcc's
1,367 "OH"s it is always the interjection, and as "0" it hides near-misses like "or" -> "oh" from the
error analysis. A spoken "zero" still becomes "0".

Last, tokens with no letter or digit are dropped. Whisper writes trailing-off speech as "…", which its
normalizer turns into "..." and only partly strips, leaving a "." that would be scored as a word.
"""
import re

from whisper.normalizers import EnglishTextNormalizer

IGNORE_MARK = "IGNORE_TIME_SEGMENT_IN_SCORING"
_TAG = re.compile(r"<[^<>]*>")
_A_NUMBER = re.compile(r"\ba (hundred|thousand|million|billion)\b", re.IGNORECASE)
_OH = re.compile(r"\b(oh|o)\b", re.IGNORECASE)
_KEEP = {"oh": "keepwordoh", "o": "keepwordo"}  # letters only, so Whisper's normalizer leaves them alone
_NUMBER_WORDS = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
    "million billion".split()
)
_whisper = EnglishTextNormalizer()


def _one_hundred(m):
    before = m.string[:m.start()].split()
    if before and (before[-1].lower() in _NUMBER_WORDS or before[-1].isdigit()):
        return m.group(0)
    return "one " + m.group(1)


def clean_edacc(text):
    """Remove EdAcc's annotation tags (<LAUGH>, <OVERLAP>, ...) and ignored segments."""
    if IGNORE_MARK in text:
        return ""
    return _TAG.sub(" ", text)


def normalize(text):
    text = _A_NUMBER.sub(_one_hundred, clean_edacc(text))
    text = _whisper(_OH.sub(lambda m: _KEEP[m.group(1).lower()], text))
    for word, placeholder in _KEEP.items():
        text = text.replace(placeholder, word)
    return " ".join(w for w in text.split() if any(c.isalnum() for c in w))
