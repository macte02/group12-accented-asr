"""Normalizer tests on 20 hand-picked EdAcc references, plus hypothesis-side checks.

    python -m pytest tests
"""
import pandas as pd
import pytest

from pipeline.edacc import UTTERANCES_CSV
from pipeline.normalize import normalize

# (utterance id, reference as in EdAcc, expected normalized text)
CASES = [
    # dropped entirely
    ("dev-00002", "IGNORE_TIME_SEGMENT_IN_SCORING", ""),
    ("dev-00132", "<OVERLAP>", ""),
    ("dev-01546", "<BREATH> <LAUGH>", ""),
    ("dev-02413", "MM HMM <BREATH>", ""),
    # annotation tags inside speech
    ("dev-00018", "YEAH NO WELL IT'S KIND OF FUNNY TO THINK THEY'LL BE ANALYZING THIS CONVERSATION BUT ANYWAY <LAUGH> YEAH",
     "yeah no well it is kind of funny to think they will be analyzing this conversation but anyway yeah"),
    ("dev-00015", "NO NEVER AGAIN I KNOW YOU'RE A BIG PROMO <OVERLAP> YOU'RE THE BIG BIG PROMOTER THERE BUT",
     "no never again i know you are a big promo you are the big big promoter there but"),
    ("dev-00024", "<FOREIGN> YEAH", "yeah"),
    ("dev-00190", "AND THEN LIKE UH WHO WAS THERE BECCA UM BECCA JAMIE AND MAYA THEY ARE <DTMF> DIFFERENT PEOPLE AND I JUST STAYED IN THE SERVICE",
     "and then like who was there becca becca jamie and maya they are different people and i just stayed in the service"),
    # numbers, written as words in EdAcc
    ("dev-00000", "C ELEVEN DASH P ONE", "c 11 dash p one"),  # a lone "one" stays a word
    ("dev-00110", "I FOUND THAT SO FUNNY I THINK I'VE WATCHED THAT LIKE TWENTY TIMES OVER THE YEARS",
     "i found that so funny i think i have watched that like 20 times over the years"),
    ("dev-01915", "IT'S TWENTY TWO POUNDS PER MONTH", "it is £22 per month"),
    ("dev-00365", "THAT MIGHT JUST BE YOUR CASE UH BUT OF COURSE HE WASN'T A HUNDRED PERCENT SURE SO WE'LL SEE IN A COUPLE OF WEEKS' TIME",
     "that might just be your case but of course he was not 100% sure so we will see in a couple of weeks time"),
    ("dev-00075", "PROBABLY CAUSE YOU NUMBER ONE PROBABLY LIKE A TOOL JUST WEARING THAT AND SECOND OF ALL YOU JUST",
     "probably cause you number one probably like a tool just wearing that and 2nd of all you just"),
    ("dev-01317", "UM BUT OH THIS IS JUST OLD OKAY WAIT UM STANDINGS SEASON TWENTY TWENTY ONE",
     "but oh this is just old okay wait standings season 2021"),  # "oh" kept as a word
    # contractions and informal forms
    ("dev-00013", "IT SOUNDS REALLY GRIM I WOULD NOT WANNA GO THERE", "it sounds really grim i would not want to go there"),
    ("dev-00019", "I'M SEEING A GREAT I'M SEEING A GREAT QUESTION HERE I'M NOT GONNA LIE IT'S UH",
     "i am seeing a great i am seeing a great question here i am not going to lie it is"),
    ("dev-00023", "I MEAN I MEAN I MEAN DEPENDS WHEN 'CAUSE I THINK WHEN I WAS IN UKRAINE I WOULD DEFINITELY SAY IT WAS LIKE THE DUMPLING <FOREIGN>",
     "i mean i mean i mean depends when cause i think when i was in ukraine i would definitely say it was like the dumpling"),
    # British spellings and titles
    ("dev-02079", "UM SHOULD WE TALK ABOUT OUR FAVOURITE THINGS ABOUT EDINBURGH", "should we talk about our favorite things about edinburgh"),
    ("test-00688", "IN A THEATRE A MOVIE THEATRE", "in a theater a movie theater"),
    ("dev-06254", "UH DO YOU KNOW THE MR QUEEN", "do you know the mister queen"),
]

# a reference and the way Whisper typically writes the same words: must normalize to the same text
SAME_TEXT = [
    ("IT'S TWENTY TWO POUNDS PER MONTH", "It's £22 per month."),
    ("HE WASN'T A HUNDRED PERCENT SURE", "He wasn't 100% sure."),
    ("I'VE WATCHED THAT LIKE TWENTY TIMES", "I've watched that, like, 20 times."),
    ("OUR FAVOURITE THINGS ABOUT EDINBURGH", "Our favorite things about Edinburgh!"),
    ("UM SO <LAUGH> YEAH", "Um, so... yeah."),
    ("ABOUT A HUNDRED PEOPLE", "About 100 people."),
    ("THEY HAVE A MILLION WAYS", "They have a million ways."),
    ("OH MY GOD", "Oh my God!"),
]


def test_twenty_cases():
    assert len(CASES) == 20


@pytest.mark.parametrize("utt_id,reference,expected", CASES)
def test_reference(utt_id, reference, expected):
    assert normalize(reference) == expected


@pytest.mark.parametrize("reference,hypothesis", SAME_TEXT)
def test_hypothesis_matches_reference(reference, hypothesis):
    assert normalize(hypothesis) == normalize(reference)


def test_oh_stays_a_word():
    # Whisper's normalizer alone gives "0 also lovely" and "die hard 30 well"
    assert normalize("Oh, also lovely.") == "oh also lovely"
    assert normalize("TIME FOR DIE HARD THREE OH WELL") == "time for die hard 3 oh well"
    assert normalize("ooh oh no") == "ooh oh no"
    assert normalize("IT COULD HAVE BEEN SHAQUILLE O'NEAL") == "it could have been shaquille o neal"
    assert normalize("Shaquille O'Neal") == "shaquille o neal"
    assert normalize("I PLAY C O D TWO") == "i play c o d 2"
    assert normalize("ZERO") == "0"


def test_ellipsis_leaves_no_stray_period():
    # Whisper small, dev-09697: Whisper's normalizer alone leaves "goldenweather . and"
    assert normalize("And there's Goldenweather… And there's Goldenweather.") == \
        "and there is goldenweather and there is goldenweather"
    assert normalize("I can't…") == "i can not"
    assert normalize("It costs $3.50, about 10%.") == "it costs $3.50 about 10%"


def test_a_hundred_after_another_number_is_left_alone():
    # from dev-07789: "one hundred" here would make Whisper's normalizer merge "ten one hundred" into 10100
    assert normalize("IS IT ONE IN A TEN A HUNDRED PEOPLE") == "is it one in a 10 a 100 people"


@pytest.mark.skipif(not UTTERANCES_CSV.exists(), reason="data/utterances.csv not built yet")
def test_cases_are_real_edacc_references():
    utts = pd.read_csv(UTTERANCES_CSV, keep_default_na=False).set_index("utt_id")
    for utt_id, reference, _ in CASES:
        assert utts.loc[utt_id, "reference"] == reference, utt_id
