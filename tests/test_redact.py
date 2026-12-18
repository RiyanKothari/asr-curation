"""Personal-number redaction: what counts as an identifier, what does not, and how text and audio are cut."""

import numpy as np

from curate.redact import MASK, cut, find_runs, mask_text


def test_digit_runs_are_identifiers_amounts_are_not():
    assert mask_text("मेरा खाता नंबर नौ आठ चार पांच छह है", "hi") == (f"मेरा खाता नंबर {MASK} है", 1)
    assert mask_text("मुझे दो हज़ार पांच सौ रुपये चाहिए", "hi") == ("मुझे दो हज़ार पांच सौ रुपये चाहिए", 0)   # an amount
    assert mask_text("ಒಟಿಪಿ ಏಳು ಎರಡು ಒಂದು ಸೊನ್ನೆ", "kn")[1] == 1
    assert mask_text("ಮೂರು ದಿನ", "kn")[1] == 0                                                         # one number
    assert find_runs("call nine double eight one".split(), "en") == [(1, 4, 4)]                    # double = two digits
    assert find_runs("ரெண்டு மூணு நாலு அஞ்சு".split(), "ta") == [(0, 3, 4)]                          # colloquial Tamil
    assert find_runs("otp 4821".split(), "en") == [(1, 1, 4)]                                       # digits as written


def test_cut_silences_only_the_span():
    x = np.ones(16000, dtype=np.float32)
    y = cut(x, [(0.4, 0.6)], pad=0.0)
    assert y[:6390].min() == 1.0 and y[6410:9590].max() == 0.0 and y[9610:].min() == 1.0
    t = cut(x, [(0.4, 0.6)], pad=0.0, mode="tone")
    assert 0 < np.abs(t[6500:9500]).max() <= 0.05


def test_grouped_numbers_are_identifiers_years_and_ranges_are_not():
    en = lambda t: [d for _, _, d in find_runs(t.split(), "en")]
    assert en("my number is ninety eight forty five sixty seven eighty nine zero one") == [10]
    assert en("otp is forty five twenty one") == [4]
    assert en("call double nine forty five six") == [5]
    assert en("born in nineteen ninety") == []                 # a year
    assert en("since twenty twenty four") == []                # a year: twenty + twenty-four
    assert en("about ten twelve people") == []                 # a rough range
    assert en("twenty five thousand rupees") == []             # an amount: the scale word breaks the run
    assert en("ninety eight 4567") == [6]                      # spoken and written digits together


def test_grouped_numbers_in_hindi_use_prismas_own_spellings():
    from curate.redact import values
    if "अठानवे" not in values("hi"):
        import pytest
        pytest.skip("number lexicon not harvested")
    w = "मेरा नंबर अठानवे चालीस सड़सठ नवासी शून्य एक है".split()
    assert find_runs(w, "hi") == [(2, 7, 10)]
    assert find_runs("हम दस बारह दिन में आएंगे".split(), "hi") == []                       # a rough range
    assert find_runs("पच्चीस हज़ार रुपये".split(), "hi") == []                              # an amount
    assert mask_text("ओटीपी पचपन इक्कीस है", "hi") == (f"ओटीपी {MASK} है", 1)


def test_redact_twice_keeps_the_cut(tmp_path, monkeypatch):
    """A second pass over already-redacted rows must not forget the cut: export would then ship the original audio."""
    import json
    import soundfile as sf
    from curate import redact
    from curate.common import write_jsonl

    class R:
        work = tmp_path
        cfg = {"redact": {"min_digits": 4}}
        def path(self, p):
            return tmp_path / p
    (tmp_path / "seg").mkdir()
    sf.write(tmp_path / "seg/a.wav", np.ones(16000 * 3, np.float32) * 0.1, 16000)
    row = {"segment_id": "a", "language": "en", "audio_path": "seg/a.wav", "mms_lang": "eng", "tier": "accept",
           "prisma_text": "my number is nine eight four five six", "word_check": None}
    write_jsonl(tmp_path / "04_scored.jsonl", [row])
    monkeypatch.setattr(redact, "word_spans", lambda a, l, t: [(i * 0.4, i * 0.4 + 0.3) for i in range(len(t.split()))])
    redact.run(R())
    first = json.loads((tmp_path / "04_scored.jsonl").read_text(encoding="utf-8"))
    assert first["pii_audio_redacted"] and MASK in first["prisma_text"]
    redact.run(R())
    second = json.loads((tmp_path / "04_scored.jsonl").read_text(encoding="utf-8"))
    assert second["pii_audio_redacted"] and second["audio_redacted_path"] == first["audio_redacted_path"]


def test_reduplicated_numbers_are_speech_not_identifiers():
    from curate.redact import values
    assert find_runs("give them ten ten rupees each".split(), "en") == []
    assert find_runs("it takes two two three three hours".split(), "en") == []
    assert find_runs("call nine nine eight four five".split(), "en") == [(1, 5, 5)]       # a real number with a repeat
    if "दस" in values("hi"):
        assert find_runs("सबको दस दस मिनट मिलेंगे".split(), "hi") == []


def test_a_number_followed_by_a_currency_is_an_amount():
    assert find_runs("pay eighty sixty rupees now".split(), "en") == []
    assert find_runs("pay nine eight four five today".split(), "en") == [(1, 4, 4)]


def test_malayalam_and_kannada_numbers_prisma_spells_its_own_way():
    from curate.redact import values
    ml, kn = values("ml"), values("kn")
    assert ml["ഏഴ്സ്"] == 7 and ml["ഒമ്പത്"] == 9                # units as Prisma writes them after a tens word
    assert ml["എൺപത്തിയേഴ്"] == 87 and ml["എൺപത്തിയെട്ട്"] == 88   # a batch slip had filed 87's word under 88
    assert kn["ತೊಂಬತ್ತ"] == 90                                     # the tens prefix in ತೊಂಬತ್ತ ಮೂರು (93)
    # a phone number read in pairs: 98 27 37 87 10
    runs = find_runs("ನನ್ನ ನಂಬರ್ ತೊಂಬತ್ತೆಂಟು ಇಪ್ಪತ್ತೇಳು ಮೂವತ್ತೇಳು ಎಂಬತ್ತೇಳು ಹತ್ತು".split(), "kn")
    assert runs == [(2, 6, 10)]
    runs = find_runs("എന്റെ നമ്പർ ഇരുപത്തി ഏഴ്സ് മുപ്പത്തി ഏഴ്സ് എൺപത്തിയേഴ് പത്ത്".split(), "ml")   # 27 37 87 10
    assert runs == [(2, 7, 8)]
