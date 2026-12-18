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
