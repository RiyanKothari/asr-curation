"""The MMS cache must return exactly what was computed, and must never mix up audio, language or text."""

import numpy as np

from curate import asr


def test_cache_hits_and_keys(tmp_path, monkeypatch):
    calls = []

    def fake(x, lang, ref):
        calls.append((lang, ref))
        return {"mms_text": f"{lang}:{ref}", "fit_prisma": -0.1, "oov_prisma": 0.0, "unexplained_speech_s": 0.0,
                "frames": int(x.size)}

    monkeypatch.setattr(asr, "_mms_pass", fake)
    asr.use_cache(tmp_path)
    try:
        a = np.zeros(1600, dtype=np.float32)
        b = a.copy(); b[5] = 0.01
        first = asr.mms_pass(a, "kan", "text")
        assert asr.mms_pass(a, "kan", "text") == first and len(calls) == 1      # hit: identical result, no recompute
        asr.mms_pass(b, "kan", "text")                                           # different audio
        asr.mms_pass(a, "hin", "text")                                           # different language
        asr.mms_pass(a, "kan", "other text")                                     # different transcript under test
        assert len(calls) == 4
    finally:
        asr._cache["dir"] = None


def test_best_of_two_keeps_the_version_the_audio_supports(monkeypatch):
    fits = {"ಸರಿ ನಾಳೆ ಬರ್ತೀನಿ": -0.1, "ಸರಿ ನಾಳೆ ಬರ್ತಿನಿ ಹೋಗಿ": -0.9}
    monkeypatch.setattr(asr, "mms_pass", lambda x, lang, ref: {"mms_text": "", "fit_prisma": fits.get(ref, -5.0),
                                                             "oov_prisma": 0.0, "unexplained_speech_s": 0.0})
    row = {"mms_lang": "kan", "language": "kn", "lid_prisma": "kn", "prisma_auto_model": "v3"}
    x = np.zeros(160, dtype=np.float32)
    a = asr.best_of_two(x, row | {"prisma_auto_text": "ಸರಿ ನಾಳೆ ಬರ್ತೀನಿ"}, "ಸರಿ ನಾಳೆ ಬರ್ತಿನಿ ಹೋಗಿ", "v2")
    assert a["version_winner"] == "auto" and a["prisma_text"] == "ಸರಿ ನಾಳೆ ಬರ್ತೀನಿ" and a["prisma_model"] == "v3"
    b = asr.best_of_two(x, row | {"prisma_auto_text": "ಸರಿ ನಾಳೆ ಬರ್ತಿನಿ ಹೋಗಿ"}, "ಸರಿ ನಾಳೆ ಬರ್ತೀನಿ", "v2")
    assert b["version_winner"] == "fixed_code" and b["prisma_text"] == "ಸರಿ ನಾಳೆ ಬರ್ತೀನಿ"
    c = asr.best_of_two(x, row | {"lid_prisma": "hi", "prisma_auto_text": "कुछ"}, "ಸರಿ ನಾಳೆ ಬರ್ತೀನಿ", "v2")
    assert c["version_winner"] is None          # auto mode heard another language: its text is not a candidate
