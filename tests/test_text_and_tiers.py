"""The parts of stages 4-6 that need no model: text checks, detectors and the tier precedence."""

import yaml

from curate.common import ROOT
from curate.score import score_row
from curate.text import cer, numbers, repetition, script_mix

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def seg(**kw):
    base = {"segment_id": "s", "duration_s": 5.0, "overlap_frac": 0.0, "clipped_frac": 0.0, "snr_db": 25.0,
            "language": "kn", "language_conf": 0.97, "lid_source": "audio", "lid_audio_conf": 0.97,
            "prisma_text": "ಈಸ್ಟರ್ ವಾರಾಂತ್ಯದಲ್ಲಿ ಹೆಚ್ಚಿನ ಸಾಂಪ್ರದಾಯಿಕ ಚರ್ಚುಗಳು", "mms_text": "ಈಸ್ಟರ್ ವಾರಾಂತ್ಯದಲ್ಲಿ ಹೆಚ್ಚಿನ ಸಾಂಪ್ರದಾಯಿಕ ಚರ್ಚುಗಳು",
            "fit_prisma": -0.1, "oov_prisma": 0.0, "prisma_error": None}
    return base | kw


def test_script_mix_and_cer():
    assert next(iter(script_mix("ಈಸ್ಟರ್ ok"))) == "kannada"
    assert cer("abc def", "abc def") == 0 and cer("abcd", "abxd") == 0.25


def test_numbers_read_indic_digits():
    assert numbers("₹४५,००० due on 15") == ["45000", "15"]


def test_repetition_flags_a_loop():
    assert repetition("ok ok ok ok ok")["max_word_run"] == 5
    assert repetition("one two three four")["max_word_run"] == 1


def test_clean_agreeing_segment_is_accepted():
    s = score_row(seg(), CFG)
    assert s["tier"] == "accept", s


def test_wrong_script_is_rejected():
    # Kannada audio, Hindi-script text: what Prisma returns when asked in the wrong language
    s = score_row(seg(prisma_text="ग्रीकरा ज्ञान कलेगुंजते पाश्चिमात्यू", mms_text="ಗ್ರೀಕರ ಜ್ಞಾನ"), CFG)
    assert s["tier"] == "reject" and "wrong_script" in s["issues"]


def test_prisma_alone_is_not_enough():
    # Prisma's text fits the audio but the independent model disagrees: a person decides, not Prisma
    s = score_row(seg(mms_text="ಬೇರೆ ಏನೋ ಪೂರ್ತಿ ಬೇರೆ ವಾಕ್ಯ"), CFG)
    assert s["tier"] == "review" and s["tier_reason"] == "models_disagree"


def test_text_that_does_not_fit_audio_is_rejected():
    s = score_row(seg(fit_prisma=-3.0), CFG)
    assert s["tier"] == "reject" and s["tier_reason"] == "text_does_not_match_audio"


def test_decoding_loop_is_rejected():
    s = score_row(seg(prisma_text="ಹೌದು ಹೌದು ಹೌದು ಹೌದು ಹೌದು ಹೌದು"), CFG)
    assert s["tier"] == "reject" and "repetition_loop" in s["issues"]


def test_empty_transcript_on_speech_is_rejected():
    s = score_row(seg(prisma_text=""), CFG)
    assert s["tier"] == "reject" and "empty_transcript" in s["issues"]


def test_overlap_goes_to_review_or_reject():
    assert score_row(seg(overlap_frac=0.3), CFG)["tier"] == "review"
    assert score_row(seg(overlap_frac=0.8), CFG)["tier"] == "reject"


def test_number_without_good_fit_needs_a_person():
    s = score_row(seg(prisma_text="ನಿಮ್ಮ ಬಾಕಿ 45000 ರೂಪಾಯಿ ಇದೆ", mms_text="ನಿಮ್ಮ ಬಾಕಿ ರೂಪಾಯಿ ಇದೆ", fit_prisma=-0.8), CFG)
    assert "unverified_number" in s["issues"] and s["tier"] != "accept"
