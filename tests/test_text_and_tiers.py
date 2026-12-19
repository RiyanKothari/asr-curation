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


def test_spoken_numbers():
    from curate.text import numbers
    assert numbers("ಮೂರು ಸಾವಿರ ರೂಪಾಯಿ ಕೊಡಿ", "kn") == ["ಮೂರು", "ಸಾವಿರ"]
    assert numbers("मुझे पाँच मिनट दो।", "hi") == ["पाँच", "दो"]
    assert numbers("मुझे पाँच मिनट दो।") == []          # no language: digits only
    assert numbers("call me at 5", "en") == ["5"]


def test_agreement_is_judged_against_the_language_noise_floor():
    noisy = seg(mms_text="ಈಸ್ಟರ್ ವಾರಂತ್ಯದಲಿ ಹೆಚಿನ ಸಂಪ್ರದಾಯಿಕ ಚರ್ಚುಗಳ")   # MMS's usual spelling slips
    from curate.text import cer
    c = cer(noisy["prisma_text"], noisy["mms_text"])
    strict = score_row(noisy, CFG, {"kn": max(0.0, c - 0.3)})    # a language where MMS is usually near-perfect
    lenient = score_row(noisy, CFG, {"kn": c})                    # this much disagreement is typical here
    assert strict["tier"] != "accept"          # same disagreement: not good enough where MMS is usually exact...
    assert lenient["tier"] == "accept"         # ...but normal where MMS always slips this much


def test_unheard_number_word_goes_to_review():
    s = score_row(seg(prisma_text="ನಿಮ್ಮ ಬಾಕಿ ಮೂರು ಸಾವಿರ ರೂಪಾಯಿ",
                      word_check=[["ನಿಮ್ಮ", -0.2], ["ಬಾಕಿ", -0.4], ["ಮೂರು", -9.5], ["ಸಾವಿರ", -0.3], ["ರೂಪಾಯಿ", -0.1]],
                      weakest_word=-9.5), CFG)
    assert "number_not_heard" in s["issues"] and s["tier"] == "review"


def test_agreement_baselines_use_only_well_fitting_segments():
    from curate.score import agreement_baselines
    rows = [{"language": "kn", "fit_prisma": -0.1, "prisma_text": "ಅಬಕ", "mms_text": "ಅಬಕ"}] * 25 + \
           [{"language": "kn", "fit_prisma": -3.0, "prisma_text": "ಅಬಕ", "mms_text": "ಜಜಜ"}] * 100
    assert agreement_baselines(rows)["kn"] == 0.0


def test_inflected_and_colloquial_numbers():
    from curate.text import numbers
    assert numbers("ಮೂರನೇ ತಾರೀಖು", "kn") == ["ಮೂರನೇ"]
    assert numbers("তিনটে টাকা", "bn") == ["তিনটে"]
    assert numbers("ரெண்டு நாள்", "ta") == ["ரெண்டு"]
    assert numbers("एकदम ठीक", "hi") == []          # a word that merely starts with a number is not one


def test_contrast_numbers_prefers_what_was_heard():
    from curate.text import contrast_numbers
    sup = [["ನನ್ನ", 0.0], ["ಎರಡು", -5.9], ["ಸಾವಿರ", -1.6]]
    pri = [["ನನ್ನ", 0.0], ["ಐದು", -0.4], ["ಸಾವಿರ", -1.6]]
    c = contrast_numbers(sup, pri, "kn")
    assert len(c) == 1 and c[0]["a"] == "ಎರಡು" and c[0]["b"] == "ಐದು" and c[0]["prefers"] == "b"
    assert contrast_numbers(sup, [["ನನ್ನ", 0.0], ["ಐದು", -4.0], ["ಸಾವಿರ", -1.6]], "kn")[0]["prefers"] is None   # too close
    assert contrast_numbers([["a", 0.0], ["b", -9]], [["a", 0.0], ["c", 0.0]], "kn") == []                        # not numbers


def test_a_word_in_another_indian_script_sends_the_label_to_a_person():
    base = seg()
    mixed = score_row(seg(prisma_text=base["prisma_text"] + " ഒരു"), CFG)       # one Malayalam word in a Kannada label
    assert "mixed_script" in mixed["issues"] and mixed["tier"] != "accept"
    latin = score_row(seg(prisma_text=base["prisma_text"] + " ok"), CFG)        # English in Latin letters is code-mix
    assert "mixed_script" not in latin["issues"]
    danda = score_row(seg(prisma_text=base["prisma_text"] + "।"), CFG)          # punctuation is not a letter
    assert "mixed_script" not in danda["issues"]


def test_a_turn_labelled_against_its_speakers_language_goes_to_a_person():
    from curate.score import language_issues
    row = {"language": "pa", "language_conf": 0.88, "lid_prior": "hi", "lid_prior_conf": 0.85, "lid_held": False}
    assert ("against_speaker_language", "review") in language_issues(row)
    same = row | {"language": "hi"}
    assert ("against_speaker_language", "review") not in language_issues(same)
    english = row | {"language": "en"}                 # English inside Indian speech is common, not a switch
    assert ("against_speaker_language", "review") not in language_issues(english)
