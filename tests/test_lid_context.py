import numpy as np

from curate.lid import conversation_prior, with_priors

LANGS = ["hi", "gu", "en"]
LC = {"short_s": 2.0, "switch_rate": 0.002, "switch_rate_en": 0.05, "switch_review": 0.7}


def row(i, spk, dur):
    return {"segment_id": f"s{i}", "speaker_id": spk, "file_id": "f", "duration_s": dur}


def test_a_short_turn_keeps_its_speakers_language_and_a_sure_one_goes_to_review():
    rows = [row(0, "A", 5), row(1, "A", 5), row(2, "A", 1.0), row(3, "A", 1.0)]
    P = np.array([[0.05, 0.9, 0.05], [0.05, 0.9, 0.05], [0.75, 0.2, 0.05], [0.6, 0.35, 0.05]])
    out = with_priors(rows, P, LANGS, LC)
    assert [o["language"] for o in out] == ["gu", "gu", "gu", "gu"]
    assert out[2]["lid_source"] == "speaker_prior" and out[2]["lid_held"]          # 0.75 alone: a person looks
    assert out[3]["lid_source"] == "speaker_prior" and not out[3]["lid_held"]      # 0.6 alone: not worth a look
    assert out[2]["lid_turn"] == "hi" and out[2]["lid_turn_conf"] == 0.75


def test_the_turn_being_decided_is_not_its_own_evidence():
    # a speaker with one long turn: no other turns, the recording has none either, so no prior at all
    out = with_priors([row(0, "A", 5)], np.array([[0.55, 0.4, 0.05]]), LANGS, LC)
    assert out[0]["language"] == "hi" and out[0]["language_conf"] == 0.55 and out[0]["lid_source"] == "audio"


def test_conversation_prior_mixes_in_the_switch_rates():
    pr = conversation_prior(np.array([0.0, 1.0, 0.0]), LANGS, LC)
    assert abs(pr.sum() - 1) < 1e-9
    assert pr[1] > 0.94 and abs(pr[2] - 0.05) < 1e-9 and pr[0] > 0
