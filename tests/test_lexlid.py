import numpy as np

from curate import lexlid, lidfuse


def test_same_word_in_tamil_and_malayalam_script_sounds_the_same():
    # "in the house": Malayalam ends on a chillu letter, Tamil on a virama; both are a bare final l
    assert lexlid.sounds("വീട്ടിൽ") == lexlid.sounds("வீட்டில்")


def test_voicing_is_folded_because_tamil_script_cannot_write_it():
    # Devanagari ga and ka, Tamil ka (which is both)
    assert lexlid.sounds("गल") == lexlid.sounds("कल") == lexlid.sounds("கல")


def test_retroflex_and_dental_stay_apart():
    assert lexlid.sounds("टल") != lexlid.sounds("तल")


def test_latin_words_carry_no_evidence():
    assert lexlid.sounds("mobile") == ()
    assert lexlid.tokens("ok mobile 1234") == []


def test_sound_model_prefers_its_own_language():
    hi = lexlid.SoundLM(order=3).fit(["नहीं है नहीं है"] * 5)
    gu = lexlid.SoundLM(order=3).fit(["નથી છે નથી છે"] * 5)
    w = lexlid.sounds("छे")             # Gujarati 'is', written in Devanagari
    assert gu.logprob(w) > hi.logprob(w)


def test_fusion_weights_shift_with_clip_length():
    langs = ["a", "b"]
    items = [{"vox_logp": np.log([0.9, 0.1]), "prisma_code": "b"}] * 2
    F = lidfuse.channels(items, langs, ("vox", "prisma"))
    w = np.array([1.0, 1.0, 1.0, 0.0])                   # the voice counts more on longer clips
    p = lidfuse.posterior(F, np.array([1.0, 8.0]), w)
    assert p[1, 0] > p[0, 0]


def test_candidates_are_voxlingua_top3_plus_prisma_without_english():
    langs = ["hi", "gu", "bn", "ta", "en"]
    vox = np.log(np.array([0.1, 0.05, 0.15, 0.2, 0.5]))
    assert lidfuse.candidates(vox, "gu", langs) == ["ta", "bn", "hi", "gu"]
    assert lidfuse.candidates(vox, "ta", langs) == ["ta", "bn", "hi"]
    assert lidfuse.candidates(vox, "en", langs) == ["ta", "bn", "hi"]


def test_an_ear_not_asked_counts_as_unsure_as_the_worst_asked():
    items = [{"mms_conf": {"a": -0.3, "b": -0.9}}]
    F = lidfuse.channels(items, ["a", "b", "c"], ("ear",))
    assert F[0, 2, 0] == F[0, 1, 0] < F[0, 0, 0]


def test_prisma_vote_is_worth_what_it_earned_for_that_pair():
    langs = ["hi", "gu", "ta"]
    items = ([{"true_lang": "gu", "prisma_code": "hi"}] * 20 + [{"true_lang": "gu", "prisma_code": "gu"}] * 80
             + [{"true_lang": "hi", "prisma_code": "hi"}] * 95 + [{"true_lang": "hi", "prisma_code": "gu"}] * 5)
    C = np.exp(np.array(lidfuse.confusion(items, langs)))
    assert C[1, 0] > 0.15                       # Gujarati heard as Hindi is common
    assert C[0, 0] / C[1, 0] < 6                # so "Hindi" from Prisma is weak evidence against Gujarati
    assert abs(C[2].sum() - 1) < 1e-3 and C[2, 2] > 0.8      # no Tamil audio: the pooled behaviour
