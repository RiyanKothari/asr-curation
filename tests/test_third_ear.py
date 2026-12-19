"""The pre-registered parts of the third-ear test (docs/V2.md section 21): split, eligibility and threshold choice."""

from curate import third_ear as te


def test_exam_split_is_fixed_by_the_id_number():
    assert te.is_dev("ka_0000") and te.is_dev("ka_0012")
    assert not te.is_dev("ka_0001") and not te.is_dev("ka_0139")


def test_only_transcript_issues_are_eligible():
    base = {"tier": "review", "tier_reason": "models_disagree", "issues": []}
    assert te.eligible(base)
    assert te.eligible(base | {"issues": ["borderline_quality", "some_speech_unaccounted"]})
    assert not te.eligible(base | {"issues": ["versions_disagree_on_number"]})
    assert not te.eligible(base | {"tier_reason": "uncertain_language"})
    assert not te.eligible(base | {"tier": "accept"})


def test_threshold_is_the_largest_no_worse_than_todays_accept_tier():
    # accepted today: 1 wrong of 10 (10%)
    acc = [{"tier": "accept", "label_good": 1, "d": 0.5}] * 9 + [{"tier": "accept", "label_good": 0, "d": 0.5}]
    # by d: 0.04 -> 5 good; 0.12 -> +1 wrong (1/6 = 17%, too many); 0.24 -> +9 good (1/15 = 6.7%)
    clips = [{"tier": "review", "label_good": 1, "d": 0.04}] * 5 + [{"tier": "review", "label_good": 0, "d": 0.12}] \
        + [{"tier": "review", "label_good": 1, "d": 0.24}] * 9
    assert te.choose_threshold(acc + clips) == 0.25
    assert te.choose_threshold(acc + clips[:6]) == 0.10       # the wrong clip (0.12) first passes at 0.15


def test_no_threshold_when_every_choice_lets_through_more_wrong_labels():
    acc = [{"tier": "accept", "label_good": 1, "d": 0.9}] * 10
    assert te.choose_threshold(acc + [{"tier": "review", "label_good": 0, "d": 0.01}]) is None


def test_shipped_rule_promotes_only_transcript_issues_the_third_ear_confirms():
    row = {"language": "hi", "ic_lang": "hi", "prisma_text": "abcdefghij", "ic_text": "abcdefghiX"}   # d = 0.10
    assert te.promote(row, "review", "models_disagree", ["borderline_quality"]) == ("accept", "third_ear_agrees")
    assert te.promote(row | {"ic_text": "abcdefXXXX"}, "review", "models_disagree", []) is None        # d = 0.40
    assert te.promote(row, "review", "versions_disagree_on_number", []) is None
    assert te.promote(row, "review", "models_disagree", ["uncertain_speaker"]) is None
    assert te.promote(row | {"ic_lang": "pa"}, "review", "models_disagree", []) is None     # heard in another language
    assert te.promote(row, "reject", "low_quality", []) is None
    assert te.promote({k: v for k, v in row.items() if k != "ic_text"}, "review", "models_disagree", []) is None


def test_a_number_the_third_ear_did_not_hear_keeps_the_segment_in_review():
    row = {"language": "hi", "ic_lang": "hi", "prisma_text": "order number 4521 is ready", "ic_text": "order number 4527 is ready"}
    assert te.promote(row, "review", "models_disagree", []) is None                          # d is tiny, the number is not
    assert te.promote(row | {"ic_text": row["prisma_text"]}, "review", "models_disagree", []) == ("accept", "third_ear_agrees")
