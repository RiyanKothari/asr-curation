"""English for review: the preparation IndicTrans2 expects, and the cache that means a clip is translated once."""

import json

from curate import translate as T
from curate.common import Run

PA = "\u0a2e\u0a48\u0a28\u0a42\u0a70 \u0a15\u0a3e\u0a2b\u0a40"           # Gurmukhi
HI = "\u092e\u0941\u091d\u0947 \u0915\u093e\u092b\u0940"                  # Devanagari


def test_a_version_is_read_by_its_own_letters():
    assert T.language_of(PA, "hi") == "pa"           # a Gurmukhi version of a "Hindi" clip is still Punjabi
    assert T.language_of(HI, "mr") == "mr"           # Devanagari: the clip's language breaks the tie
    assert T.language_of(HI, "pa") == "hi"
    assert T.language_of("hello", "hi") is None and T.language_of("", None) is None


def test_preparation_tags_and_moves_letters_to_devanagari():
    p = T.prepare(PA + "\u0964", "pa")
    assert p.startswith("pan_Guru eng_Latn ")
    body = p.split(" ", 2)[2]
    assert not any(0x0A00 <= ord(c) < 0x0A80 for c in body)          # no Gurmukhi left
    assert body.endswith(" \u0964")                                    # punctuation split off the word
    assert "\u0902" in body                                            # tippi became an anusvara
    assert T.prepare("\u0967\u0968 " + HI, "hi").split(" ", 2)[2].startswith("12 ")   # Indic digits to 0-9


def test_english_is_tidied():
    assert T.detokenize("I 've seen it , it 's good ( really ) .") == "I've seen it, it's good (really)."


def test_cached_translations_need_no_model(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("input_dir: in\nwork_dir: work\n")
    r = Run(cfg)
    c = r.path("cache/translate")
    c.mkdir(parents=True)
    (c / f"{T._key(PA, 'pa')}.json").write_text(json.dumps({"en": "I liked it"}), encoding="utf-8")
    monkeypatch.setattr(T, "_load", lambda: (_ for _ in ()).throw(AssertionError("model loaded")))
    assert T.english(r, [PA, "", "plain English"], "pa") == ["I liked it", None, None]
    got = T.for_segment(r, {"text": PA, "mms_text": PA, "language": "pa"})
    assert got["by_field"] == {"text": "I liked it", "mms_text": "I liked it"}
