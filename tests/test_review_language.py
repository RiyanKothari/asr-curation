"""A reviewer can correct a clip's language: the decision keeps it, the script must match, the audio moves with it."""

import json

import pytest

from curate import api
from curate.common import Run, write_jsonl
from curate.review import check_language, relabel

PA = "\u0a2e\u0a41\u0a1d \u0a15\u0a3e\u0a2b\u0a40 \u0a2a\u0a38\u0a70\u0a26 \u0a06\u0a08"      # Gurmukhi letters
HI = "\u092e\u0941\u091d\u0947 \u0915\u093e\u092b\u0940 \u092a\u0938\u0902\u0926 \u0906\u0908"  # Devanagari letters


@pytest.fixture
def run(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("input_dir: in\nwork_dir: work\n")
    r = Run(cfg)
    (r.work / "dataset" / "audio" / "pa").mkdir(parents=True)
    (r.work / "dataset" / "audio" / "pa" / "s1.wav").write_bytes(b"RIFF")
    write_jsonl(r.path("dataset/manifest.jsonl"), [{"segment_id": "s1", "language": "pa", "text": PA, "tier": "review",
                                                    "audio_filepath": "audio/pa/s1.wav"}])
    write_jsonl(r.path("04_scored.jsonl"), [{"segment_id": "s1"}])
    return r


def test_script_must_match_the_language():
    check_language(HI, "hi")
    check_language(PA, "pa")
    with pytest.raises(ValueError, match="Gurmukhi"):
        check_language(PA, "hi")
    with pytest.raises(ValueError, match="unknown"):
        check_language(HI, "xx")


def test_decision_keeps_the_language_only_with_matching_letters(run):
    with pytest.raises(ValueError):
        api.decide(run, "s1", "accept", None, "hi")                # the stored text is still Gurmukhi
    api.decide(run, "s1", "accept", HI, "hi")
    d = json.loads(run.path("console_decisions.json").read_text(encoding="utf-8"))
    assert d["s1"] == {"decision": "accept", "text": HI, "language": "hi"}
    api.decide(run, "s1", "reject", None, "hi")                    # a rejected clip ships in no language
    d = json.loads(run.path("console_decisions.json").read_text(encoding="utf-8"))
    assert d["s1"] == {"decision": "reject"}
    api.decide(run, "s1", "accept", None, "pa")                    # the language it already has is no change
    d = json.loads(run.path("console_decisions.json").read_text(encoding="utf-8"))
    assert "language" not in d["s1"]


def test_relabel_moves_the_audio_and_remembers_the_machine(run):
    out = run.path("dataset")
    x = {"segment_id": "s1", "language": "pa", "audio_filepath": "audio/pa/s1.wav", "lid_source": "audio"}
    relabel(x, "hi", out)
    assert x["language"] == "hi" and x["language_machine"] == "pa" and x["lid_source"] == "human"
    assert x["audio_filepath"] == "audio/hi/s1.wav"
    assert (out / "audio" / "hi" / "s1.wav").exists() and not (out / "audio" / "pa" / "s1.wav").exists()
    relabel(x, "hi", out)                                          # no change, no move
    assert x["language_machine"] == "pa"
