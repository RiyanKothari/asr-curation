"""The hand-off: what a selection may contain, which side each segment lands on, and the layouts a bundle writes."""

import json

import numpy as np
import pytest
import soundfile as sf

from curate import handoff
from curate.common import Run, write_jsonl


def _run(tmp_path, rows):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("input_dir: in\nwork_dir: work\n")
    r = Run(cfg)
    ds = r.path("dataset")
    for x in rows:
        p = ds / x["audio_filepath"]
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, np.zeros(1600, dtype="float32"), 16000)
    write_jsonl(ds / "manifest.jsonl", rows)
    return r


def _row(i, file, tier="accept", split="train", lang="ta", **kw):
    return {"segment_id": f"{file}_{i:04d}", "audio_filepath": f"audio/{lang}/{file}_{i:04d}.wav", "duration_s": 6.0,
            "text": f"word{i} other", "language": lang, "speaker_id": f"{file}_spk0", "file_id": file, "tier": tier,
            "tier_reason": "all_signals_agree" if tier == "accept" else "models_disagree", "p_good": 0.8,
            "split": split if tier == "accept" else None, **kw}


@pytest.fixture
def run(tmp_path):
    rows = ([_row(i, "a", split="train") for i in range(30)] + [_row(i, "b", split="train") for i in range(25)]
            + [_row(i, "c", split="test") for i in range(10)]
            + [_row(100 + i, "c", tier="review") for i in range(3)]          # review rows of a test recording
            + [_row(100 + i, "a", tier="review") for i in range(4)]          # review rows of a training recording
            + [_row(200, "a", tier="reject"), _row(201, "a", duplicate_of="a_0000"),
               _row(202, "a", benchmark_match={"cer": 0}), _row(300, "a", tier_reason="third_ear_agrees")])
    rows[-1]["tier_reason"] = "third_ear_agrees"
    return _run(tmp_path, rows)


def test_never_hands_over_rejects_duplicates_or_benchmark_sentences(run):
    rows, _ = handoff.select(run, {"langs": ["ta"], "tiers": "accept+review"})
    ids = {x["segment_id"] for x in rows}
    assert not ids & {"a_0200", "a_0201", "a_0202"}


def test_review_labels_train_but_never_score(run):
    rows, info = handoff.select(run, {"langs": ["ta"], "tiers": "accept+review"})
    rev = [x for x in rows if x["tier"] == "review"]
    assert rev and all(x["_split"] == "train" for x in rev)
    assert not any(x["file_id"] == "c" and x["tier"] == "review" for x in rows)
    assert any("never score" in n for n in info["notes"])


def test_a_missing_validation_set_takes_one_whole_recording(run):
    rows, info = handoff.select(run, {"langs": ["ta"]})
    val = {x["file_id"] for x in rows if x["_split"] == "validation"}
    assert val == {"b"}                                    # the smaller training recording, whole
    assert {x["_split"] for x in rows if x["file_id"] == "b"} == {"validation"}
    assert any("moved from train to validation" in n for n in info["notes"])


def test_third_ear_switch_and_minimum_confidence(run):
    with_ear, _ = handoff.select(run, {"langs": ["ta"]})
    without, _ = handoff.select(run, {"langs": ["ta"], "third_ear": False})
    assert len(with_ear) - len(without) == 1
    none, _ = handoff.select(run, {"langs": ["ta"], "min_p_good": 0.9})
    assert none == []


def test_bundle_has_every_layout_and_refuses_to_overwrite(run):
    b = handoff.build(run, {"langs": ["ta"]}, "mms", "Demo bundle!")
    root = run.path("handoff") / "demo-bundle"
    assert b["name"] == "demo-bundle" and root.is_dir() and not (root.parent / "demo-bundle.part").exists()
    for s in ("train", "validation", "test"):
        man = [json.loads(l) for l in (root / "manifests" / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all((root / "manifests" / m["audio_filepath"]).resolve().is_file() for m in man)
        meta = [json.loads(l) for l in (root / "audio" / s / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all((root / "audio" / s / m["file_name"]).is_file() for m in meta)
        k = root / "kaldi" / s
        ids = [l.split()[0] for l in (k / "wav.scp").read_text().splitlines()]
        assert ids == sorted(ids) and ids == [l.split()[0] for l in (k / "text").read_text(encoding="utf-8").splitlines()]
        assert all(i.startswith(l.split()[1]) for i, l in zip(ids, (k / "utt2spk").read_text().splitlines()))
    assert (root / "train_ctc.py").is_file() and json.loads((root / "config.json").read_text())["model"] == "facebook/mms-1b-all"
    with pytest.raises(FileExistsError):
        handoff.build(run, {"langs": ["ta"]}, "mms", "demo-bundle")


def test_failed_build_leaves_nothing(run):
    with pytest.raises(ValueError):
        handoff.build(run, {"langs": ["xx"]}, "mms", "empty")
    with pytest.raises(ValueError):
        handoff.build(run, {"langs": ["ta"]}, "nope", "bad-target")
    assert not list(run.path("handoff").glob("*")) if run.path("handoff").exists() else True
