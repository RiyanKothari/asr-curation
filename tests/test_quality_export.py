"""Speech-generation grade, DNSMOS scoring, NeMo tarred buckets and review diversity."""

import json
import tarfile

import numpy as np
import pytest
import soundfile as sf

from curate.common import ROOT
from curate.quality import tts_grade
from curate.score import review_priority
from curate.training import write_nemo_tarred


def test_tts_grade_needs_clean_wideband_single_speaker():
    good = {"tier": "accept", "mos_ovr": 3.3, "effective_bandwidth_hz": 8000, "overlap_frac": 0.0,
            "speaker_ambiguity": 0.0, "clipped_frac": 0.0, "duration_s": 5.0}
    assert tts_grade(good)
    assert not tts_grade(good | {"effective_bandwidth_hz": 3800})        # phone band stored at 16 kHz
    assert not tts_grade(good | {"mos_ovr": 2.6})
    assert not tts_grade(good | {"tier": "review"})
    assert not tts_grade(good | {"pii_audio_redacted": True})


@pytest.mark.skipif(not (ROOT / "models/dnsmos/sig_bak_ovr.onnx").exists(), reason="DNSMOS model not downloaded")
def test_dnsmos_prefers_clean_speechlike_over_noise():
    from curate.quality import dnsmos
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 4) / 16000
    tone = (0.3 * (np.sin(2 * np.pi * 3 * t) > 0) * sum(np.sin(2 * np.pi * f * t) for f in (200, 400, 800)) / 3)
    clean, noisy = dnsmos(tone.astype(np.float32)), dnsmos((tone + 0.3 * rng.standard_normal(t.size)).astype(np.float32))
    assert 1 <= noisy["ovr"] <= 5 and 1 <= clean["ovr"] <= 5
    assert clean["bak"] > noisy["bak"]


def test_nemo_tarred_buckets(tmp_path):
    rows = []
    for i, d in enumerate([2.0, 3.0, 6.0, 15.0]):
        p = tmp_path / f"a{i}.wav"
        sf.write(p, np.zeros(int(16000 * d), np.float32), 16000)
        rows.append({"segment_id": f"s{i}", "audio_filepath": p.name, "duration_s": d, "text_norm": "x", "language": "kn"})
    counts = write_nemo_tarred(rows, tmp_path, tmp_path / "t")
    assert counts == {"kn/bucket1_1-4s": 2, "kn/bucket2_4-8s": 1, "kn/bucket4_12-20s": 1}
    d = tmp_path / "t" / "kn" / "bucket1_1-4s"
    man = [json.loads(l) for l in open(d / "tarred_audio_manifest.json", encoding="utf-8")]
    with tarfile.open(d / "audio_0.tar") as tar:
        assert sorted(tar.getnames()) == sorted(m["audio_filepath"] for m in man) == ["s0.wav", "s1.wav"]


def test_review_queue_spreads_across_speakers():
    rows = [{"tier": "review", "quality": 0.5, "language": "kn", "duration_s": 3, "signals": {"numbers": []},
             "speaker_id": "A"} for _ in range(3)] + [
            {"tier": "review", "quality": 0.5, "language": "kn", "duration_s": 3, "signals": {"numbers": []},
             "speaker_id": "B"}]
    review_priority(rows)
    a = sorted((r["review_priority"] for r in rows if r["speaker_id"] == "A"), reverse=True)
    b = [r["review_priority"] for r in rows if r["speaker_id"] == "B"][0]
    assert a[0] == b and a[1] < b and a[2] < a[1]
