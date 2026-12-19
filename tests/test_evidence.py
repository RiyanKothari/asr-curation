"""The evidence the console shows: audio is served only for clips a set lists, and the segmentation scorer is right on
cases whose answer is known."""

import sys
from pathlib import Path

import numpy as np
import pytest

from curate import audiosets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import seg_bench  # noqa: E402


class FakeRun:
    def __init__(self, root: Path):
        self.root = root

    def path(self, name):
        return self.root / name


def test_audio_is_served_only_for_listed_clips(tmp_path):
    (tmp_path / "known_answer").mkdir()
    (tmp_path / "known_answer" / "ka_0001.wav").write_bytes(b"RIFF")
    (tmp_path / "05_known_answer.jsonl").write_text(
        '{"segment_id": "ka_0001", "true_lang": "hi", "truth": "x", "lid": "hi", "profile": "clean", "tier": "accept",'
        ' "true_cer": 0.0, "label_good": 1}\n', encoding="utf-8")
    r = FakeRun(tmp_path)
    assert audiosets.clip_audio(r, "known_answer", "ka_0001") == tmp_path / "known_answer" / "ka_0001.wav"
    assert audiosets.clip_audio(r, "known_answer", "ka_0002") is None          # not in the set
    assert audiosets.clip_audio(r, "known_answer", "../../config.yaml") is None  # path escape
    assert audiosets.clip_audio(r, "no_such_set", "ka_0001") is None


def test_a_perfect_transcript_counts_as_good_not_as_missing(tmp_path):
    (tmp_path / "05_known_answer.jsonl").write_text(
        '{"segment_id": "ka_0001", "true_lang": "hi", "truth": "x", "lid": "hi", "profile": "clean", "tier": "accept",'
        ' "true_cer": 0.0, "label_good": 1}\n', encoding="utf-8")
    got = audiosets._known_answer(FakeRun(tmp_path))
    assert got["clips"][0]["verdict"] == "right"
    assert "100.0% of them" in got["summary"]


def test_every_set_loads_or_says_it_is_absent(tmp_path):
    idx = audiosets.index(FakeRun(tmp_path))
    assert {s["id"] for s in idx} == {s["id"] for s in audiosets.SETS}
    assert all("summary" in s and "n" in s for s in idx)


TRUTH = {"voices": ["a", "b"], "turns": [
    {"start": 1.0, "end": 4.0, "speaker": "a", "speech": [[1.0, 4.0]]},
    {"start": 5.0, "end": 8.0, "speaker": "b", "speech": [[5.0, 8.0]]}]}


def test_segmentation_scorer_on_known_answers():
    perfect = seg_bench.score(TRUTH, [(1.0, 4.0, "x"), (5.0, 8.0, "y")], [False, False], 10.0)
    assert perfect["der"] == 0 and perfect["purity"] == 1 and perfect["coverage"] == 1 and perfect["speakers_found"] == 2
    one_voice = seg_bench.score(TRUTH, [(1.0, 4.0, "x"), (5.0, 8.0, "x")], [False, False], 10.0)
    assert 0.4 < one_voice["confusion"] < 0.6                  # half the speech given to the wrong speaker
    missed = seg_bench.score(TRUTH, [(1.0, 4.0, "x")], [False], 10.0)
    assert 0.4 < missed["miss"] < 0.6 and missed["confusion"] == 0


def test_phrase_pauses_are_not_speech():
    sr = seg_bench.SR
    tone = np.sin(np.arange(sr) * 2 * np.pi * 200 / sr).astype(np.float32)
    x = np.concatenate([tone, np.zeros(sr // 2, np.float32), tone, np.zeros(sr // 10, np.float32), tone])
    spans = seg_bench.speech_spans(x)
    assert len(spans) == 2                                     # the 0.5 s pause splits; the 0.1 s one is bridged
    assert abs(spans[0][1] - 1.0) < 0.02 and abs(spans[1][0] - 1.5) < 0.02


def _voices(rng, centres, n, spread):
    E = np.concatenate([c + spread * rng.standard_normal((n, len(c))) for c in centres])
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def _drifting(seed, drift):
    """Two voices, each drifting continuously over the call (mood, distance from the phone)."""
    rng = np.random.default_rng(seed)
    E = []
    for _ in range(2):
        c, d = rng.standard_normal(192), rng.standard_normal(192)
        E.append(c + drift * np.linspace(0, 1, 120)[:, None] * d + 0.5 * rng.standard_normal((120, 192)))
    E = np.concatenate(E)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def test_spectral_clustering_counts_two_drifting_voices_as_two():
    from curate.segment import nme_sc
    for seed in (1, 2, 3):
        lab = nme_sc(_drifting(seed, 0.4), min_spk=2)
        assert len(set(lab)) == 2 and len(set(lab[:120])) == 1 and len(set(lab[120:])) == 1


@pytest.mark.xfail(strict=True, reason="known limit (docs/V2.md section 18): a voice whose two ends are 0.71 alike, "
                                       "against 0.78 for neighbouring windows, is split in two")
def test_a_voice_that_drifts_further_is_still_one_voice():
    from curate.segment import nme_sc
    assert len(set(nme_sc(_drifting(1, 0.6), min_spk=2))) == 2


def test_a_conversation_is_never_one_voice():
    from curate.segment import nme_sc
    rng = np.random.default_rng(2)
    E = _voices(rng, [rng.standard_normal(192)], 100, 0.3)
    assert len(set(nme_sc(E, min_spk=1))) == 1
    assert len(set(nme_sc(E, min_spk=2))) == 2
