"""Ingest without models or network: decoding any format, reading any transcript, catching copies, staying safe."""

import json
import zipfile

import av
import numpy as np
import pytest
import soundfile as sf

from curate.ingest import Index, collect, decode_any, parse_timed, read_manifest, read_sidecar
from curate.labels import audit, text_for
from curate.score import score_row


def speechlike(seconds=6.0, sr=16000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    env = (np.sin(2 * np.pi * rng.uniform(2, 5) * t + rng.uniform(0, 6)) > 0).astype(np.float32)   # syllable bursts
    x = sum(np.sin(2 * np.pi * f * t) for f in rng.uniform(150, 2500, 4)) / 4
    return (0.3 * env * x + 0.01 * rng.standard_normal(t.size)).astype(np.float32)


def encode(path, x, sr, codec, fmt=None, video=False):
    with av.open(str(path), "w", format=fmt) as c:
        if video:
            v = c.add_stream("mpeg4", rate=10); v.width = v.height = 32; v.pix_fmt = "yuv420p"
        s = c.add_stream(codec, rate=sr)
        s.layout = "mono"
        fr = av.AudioFrame.from_ndarray((x * 32767).astype(np.int16)[None, :], format="s16", layout="mono")
        fr.sample_rate = sr
        if video:
            for i in range(10):
                img = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")
                img.pts = i
                for p in v.encode(img):
                    c.mux(p)
            for p in v.encode():
                c.mux(p)
        for p in s.encode(fr):
            c.mux(p)
        for p in s.encode():
            c.mux(p)


@pytest.mark.parametrize("name,codec,fmt,video", [("a.mp3", "libmp3lame", None, False), ("a.m4a", "aac", "mp4", False),
                                                   ("a.mp4", "aac", "mp4", True), ("a.flac", None, None, False)])
def test_decode_any_format(tmp_path, name, codec, fmt, video):
    x = speechlike()
    p = tmp_path / name
    if codec:
        encode(p, x, 16000, codec, fmt, video)
    else:
        sf.write(p, x, 16000)
    a, sr, how = decode_any(p)
    assert sr == 16000 and a.ndim == 2 and a.shape[1] == 1
    assert abs(a.shape[0] / sr - 6.0) < 0.2
    assert how == ("soundfile" if name.endswith((".flac", ".mp3")) else "pyav") or how == "pyav"


def test_timed_and_sidecars(tmp_path):
    srt = "1\n00:00:01,000 --> 00:00:02,500\nನಮಸ್ಕಾರ\n\n2\n00:00:03,000 --> 00:00:04,000\n<i>ಹೌದು</i> ಸರ್\n"
    assert parse_timed(srt) == [{"start": 1.0, "end": 2.5, "text": "ನಮಸ್ಕಾರ"}, {"start": 3.0, "end": 4.0, "text": "ಹೌದು ಸರ್"}]
    vtt = "WEBVTT\n\n00:01.000 --> 00:02.000\nhello there\n"
    assert parse_timed(vtt)[0]["text"] == "hello there"
    (tmp_path / "w.json").write_text(json.dumps({"language": "hi", "segments": [{"start": 0, "end": 1.5, "text": " नमस्ते "}]}))
    assert read_sidecar(tmp_path / "w.json") == {"cues": [{"start": 0.0, "end": 1.5, "text": "नमस्ते"}], "language": "hi"}
    (tmp_path / "t.txt").write_text("  one\n text  ", encoding="utf-8")
    assert read_sidecar(tmp_path / "t.txt") == {"text": "one text"}


def test_manifest_columns(tmp_path):
    (tmp_path / "m.csv").write_text("File,Transcript,Locale\nclips/a.mp3,ಒಂದು ಎರಡು,kn-IN\nb.wav,,kn\n", encoding="utf-8")
    assert read_manifest(tmp_path / "m.csv") == [{"audio": "clips/a.mp3", "text": "ಒಂದು ಎರಡು", "language": "kn"}]
    (tmp_path / "m.jsonl").write_text(json.dumps({"audio_filepath": "x.wav", "text": "hi"}) + "\n")
    assert read_manifest(tmp_path / "m.jsonl")[0]["audio"] == "x.wav"


def test_zip_collect_blocks_path_escape(tmp_path):
    z = tmp_path / "up.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("calls/a.wav", b"RIFF")
        f.writestr("calls/a.txt", "text")
        f.writestr("../../evil.wav", b"x")
    audio, labels = collect([str(z)], tmp_path / "scratch")
    assert [p.name for p in audio] == ["a.wav"] and [p.name for p in labels] == ["a.txt"]
    assert not (tmp_path / "evil.wav").exists() and not (tmp_path.parent / "evil.wav").exists()


class _R:
    def __init__(self, d):
        self.d = d

    def path(self, name):
        return self.d / name


def test_duplicates_exact_and_reencoded(tmp_path):
    idx = Index(_R(tmp_path))
    x = speechlike(20)
    idx.add("orig", x[:, None], 16000)
    assert idx.match(x[:, None], 16000) == ("orig", "same_audio")
    mp3 = tmp_path / "copy.mp3"
    encode(mp3, x, 16000, "libmp3lame")
    a, sr, _ = decode_any(mp3)
    assert idx.match(a, sr) == ("orig", "re_encoded_copy")
    other = speechlike(20, seed=5)
    assert idx.match(other[:, None], 16000) == (None, None)


def test_supplied_text_by_time_and_audit():
    seg = {"start_s": 0.9, "end_s": 2.6}
    sup = {"cues": [{"start": 1.0, "end": 2.5, "text": "a"}, {"start": 3.0, "end": 4.0, "text": "b"}]}
    assert text_for(seg, sup, 5) == "a"
    assert text_for(seg, {"text": "whole"}, 1) == "whole" and text_for(seg, {"text": "whole"}, 3) is None
    row = {"language": "kn", "fit_prisma": -0.2, "prisma_text": "ನಮಸ್ಕಾರ ಸರ್"}
    assert audit(row, "ನಮಸ್ಕಾರ ಸರ್", {"fit_prisma": -0.25, "unexplained_speech_s": 0.0, "weakest_word": -2}) == (True, [])
    ok, why = audit(row, "नमस्ते जी", {"fit_prisma": -2.5, "unexplained_speech_s": 0.0, "weakest_word": -2})
    assert not ok and "wrong_script" in why and "does_not_match_audio" in why
    ok, why = audit(row, "ಬೇರೆ ಮಾತು ಇಲ್ಲಿ", {"fit_prisma": -0.9, "unexplained_speech_s": 1.5, "weakest_word": -2})
    assert not ok and {"leaves_out_speech", "machine_transcript_fits_better"} <= set(why)
    ok, why = audit(row, "ಮೂರು ಸಾವಿರ", {"fit_prisma": -0.3, "unexplained_speech_s": 0.0, "weakest_word": -8,
                                         "word_check": [["ಮೂರು", -8.0], ["ಸಾವಿರ", -1.0]]})
    assert why == ["number_not_heard"]


def _row(**kw):
    base = dict(segment_id="s", duration_s=3.0, language="kn", language_conf=0.95, lid_source="audio", lid_audio_conf=0.9,
                prisma_text="ನಮಸ್ಕಾರ ಸರ್ ಹೇಗಿದ್ದೀರಾ", mms_text="ನಮಸ್ಕಾರ ಸರ್ ಹೇಗಿದ್ದೀರಾ", fit_prisma=-0.1,
                unexplained_speech_s=0.0, oov_prisma=0.0, overlap_frac=0.0, speaker_ambiguity=0.0, clipped_frac=0.0,
                snr_db=25.0, weakest_word=-2.0, word_check=None)
    return base | kw


CFG = {"score": {"accept": 0.8, "reject": 0.35, "cps_range": {"default": [3, 30]}}}


def test_supplied_label_overrides_machine_tier():
    bad_machine = _row(fit_prisma=-2.5)                                   # Prisma's text does not fit
    assert score_row(bad_machine, CFG)["tier"] == "reject"
    r = score_row(bad_machine | {"supplied_text": "x", "supplied_text_ok": True}, CFG)
    assert (r["tier"], r["tier_reason"], r["tier_machine"]) == ("accept", "supplied_transcript_verified", "reject")
    r = score_row(_row() | {"supplied_text": "x", "supplied_text_ok": False}, CFG)
    assert (r["tier"], r["tier_reason"]) == ("review", "supplied_transcript_suspect")
    r = score_row(_row(overlap_frac=0.8) | {"supplied_text": "x", "supplied_text_ok": True}, CFG)
    assert r["tier"] == "reject"                                          # a good label does not fix overlapped audio


class _FakePrisma:
    def __init__(self, text):
        self.text = text

    def transcribe(self, a, sr, code):
        return {"transcript": self.text, "model": "prisma-test"}


def test_second_reading_in_supplied_language(monkeypatch):
    import curate.labels as lab
    seg = {"language": "ml", "fit_prisma": -1.2, "unexplained_speech_s": 0.0, "prisma_text": "x"}
    monkeypatch.setattr(lab, "mms_pass", lambda a, lang, text: {"fit_prisma": -0.2, "unexplained_speech_s": 0.0,
                                                                "mms_text": "y", "word_check": []})
    alt = lab.second_opinion(seg, "ta", None, _FakePrisma("நாளை"))
    assert alt["language"] == "ta" and alt["mms_lang"] == "tam" and alt["language_check"]["switched"]
    assert alt["prisma_text"] == "நாளை" and alt["lid_before_supplied"] == "ml"
    monkeypatch.setattr(lab, "mms_pass", lambda a, lang, text: {"fit_prisma": -1.1, "unexplained_speech_s": 0.0})
    kept = lab.second_opinion(seg, "ta", None, _FakePrisma("நாளை"))
    assert kept == {"language_check": {"supplied": "ta", "score_detected": -1.2, "score_supplied": -1.1, "switched": False,
                                       "text_supplied_language": "நாளை"}}
    assert lab.second_opinion(seg, "xx", None, _FakePrisma("a")) is None          # a language Prisma does not have


def test_empty_and_silent_files_are_skipped(tmp_path):
    import numpy as np
    import soundfile as sf
    from curate.common import Run
    from curate.ingest import ingest
    cfg = tmp_path / "config.yaml"
    cfg.write_text("input_dir: in\nwork_dir: work\n", encoding="utf-8")
    src = tmp_path / "drop"; src.mkdir()
    sf.write(src / "silent.wav", np.zeros(16000, np.float32), 16000)
    sf.write(src / "blip.wav", np.ones(100, np.float32) * 0.1, 16000)
    rep = ingest(Run(str(cfg)), [str(src)], run_global=False, log=lambda s: None)
    assert sorted(f["status"] for f in rep["files"]) == ["empty", "empty"]
