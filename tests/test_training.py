"""Training-grade extras: splits never leak, duplicates are found, the training text is stable."""

import numpy as np
import soundfile as sf

from curate.bench import best_match
from curate.text import normalize
from curate.training import assign_splits, find_duplicates, fingerprint, sampling_weights, similarity, text_norm


def test_text_norm_keeps_numbers_whole_and_drops_punctuation():
    assert text_norm("Pay ₹४,५००.50, please!") == "pay 4500.50 please"


def test_no_recording_speaker_or_sentence_crosses_splits():
    rows = []
    for i in range(400):
        rows.append({"segment_id": f"s{i}", "file_id": f"f{i % 40}", "speaker_id": f"f{i % 40}_spk{i % 2}",
                     "language": "kn", "text_norm": f"sentence {i % 120}"})
    sp = assign_splits(rows, dev=0.2, test=0.2)
    for key in ("file_id", "speaker_id", "text_norm"):
        seen = {}
        for r in rows:
            assert seen.setdefault(r[key], sp[r["segment_id"]]) == sp[r["segment_id"]], key


def test_splits_are_stable_across_runs():
    rows = [{"segment_id": f"s{i}", "file_id": f"f{i}", "speaker_id": f"p{i}", "language": "hi", "text_norm": f"t{i}"}
            for i in range(50)]
    assert assign_splits(rows) == assign_splits(list(reversed(rows)))


def test_reencoded_copy_is_a_duplicate_but_other_speech_is_not(tmp_path):
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 3) / 16000
    a = (0.3 * np.sin(2 * np.pi * 220 * t * (1 + 0.3 * np.sin(2 * np.pi * 0.7 * t))) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    copy = (a * 0.6 + rng.normal(0, 0.002, a.size)).astype(np.float32)        # quieter, a little noise
    other = (0.3 * np.sin(2 * np.pi * 330 * t * (1 + 0.2 * np.sin(2 * np.pi * 1.9 * t)))).astype(np.float32)
    rows = []
    for name, x in (("a", a), ("copy", copy), ("other", other)):
        sf.write(tmp_path / f"{name}.wav", x, 16000)
        rows.append({"segment_id": name, "audio_filepath": f"{name}.wav", "duration_s": x.size / 16000})
    assert similarity(fingerprint(a), fingerprint(copy)) > 0.92
    assert find_duplicates(rows, tmp_path) == {"copy": "a"}


def test_weights_lift_the_rare_language():
    rows = [{"segment_id": f"h{i}", "language": "hi", "speaker_id": f"h{i}", "duration_s": 10} for i in range(9)]
    rows.append({"segment_id": "k0", "language": "kn", "speaker_id": "k0", "duration_s": 10})
    w = sampling_weights(rows)
    assert w["k0"] > w["h0"]


def test_benchmark_match_survives_small_asr_errors():
    ref = "ಈಸ್ಟರ್ ವಾರಾಂತ್ಯದಲ್ಲಿ ಹೆಚ್ಚಿನ ಸಾಂಪ್ರದಾಯಿಕ ಚರ್ಚುಗಳು ಶನಿವಾರ ರಾತ್ರಿ ಈಸ್ಟರ್ ವಿಜಿಲ್ ಅನ್ನು ನಡೆಸುತ್ತವೆ"
    cands = [("test", ref, normalize(ref)), ("dev", "ಬೇರೆ ವಾಕ್ಯ ಇದು", normalize("ಬೇರೆ ವಾಕ್ಯ ಇದು"))]
    index = {}
    for i, (_, _, n) in enumerate(cands):
        for w in set(n.split()):
            index.setdefault(w, set()).add(i)
    hyp = "ಈಸ್ಟರ್ ವಾರಾಂತ್ಯದಲ್ಲಿ ಹೆಚ್ಚಿನ ಸಾಂಪ್ರದಾಯಿಕ ಚರ್ಚುಗಳು ಶನಿವಾರ ರಾತ್ರಿ ಈಸ್ಟರ್ ವಿಜಿಲ್ ಅನುಡಸವೆ"
    c, m = best_match(hyp, cands, index)
    assert m[0] == "test" and c < 0.2


def test_splits_do_not_move_when_rows_are_added():
    from curate.training import assign_splits
    rows = [{"segment_id": f"f{i}_s{j}", "file_id": f"f{i}", "speaker_id": f"f{i}_spk{j % 2}", "language": "kn",
             "text_norm": f"t{i}{j}"} for i in range(60) for j in range(4)]
    before = assign_splits(rows)
    more = rows[::-1] + [{"segment_id": "new", "file_id": "f999", "speaker_id": "x", "language": "kn", "text_norm": "z"}]
    after = assign_splits(more)                       # different order, one more recording
    assert all(after[k] == v for k, v in before.items())
    assert {"train", "dev", "test"} >= set(before.values()) and len(set(before.values())) >= 2


def test_temperature_softens_without_reordering():
    import numpy as np
    from curate.lid import temper
    P = np.array([[0.9, 0.08, 0.02]])
    Q = temper(P, 2.25)
    assert np.isclose(Q.sum(), 1) and Q.argmax() == 0 and Q[0, 0] < 0.9
    assert np.allclose(temper(P, 1.0), P)


def test_a_language_with_enough_conversations_gets_a_whole_one_to_test_on():
    from curate.training import assign_splits
    # Kannada: 6 conversations of 10-35 min plus one-clip scraps; Tamil: 3 conversations; Punjabi: 2
    rows = []
    for lang, mins in (("kn", (35, 24, 22, 16, 12, 10)), ("ta", (9, 6, 4)), ("pa", (5, 4))):
        for i, m in enumerate(mins):
            rows += [{"segment_id": f"{lang}{i}_s{j}", "file_id": f"{lang}{i}", "speaker_id": f"{lang}{i}_spk",
                      "language": lang, "text_norm": f"{lang}{i} {j}", "duration_s": 6.0} for j in range(m * 10)]
        rows += [{"segment_id": f"{lang}clip{k}", "file_id": f"{lang}clip{k}", "speaker_id": f"{lang}clip{k}",
                  "language": lang, "text_norm": f"{lang}clip{k}", "duration_s": 4.0} for k in range(6)]
    sp = assign_splits(rows)

    def minutes(lang, split):
        return sum(x["duration_s"] for x in rows if x["language"] == lang and sp[x["segment_id"]] == split) / 60
    assert minutes("kn", "test") >= 10 and minutes("kn", "dev") >= 10       # whole conversations, not scraps
    assert minutes("kn", "train") >= 45
    assert minutes("ta", "test") >= 4 and minutes("ta", "train") >= 10        # 3 conversations: test, no forced dev
    assert minutes("pa", "test") < 1                                          # 2 conversations: both kept to train
    assert assign_splits(rows) == assign_splits(rows[::-1])                   # still stable


def test_training_features_follow_the_audio_not_the_segment_id(tmp_path):
    """Re-segmenting keeps segment ids but changes their audio: cached features must not be reused across that."""
    import numpy as np
    import soundfile as sf
    from curate.train import feat_path
    p = tmp_path / "audio_001_c0_0000.wav"
    sf.write(p, np.zeros(16000, dtype="float32"), 16000)
    before = feat_path(tmp_path, {"id": "audio_001_c0_0000", "audio": p})
    assert feat_path(tmp_path, {"id": "audio_001_c0_0000", "audio": p}) == before
    sf.write(p, np.full(16000, 0.1, dtype="float32"), 16000)
    assert feat_path(tmp_path, {"id": "audio_001_c0_0000", "audio": p}) != before
