"""Stage 4b: how good does each clip SOUND, and is it good enough to teach a model to speak?

ASR can learn from noisy phone audio; a TTS or voice-to-voice model learns to reproduce whatever it hears, noise
included. So one curation pass should say which accepted clips are also fit for speech generation. This stage scores
every segment with DNSMOS P.835 (Microsoft's no-reference predictor of listener ratings, the filter Emilia uses at
OVRL ≥ 3.0). It gives three 1–5 scores: SIG (speech distortion), BAK (background noise) and OVRL (overall).

    tts_grade = accepted transcript, OVRL >= 3.0, wideband audio (>= 7 kHz of real bandwidth: phone audio stored at
                16 kHz is not), one clear speaker (no overlap or speaker doubt), no clipping, 1.5-20 s,
                and (set later by `redact`) no audio cut out

The model (models/dnsmos/sig_bak_ovr.onnx, 1.2 MB, from microsoft/DNS-Challenge) runs on CPU through onnxruntime.
Scoring follows the reference script exactly: 9.01 s windows (short clips repeated to fill one), 1 s hops, the
published non-personalised polynomial calibration, averaged over windows. Results are cached by audio hash.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import soundfile as sf

from .common import ROOT, Run, read_jsonl, write_jsonl

INPUT_LENGTH = 9.01
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
_sess = {}


def session():
    if "s" not in _sess:
        import onnxruntime as ort
        _sess["s"] = ort.InferenceSession(str(ROOT / "models" / "dnsmos" / "sig_bak_ovr.onnx"),
                                          providers=["CPUExecutionProvider"])
    return _sess["s"]


def dnsmos(x: np.ndarray, fs: int = 16000) -> dict:
    """{sig, bak, ovr} for a 16 kHz mono clip, as microsoft/DNS-Challenge dnsmos_local.py computes them."""
    audio = x.astype(np.float32)
    n = int(INPUT_LENGTH * fs)
    if audio.size == 0:
        return {"sig": None, "bak": None, "ovr": None}
    while audio.size < n:
        audio = np.append(audio, audio)
    hops = int(np.floor(audio.size / fs) - INPUT_LENGTH) + 1
    s = session()
    vals = []
    for i in range(hops):
        seg = audio[int(i * fs): int((i + INPUT_LENGTH) * fs)]
        if seg.size < n:
            continue
        sig, bak, ovr = s.run(None, {"input_1": seg[np.newaxis, :]})[0][0]
        vals.append((P_SIG(sig), P_BAK(bak), P_OVR(ovr)))
    m = np.mean(vals, axis=0)
    return {"sig": round(float(m[0]), 3), "bak": round(float(m[1]), 3), "ovr": round(float(m[2]), 3)}


def tts_grade(x: dict, min_ovr: float = 3.0) -> bool:
    return bool(x.get("tier") == "accept" and (x.get("mos_ovr") or 0) >= min_ovr
                and (x.get("effective_bandwidth_hz") or 0) >= 7000 and (x.get("overlap_frac") or 0) < 0.05
                and (x.get("speaker_ambiguity") or 0) < 0.2 and (x.get("clipped_frac") or 0) < 0.001
                and 1.5 <= x["duration_s"] <= 20 and not x.get("pii_audio_redacted"))


def run(r: Run) -> list[dict]:
    rows = list(read_jsonl(r.path("04_scored.jsonl")))
    cache = r.path("cache/dnsmos"); cache.mkdir(parents=True, exist_ok=True)
    min_ovr = r.cfg.get("quality", {}).get("tts_min_ovr", 3.0)
    for i, x in enumerate(rows, 1):
        a, _ = sf.read(r.work / x["audio_path"], dtype="float32")
        k = hashlib.sha256(a.tobytes()).hexdigest()[:32]
        p = cache / f"{k}.json"
        if p.exists():
            q = json.loads(p.read_text())
        else:
            q = dnsmos(a); p.write_text(json.dumps(q))
        x |= {"mos_sig": q["sig"], "mos_bak": q["bak"], "mos_ovr": q["ovr"]}
        x["tts_grade"] = tts_grade(x, min_ovr)
        if i % 500 == 0:
            print(f"quality {i}/{len(rows)}", flush=True)
    write_jsonl(r.path("04_scored.jsonl"), rows)
    tg = [x for x in rows if x["tts_grade"]]
    print(f"quality: mean OVRL {np.mean([x['mos_ovr'] for x in rows if x['mos_ovr'] is not None]):.2f}; "
          f"tts-grade {len(tg)} segments, {sum(x['duration_s'] for x in tg) / 3600:.2f} h", flush=True)
    return rows
