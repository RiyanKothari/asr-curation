"""Calls that dictate identifiers, and calls that state amounts, with known answers: tests `redact` end to end.

    python tools/make_pii_demo.py OUT_DIR

Writes one mp3 per sentence (Timbre speech through a phone-line simulation) and OUT_DIR_truth.json next to the folder.
An identifier sentence must come out with its digits masked in the text and cut from the audio; an amount sentence
must come out untouched.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_upload_demo import PRISMA, ROOT, PRESETS, Timbre, apply_channel, load_env, resample, write_coded  # noqa: E402

import numpy as np  # noqa: E402

CASES = [
    ("hi", "id", "मेरा खाता नंबर नौ आठ चार पांच छह दो एक है", "नौ आठ चार पांच छह दो एक"),
    ("hi", "amount", "मुझे दो हज़ार पांच सौ रुपये वापस चाहिए", None),
    ("kn", "id", "ನನ್ನ ಒಟಿಪಿ ಏಳು ಎರಡು ಒಂದು ಸೊನ್ನೆ ಅಂತ ಬಂದಿದೆ", "ಏಳು ಎರಡು ಒಂದು ಸೊನ್ನೆ"),
    ("kn", "amount", "ನಾನು ಮೂರು ಸಾವಿರ ರೂಪಾಯಿ ಕಟ್ಟಿದ್ದೇನೆ", None),
    ("bn", "id", "আমার ফোন নম্বর নয় আট সাত ছয় পাঁচ চার তিন", "নয় আট সাত ছয় পাঁচ চার তিন"),
    ("bn", "amount", "আমি পাঁচশো টাকা পাঠিয়েছি", None),
    ("ta", "id", "என் கணக்கு எண் நான்கு ஐந்து ஆறு ஏழு எட்டு", "நான்கு ஐந்து ஆறு ஏழு எட்டு"),
    ("ta", "amount", "நான் இரண்டு ஆயிரம் ரூபாய் கட்டினேன்", None),
]


def main(out: str) -> None:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    tts = Timbre(ROOT / "runs" / "sample" / "cache" / "timbre")
    truth = []
    for i, (lang, kind, text, number) in enumerate(CASES):
        clean, sr = tts.synthesize(text, PRISMA[lang])
        y, ysr, _ = apply_channel(clean, sr, PRESETS["landline"], seed=40 + i)
        y = resample(y, ysr, 16000).astype(np.float32)
        y = np.concatenate([np.zeros(4000, np.float32), y, np.zeros(4000, np.float32)])
        y = y / max(1e-6, np.abs(y).max()) * 0.7
        name = f"pii_{lang}_{kind}.mp3"
        write_coded(out / name, y, 16000, "libmp3lame")
        truth.append({"file": name, "lang": lang, "kind": kind, "spoken": text, "number": number})
    (out.parent / f"{out.name}_truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(truth)} files to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
