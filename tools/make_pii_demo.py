"""Calls that dictate identifiers, and calls that state amounts, with known answers: tests `redact` end to end.

    python tools/make_pii_demo.py OUT_DIR [--set grouped]

Writes one mp3 per sentence (Timbre speech through a phone-line simulation) and OUT_DIR_truth.json next to the folder.
An identifier sentence must come out with its digits masked in the text and cut from the audio; an amount sentence
must come out untouched.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_upload_demo import ROOT, PRESETS, Timbre, apply_channel, load_env, resample, write_coded  # noqa: E402
from curate.lid import PRISMA  # noqa: E402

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

# numbers read in groups: digits go to Timbre as "98 45 67", which it reads as two-digit numbers. "keep" sentences hold
# a year or a rough range: shaped like a grouped number but not one, so they must come through untouched.
GROUPED = [
    ("hi", "id", "मेरा मोबाइल नंबर 98 45 67 89 01 है", "98 45 67 89 01"),
    ("hi", "id", "आपका ओटीपी 45 21 है", "45 21"),
    ("hi", "keep", "हम लोग 10 12 दिन में आएंगे", None),
    ("kn", "id", "ನನ್ನ ಫೋನ್ ನಂಬರ್ 98 45 67 89 01", "98 45 67 89 01"),
    ("kn", "keep", "ಸುಮಾರು 20 25 ಜನ ಬಂದಿದ್ದರು", None),
    ("bn", "id", "আমার নম্বর 98 45 67 89 01", "98 45 67 89 01"),
    ("bn", "keep", "প্রায় 10 12 দিন লাগবে", None),
    ("ta", "id", "என் போன் நம்பர் 98 45 67 89 01", "98 45 67 89 01"),
    ("te", "id", "నా నంబర్ 98 45 67 89 01", "98 45 67 89 01"),
    ("gu", "id", "મારો નંબર 98 45 67 89 01 છે", "98 45 67 89 01"),
]


def main(out: str, which: str = "digits") -> None:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    tts = Timbre(ROOT / "runs" / "sample" / "cache" / "timbre")
    truth = []
    for i, (lang, kind, text, number) in enumerate(GROUPED if which == "grouped" else CASES):
        clean, sr = tts.synthesize(text, PRISMA[lang])
        y, ysr, _ = apply_channel(clean, sr, PRESETS["landline"], seed=40 + i)
        y = resample(y, ysr, 16000).astype(np.float32)
        y = np.concatenate([np.zeros(4000, np.float32), y, np.zeros(4000, np.float32)])
        y = y / max(1e-6, np.abs(y).max()) * 0.7
        name = f"pii_{lang}_{kind}{i if which == 'grouped' else ''}.mp3"
        write_coded(out / name, y, 16000, "libmp3lame")
        truth.append({"file": name, "lang": lang, "kind": kind, "spoken": text, "number": number})
    (out.parent / f"{out.name}_truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(truth)} files to {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--set" else "digits")
