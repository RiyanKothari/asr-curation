"""Make an outside upload whose every answer is known, to test `curate ingest` end to end.

    python tools/make_upload_demo.py OUT_DIR [--corpus-file PATH]

Speech is synthesised with Gnani's Timbre from sentences written for this test (no corpus text), passed through a
phone-line simulation, and saved in the formats people actually send: mp3, m4a, ogg/opus, mp4 video, a stereo call.
Transcripts come as .txt / .srt / .json sidecars and a CSV manifest. Some transcripts are wrong on purpose:

    correct     the sentence that was spoken
    swapped     a different sentence of the same language            -> should be flagged (does not fit the audio)
    number      the spoken sentence with one number word changed     -> should be flagged (number not heard)
    truncated   only the first half of what was spoken                -> should be flagged (leaves out speech)
    script      the right words' language but another script/language -> should be flagged (wrong script)

With --corpus-file, a re-encoded copy of a file already in the corpus is added: it should be skipped as a duplicate.
OUT_DIR_truth.json (next to the folder, not in it) records what each file is and what the pipeline should conclude.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from curate.channel._audio import resample  # noqa: E402
from curate.channel.sim import PRESETS, apply_channel  # noqa: E402
from curate.gnani import Timbre, load_env  # noqa: E402
from curate.ingest import decode_any  # noqa: E402

# (language, [sentences]); the third sentence of each language has a number word, used by the "number" case
TEXTS = {
    "hi": ["मेरा ऑर्डर अभी तक नहीं आया है कृपया इसकी स्थिति बताइए",
           "मुझे अपने खाते का पासवर्ड बदलना है",
           "मेरे बिल में तीन सौ रुपये ज़्यादा जोड़े गए हैं"],
    "kn": ["ನನ್ನ ಪಾರ್ಸೆಲ್ ಇನ್ನೂ ಬಂದಿಲ್ಲ ದಯವಿಟ್ಟು ಪರಿಶೀಲಿಸಿ",
           "ನಾನು ನನ್ನ ವಿಳಾಸವನ್ನು ಬದಲಾಯಿಸಬೇಕು",
           "ನನ್ನ ಖಾತೆಯಿಂದ ಐದು ಸಾವಿರ ರೂಪಾಯಿ ಕಡಿತವಾಗಿದೆ"],
    "bn": ["আমার অর্ডারটা এখনও এসে পৌঁছায়নি",
           "আমি আমার ফোন নম্বর পরিবর্তন করতে চাই",
           "আমার বিল থেকে দুই হাজার টাকা কেটে নেওয়া হয়েছে"],
    "ta": ["என் பார்சல் இன்னும் வரவில்லை தயவுசெய்து பாருங்கள்",
           "நான் என் முகவரியை மாற்ற வேண்டும்",
           "என் கணக்கில் இருந்து மூன்று ஆயிரம் ரூபாய் எடுக்கப்பட்டது"],
}
# a second, independent set (--set b): new sentences, used once, after the rules were final
TEXTS_B = {
    "hi": ["कल शाम से मेरा इंटरनेट काम नहीं कर रहा है",
           "मुझे अपनी पॉलिसी की जानकारी चाहिए",
           "मैंने आठ हज़ार रुपये का भुगतान किया था"],
    "kn": ["ನನ್ನ ಮೊಬೈಲ್ ರೀಚಾರ್ಜ್ ಆಗಿಲ್ಲ ದಯವಿಟ್ಟು ಸಹಾಯ ಮಾಡಿ",
           "ನಾಳೆ ಬೆಳಿಗ್ಗೆ ಕರೆ ಮಾಡಿ",
           "ನಾನು ನಾಲ್ಕು ಸಾವಿರ ರೂಪಾಯಿ ಪಾವತಿಸಿದ್ದೇನೆ"],
    "bn": ["গতকাল থেকে আমার ইন্টারনেট চলছে না",
           "আমাকে কাল সকালে ফোন করবেন",
           "আমি পাঁচ হাজার টাকা জমা দিয়েছি"],
    "ta": ["நேற்று முதல் என் இணையம் வேலை செய்யவில்லை",
           "நாளை காலை என்னை அழையுங்கள்",
           "நான் ஆறு ஆயிரம் ரூபாய் செலுத்தினேன்"],
}
NUMBER_SWAP_B = {"hi": ("आठ", "चार"), "kn": ("ನಾಲ್ಕು", "ಆರು"), "bn": ("পাঁচ", "তিন"), "ta": ("ஆறு", "இரண்டு")}
NUMBER_SWAP = {"hi": ("तीन", "पांच"), "kn": ("ಐದು", "ಎರಡು"), "bn": ("দুই", "চার"), "ta": ("மூன்று", "ஏழு")}
PRISMA = {"hi": "hi-IN", "kn": "kn-IN", "bn": "bn-IN", "ta": "ta-IN"}


def write_coded(path: Path, x: np.ndarray, sr: int, codec: str, fmt: str | None = None, video: bool = False) -> None:
    layout = "mono" if x.ndim == 1 else "stereo"
    data = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    data = data[None, :] if x.ndim == 1 else data.reshape(1, -1)           # packed: L0 R0 L1 R1 ...
    with av.open(str(path), "w", format=fmt) as c:
        v = None
        if video:                                  # every stream is added before anything is muxed
            v = c.add_stream("mpeg4", rate=5)
            v.codec_context.width = v.codec_context.height = 64
            v.codec_context.pix_fmt = "yuv420p"
        s = c.add_stream(codec, rate=sr)
        s.codec_context.layout = layout
        fr = av.AudioFrame.from_ndarray(data, format="s16", layout=layout)
        fr.sample_rate = sr; fr.pts = 0; fr.time_base = Fraction(1, sr)
        for p in s.encode(fr):
            c.mux(p)
        for p in s.encode():
            c.mux(p)
        if v is not None:
            for i in range(int(x.shape[0] / sr * 5) + 1):
                img = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 40 + i % 100, np.uint8), format="rgb24")
                img.pts = i; img.time_base = Fraction(1, 5)
                for p in v.encode(img):
                    c.mux(p)
            for p in v.encode():
                c.mux(p)


def srt(cues) -> str:
    def t(s):
        h, m = divmod(int(s), 3600); m, sec = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{sec:02d},{int(round((s - int(s)) * 1000)):03d}"
    return "\n".join(f"{i}\n{t(a)} --> {t(b)}\n{x}\n" for i, (a, b, x) in enumerate(cues, 1))


def main(out: str, corpus_file: str | None = None, variant: str = "a") -> None:
    global TEXTS, NUMBER_SWAP
    if variant == "b":
        TEXTS, NUMBER_SWAP = TEXTS_B, NUMBER_SWAP_B
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    tts = Timbre(ROOT / "runs" / "sample" / "cache" / "timbre")
    truth = []

    def speak(lang, text, profile="landline", seed=1):
        clean, sr = tts.synthesize(text, PRISMA[lang])
        y, ysr, _ = apply_channel(clean, sr, PRESETS[profile], seed=seed)
        y = resample(y, ysr, 16000).astype(np.float32)
        y = np.concatenate([np.zeros(4000, np.float32), y, np.zeros(4000, np.float32)])     # a little air
        return y / max(1e-6, np.abs(y).max()) * 0.7

    for lang, (s1, s2, s3) in TEXTS.items():
        # 1. correct transcript, mp3 + .txt
        off = 10 if variant == "b" else 0
        y = speak(lang, s1, "landline", 1 + off)
        write_coded(out / f"{lang}_order.mp3", y, 16000, "libmp3lame")
        (out / f"{lang}_order.txt").write_text(s1, encoding="utf-8")
        truth.append({"file": f"{lang}_order.mp3", "lang": lang, "case": "correct", "spoken": s1, "supplied": s1})
        # 2. wrong sentence, m4a + .json
        y = speak(lang, s2, "fan_room", 2)
        write_coded(out / f"{lang}_change.m4a", y, 16000, "aac", "mp4")
        (out / f"{lang}_change.json").write_text(json.dumps({"text": s1, "language": lang}, ensure_ascii=False), encoding="utf-8")
        truth.append({"file": f"{lang}_change.m4a", "lang": lang, "case": "swapped", "spoken": s2, "supplied": s1})
        # 3. one number changed, ogg/opus via the manifest
        y = speak(lang, s3, "street", 3)
        y48 = resample(y, 16000, 48000).astype(np.float32)
        write_coded(out / f"{lang}_amount.ogg", y48, 48000, "libopus", "ogg")
        a, b = NUMBER_SWAP[lang]
        truth.append({"file": f"{lang}_amount.ogg", "lang": lang, "case": "number", "spoken": s3, "supplied": s3.replace(a, b)})
        # 4. truncated transcript, wav + .txt
        y = speak(lang, s1 + " " + s3, "clean", 4)
        sf.write(out / f"{lang}_long.wav", y, 16000, subtype="PCM_16")
        half = " ".join(s1.split()[: max(2, len(s1.split()) // 2)])
        (out / f"{lang}_long.txt").write_text(half, encoding="utf-8")
        truth.append({"file": f"{lang}_long.wav", "lang": lang, "case": "truncated", "spoken": s1 + " " + s3, "supplied": half})
    # 5. wrong script: Hindi audio labelled in Bengali script
    y = speak("hi", TEXTS["hi"][1], "landline", 5)
    write_coded(out / "hi_script.mp3", y, 16000, "libmp3lame")
    (out / "hi_script.txt").write_text(TEXTS["bn"][1], encoding="utf-8")
    truth.append({"file": "hi_script.mp3", "lang": "hi", "case": "script", "spoken": TEXTS["hi"][1], "supplied": TEXTS["bn"][1]})
    # 6. a stereo call as video, one speaker per channel, with timed subtitles
    turns = [("kn", TEXTS["kn"][0], 0), ("kn", TEXTS["kn"][1], 1), ("kn", TEXTS["kn"][2], 0)]
    chans, cues, t = [np.zeros(0, np.float32), np.zeros(0, np.float32)], [], 0.0
    for lang, text, ch in turns:
        y = speak(lang, text, "clean", 6 + len(cues))
        for c in (0, 1):
            chans[c] = np.concatenate([chans[c], y if c == ch else 0.0005 * np.random.default_rng(c).standard_normal(y.size).astype(np.float32)])
        cues.append((t + 0.25, t + y.size / 16000 - 0.25, text)); t += y.size / 16000
        for c in (0, 1):
            chans[c] = np.concatenate([chans[c], np.zeros(8000, np.float32)])
        t += 0.5
    write_coded(out / "kn_call.mp4", np.stack(chans, 1), 16000, "aac", "mp4", video=True)
    (out / "kn_call.srt").write_text(srt(cues), encoding="utf-8")
    truth.append({"file": "kn_call.mp4", "lang": "kn", "case": "correct_timed_stereo", "spoken": " ".join(x for _, x, _ in turns)})
    # the manifest carries the ogg files' transcripts
    with open(out / "labels.csv", "w", encoding="utf-8", newline="") as f:
        f.write("file,transcript,language\n")
        for x in truth:
            if x["file"].endswith(".ogg"):
                f.write(f"{x['file']},{x['supplied']},{x['lang']}\n")
    # 7. a re-encoded copy of a corpus file
    if corpus_file:
        a, sr, _ = decode_any(Path(corpus_file))
        mono = a.mean(1)
        write_coded(out / "already_have_this.ogg", resample(mono, sr, 48000).astype(np.float32), 48000, "libopus", "ogg")
        truth.append({"file": "already_have_this.ogg", "case": "duplicate", "of": Path(corpus_file).stem})
    (out.parent / f"{out.name}_truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(truth)} files to {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    cf, var = None, "a"
    if "--corpus-file" in args:
        i = args.index("--corpus-file"); cf = args[i + 1]; del args[i: i + 2]
    if "--set" in args:
        i = args.index("--set"); var = args[i + 1]; del args[i: i + 2]
    main(args[0], cf, var)
