"""Whole-call language ID for languages the sample has no calls in (Punjabi, Malayalam), and the false-alarm side on
the languages it does (Hindi). A short turn takes its language from its speaker's other turns, so what decides whether
a Punjabi call is labelled Punjabi is the long turns. FLEURS dev utterances (5-15 s, real speakers, through the phone
line simulator) are the long turns; utterances by one voice (tools/fleurs_speakers.py) make one simulated speaker.

Writes runs/lidbench/utterances.jsonl (VoxLingua log-probs and Prisma's own detection per utterance).

    python tools/lid_calls.py --build --langs pa,hi,ta,ml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curate import lid  # noqa: E402
from curate.channel._audio import resample  # noqa: E402
from curate.channel.sim import PRESETS, apply_channel  # noqa: E402
from curate.common import ROOT, write_jsonl  # noqa: E402
from curate.gnani import Prisma, load_env  # noqa: E402

OUT = ROOT / "runs" / "lidbench"
LANGS = ["hi", "kn", "gu", "bn", "ta", "te", "ml", "mr", "pa", "en"]
PROFILES = ["clean", "landline", "fan_room", "street", "market"]


def build(langs: list[str], per_lang: int, seed: int) -> None:
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    spk = json.loads((OUT / "fleurs_speakers.json").read_text(encoding="utf-8"))
    rng = random.Random(seed)
    m = lid.model(); codes = lid.label_codes(m); idx = [codes.index(l) for l in LANGS]
    prisma = Prisma(OUT / "cache" / "prisma")
    items = []
    for lang in langs:
        files = sorted((ROOT / "data" / "fleurs" / "audio" / f"{lang}_in" / "dev").glob("*.wav")); rng.shuffle(files)
        for k, p in enumerate(files[:per_lang]):
            x, sr = sf.read(p, dtype="float32")
            prof = PROFILES[k % len(PROFILES)]
            y, ysr, _ = apply_channel(x, sr, PRESETS[prof], seed=int(hashlib.sha256(p.name.encode()).hexdigest()[:8], 16))
            y = resample(y, ysr, 16000)
            with torch.no_grad():
                lp = m.classify_batch(torch.from_numpy(y).unsqueeze(0))[0].squeeze(0).cpu().numpy()
            items.append({"true_lang": lang, "stem": p.stem, "speaker": spk[p.stem], "profile": prof, "dur": y.size / 16000,
                          "vox_logp": [round(float(v), 4) for v in lp[idx]], "audio": y})

    def auto(it):
        try:
            o = prisma.transcribe(it["audio"], 16000, "indic-auto")
            return (o.get("detected_language_code") or "")[:2] or None
        except Exception as e:
            return f"__error__ {str(e)[:60]}"
    with ThreadPoolExecutor(4) as ex:
        codes_ = list(ex.map(auto, items))
    for it, c in zip(items, codes_):
        it["prisma_code"] = c
        del it["audio"]
    write_jsonl(OUT / "utterances.jsonl", items)
    print(f"{len(items)} utterances", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--langs", default="pa,hi,ta,ml")
    ap.add_argument("--per-lang", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.build:
        build(a.langs.split(","), a.per_lang, a.seed)
