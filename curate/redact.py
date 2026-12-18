"""Stage 6b: personal numbers out of the training data, from the text AND from the audio.

Call recordings carry account numbers, card numbers, ID numbers, OTPs and phone numbers, spoken digit by digit. India's
DPDP rules treat recordings and their transcripts as personal data. Redacting only the transcript leaves the number
audible in the clip, so a model trained on it can still learn it, and anyone with the file can still hear it.

What counts: a run of at least `min_digits` spoken digits in a row, in any of the 10 languages' number words (plus
digit strings, "double"/"triple" and colloquial forms). Amounts are not touched: "two thousand five hundred" uses scale
words, which break a run. A run of single digits is the shape of an identifier, not an amount.

How the audio is cut: MMS force-aligns the transcript to the clip (the same alignment that scores every word) and gives
each word's start and end. The run's span, padded by 60 ms, is replaced by silence or a tone. The text gets one
`[redacted]` token in place of the run. Every text field of the segment is masked the same way, and the free MMS
transcript and per-word scores of a redacted segment are dropped, since they may spell the number too.

Verification (tools/check_redaction.py): the redacted clip is sent back to Prisma; the number must be gone.
"""

from __future__ import annotations

import unicodedata

import numpy as np
import soundfile as sf
import torch

from .common import Run, read_jsonl, write_jsonl
from .text import NUMBER_FORMS, NUMBER_UNITS

MASK = "[redacted]"
# spoken digit words beyond the 0-9 units: colloquial forms, "zero" loanwords, and multipliers used when dictating
EXTRA_DIGITS = {
    "hi": "ज़ीरो जीरो", "mr": "झिरो", "gu": "ઝીરો", "bn": "জিরো", "pa": "ਜ਼ੀਰੋ", "kn": "ಝೀರೋ ಸೊನ್ನೆ",
    "ta": "ஜீரோ ரெண்டு மூணு நாலு அஞ்சு", "te": "జీరో", "ml": "സീറോ", "en": "oh",
}
MULTIPLIERS = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3, "ಡಬಲ್": 2, "ಟ್ರಿಪಲ್": 3, "டபுள்": 2, "டிரிபிள்": 3,
               "డబుల్": 2, "ట్రిపుల్": 3, "ডাবল": 2, "ট্রিপল": 3, "ડબલ": 2, "ટ્રિપલ": 3, "ഡബിൾ": 2, "ਡਬਲ": 2}


def _words(text: str) -> list[str]:
    return "".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in text).lower().split()


def digit_words(lang: str) -> set[str]:
    units = NUMBER_UNITS.get(lang, [])[:-1]                 # zero .. nine (with spelling variants); the last, "ten", is a quantity
    return set(units) | set(EXTRA_DIGITS.get(lang, "").split())


def find_runs(words: list[str], lang: str, min_digits: int = 4) -> list[tuple[int, int, int]]:
    """[(first word, last word, digits)] for each run of spoken digits long enough to be an identifier."""
    dw = digit_words(lang)
    runs, i = [], 0
    while i < len(words):
        j, digits, mult = i, 0, 1
        while j < len(words):
            w = words[j]
            if w in MULTIPLIERS:
                mult = MULTIPLIERS[w]
            elif w in dw:
                digits += mult; mult = 1
            elif w.isdigit() or w.translate(str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯૦૧૨૩૪૫૬૭૮૯௦௧௨௩௪௫௬௭௮௯౦౧౨౩౪౫౬౭౮౯೦೧೨೩೪೫೬೭೮೯",
                                                       "0123456789" * 6)).isdigit():
                digits += len(w); mult = 1
            else:
                break
            j += 1
        if digits >= min_digits:
            runs.append((i, j - 1, digits)); i = j
        else:
            i += 1
    return runs


def mask_text(text: str | None, lang: str, min_digits: int = 4) -> tuple[str | None, int]:
    if not text:
        return text, 0
    w = _words(text)
    runs = find_runs(w, lang, min_digits)
    if not runs:
        return text, 0
    out, k = [], 0
    for a, b, _ in runs:
        out += w[k:a] + [MASK]; k = b + 1
    return " ".join(out + w[k:]), len(runs)


def word_spans(x: np.ndarray, mms_lang: str, text: str) -> list[tuple[float, float]] | None:
    """(start s, end s) of every word of `text` in clip `x`, from MMS forced alignment; None if it cannot align."""
    from .asr import FRAME_S, ctc_align, mms, set_lang, strip_punct
    s = mms(); set_lang(mms_lang)
    proc, m, dev = s["proc"], s["model"], s["dev"]
    with torch.no_grad():
        logits = m(proc(x, sampling_rate=16000, return_tensors="pt").input_values.to(dev, torch.float32)).logits[0].float()
    logp = torch.log_softmax(logits, -1)
    tok = proc.tokenizer; vocab = tok.get_vocab(); d = tok.word_delimiter_token
    words = strip_punct(text).lower().split()
    ids, word_of = [], []
    for wi, w in enumerate(words):
        if wi:
            ids.append(vocab[d]); word_of.append(-1)
        for c in w:
            if c in vocab:
                ids.append(vocab[c]); word_of.append(wi)
    if not ids or len(ids) > logp.shape[0]:
        return None
    _, path, _ = ctc_align(logp, ids, tok.pad_token_id)
    spans = [[None, None] for _ in words]
    for t, st in enumerate(path):
        if st % 2 == 1 and word_of[st // 2] >= 0:
            sp = spans[word_of[st // 2]]
            sp[0] = t if sp[0] is None else sp[0]
            sp[1] = t
    if any(a is None for a, _ in spans):
        return None                                     # a word made only of characters MMS cannot spell
    return [(a * FRAME_S, (b + 1) * FRAME_S) for a, b in spans]


def cut(x: np.ndarray, spans: list[tuple[float, float]], pad: float = 0.06, mode: str = "silence") -> np.ndarray:
    y = x.copy()
    for t0, t1 in spans:
        a, b = max(0, int((t0 - pad) * 16000)), min(y.size, int((t1 + pad) * 16000))
        if mode == "tone":
            y[a:b] = 0.05 * np.sin(2 * np.pi * 1000 * np.arange(b - a) / 16000)
        else:
            y[a:b] = 0.0
    return y


TEXT_FIELDS = ("prisma_text", "prisma_fixed_text", "prisma_auto_text", "supplied_text")


def run(r: Run) -> list[dict]:
    cfg = r.cfg.get("redact", {})
    rows = list(read_jsonl(r.path("04_scored.jsonl")))
    if not cfg.get("enabled", True):
        return rows
    n_min, mode = cfg.get("min_digits", 4), cfg.get("mode", "silence")
    out_dir = r.path("segments_redacted"); out_dir.mkdir(exist_ok=True)
    n_seg = n_runs = n_audio = 0
    for x in rows:
        for k in ("pii_runs", "pii_spans_s", "audio_redacted_path", "pii_audio_redacted"):
            x.pop(k, None)
        lang = x.get("language")
        label = x["supplied_text"] if x.get("supplied_text_ok") else x.get("prisma_text")
        w = _words(label or "")
        runs = find_runs(w, lang, n_min)
        hits = {f: mask_text(x.get(f), lang, n_min) for f in TEXT_FIELDS}
        if not runs and not any(n for _, n in hits.values()):
            continue
        n_seg += 1; n_runs += len(runs)
        for f, (t, n) in hits.items():
            if n:
                x[f] = t
        x["mms_text"] = MASK; x["word_check"] = None; x["word_check_fixed"] = None; x["word_check_auto"] = None
        x["pii_runs"] = [{"digits": d, "words": b - a + 1} for a, b, d in runs]
        a, _ = sf.read(r.work / x["audio_path"], dtype="float32")
        spans = None
        if runs:
            try:
                ws = word_spans(a, x["mms_lang"], label)
                if ws is not None and len(ws) == len(w):
                    spans = [(ws[i][0], ws[j][1]) for i, j, _ in runs]
            except Exception:
                spans = None
        if spans is None:
            # the number is in the text but its place in the audio is unknown: the audio cannot be released as is
            x.update(tier="reject", tier_reason="pii_not_locatable_in_audio", needs_review=False, pii_audio_redacted=False)
            continue
        y = cut(a, spans, mode=mode)
        p = out_dir / f"{x['segment_id']}.wav"
        sf.write(p, y, 16000, subtype="PCM_16")
        x |= {"audio_redacted_path": str(p.relative_to(r.work)).replace("\\", "/"), "pii_audio_redacted": True,
              "tts_grade": False,                    # a clip with a hole cut in it is no model for speech
              "pii_spans_s": [[round(s0, 2), round(s1, 2)] for s0, s1 in spans]}
        n_audio += 1
    write_jsonl(r.path("04_scored.jsonl"), rows)
    print(f"redact: {n_seg} segments held personal numbers ({n_runs} digit runs); audio cut in {n_audio}", flush=True)
    return rows
