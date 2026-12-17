"""Text checks that need no model: script, normalisation, character error rate, repetition, numbers."""

from __future__ import annotations

import re
import unicodedata
import zlib

SCRIPTS = {                       # Unicode blocks
    "devanagari": (0x0900, 0x097F), "bengali": (0x0980, 0x09FF), "gurmukhi": (0x0A00, 0x0A7F),
    "gujarati": (0x0A80, 0x0AFF), "oriya": (0x0B00, 0x0B7F), "tamil": (0x0B80, 0x0BFF), "telugu": (0x0C00, 0x0C7F),
    "kannada": (0x0C80, 0x0CFF), "malayalam": (0x0D00, 0x0D7F), "arabic": (0x0600, 0x06FF),
}
LANG_SCRIPT = {"hi": "devanagari", "mr": "devanagari", "bn": "bengali", "pa": "gurmukhi", "gu": "gujarati", "or": "oriya",
               "ta": "tamil", "te": "telugu", "kn": "kannada", "ml": "malayalam", "ur": "arabic", "en": "latin"}
SCRIPT_LANGS = {}
for _l, _s in LANG_SCRIPT.items():
    SCRIPT_LANGS.setdefault(_s, []).append(_l)


def script_of(c: str) -> str | None:
    o = ord(c)
    if c.isascii() and c.isalpha():
        return "latin"
    for name, (a, b) in SCRIPTS.items():
        if a <= o <= b:
            return name
    return None


def script_mix(text: str) -> dict[str, float]:
    counts: dict[str, int] = {}
    for c in text:
        s = script_of(c)
        if s:
            counts[s] = counts.get(s, 0) + 1
    n = sum(counts.values())
    return {k: round(v / n, 3) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])} if n else {}


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFC", text).lower()
    t = "".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in t)
    return " ".join(t.split())


def edit_distance(a: list | str, b: list | str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).replace(" ", ""), normalize(hyp).replace(" ", "")
    if not r:
        return 0.0 if not h else 1.0
    return edit_distance(r, h) / len(r)


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).split(), normalize(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    return edit_distance(r, h) / len(r)


def repetition(text: str) -> dict:
    """Signs of a decoding loop: a word or phrase repeated far beyond normal speech, or text that compresses too well."""
    w = normalize(text).split()
    run, best = 1, 1
    for a, b in zip(w, w[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    ngram_rep = 0.0
    for n in (2, 3, 4):
        grams = [tuple(w[i : i + n]) for i in range(len(w) - n + 1)]
        if len(grams) >= 4:
            ngram_rep = max(ngram_rep, 1 - len(set(grams)) / len(grams))
    raw = text.encode()
    comp = len(raw) / max(1, len(zlib.compress(raw))) if len(raw) > 40 else 1.0
    return {"max_word_run": best, "ngram_repeat": round(ngram_rep, 3), "compression": round(comp, 2)}


DIGITS = re.compile(r"\d[\d,]*")
INDIC_DIGITS = str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯૦૧૨૩૪૫૬૭૮૯௦௧௨௩௪௫௬௭௮௯౦౧౨౩౪౫౬౭౮౯೦೧೨೩೪೫೬೭೮೯",
                             "0123456789" * 6)


def numbers(text: str) -> list[str]:
    return [m.replace(",", "") for m in DIGITS.findall(text.translate(INDIC_DIGITS))]
