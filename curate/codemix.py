"""English inside Indian speech: find the loanwords, and spell each one the same way every time.

Prisma writes English words in the native script ("मोबाइल", "அக்கௌண்ட்"), and the same word turns up spelled several
ways across a corpus: nukta or not, short or long vowel, a conjunct or a plain consonant, an anusvara or a nasal letter.
For training that is label noise (one sound, several targets). For curation it inflates "the two models disagree".

`key(word)` reduces a word to how it sounds, using Unicode character names, so it works the same in every Indic
script: nukta and virama are dropped, long and short i/u are one, anusvara and candrabindu count as a nasal, and
candra-o is kept apart from aa (so "कॉल", call, never meets "काल", time). Words whose key matches one of Prisma's own
spellings of an English word (curate/loanword_lexicon.json, harvested by tools/harvest_loanwords.py) are loanwords.
They are counted (`code_mix`) and rewritten to that one spelling in training targets.
"""

from __future__ import annotations

import json
import unicodedata
from functools import lru_cache

from .common import ROOT

_VOWEL = {"AA": "a", "A": "a", "I": "i", "II": "i", "U": "u", "UU": "u", "E": "e", "EE": "e", "AI": "E", "O": "o",
          "OO": "o", "AU": "O", "CANDRA O": "o", "CANDRA E": "e", "SHORT E": "e", "SHORT O": "o", "VOCALIC R": "ri",
          "VOCALIC RR": "ri", "AY": "e", "AW": "o", "OE": "o", "UE": "u", "UUE": "u"}


@lru_cache(maxsize=200_000)
def key(word: str) -> str:
    """How a word sounds, script-independent: 'अकाउंट' and 'अकाउन्ट' share a key; 'कॉल' and 'काल' do not, nor do
    'बैक' (ai, one vowel) and 'बाइक' (a then i), nor a word ending on a bare consonant ('தாங்க்') and one ending on its
    vowel ('தாங்க'): in the Dravidian scripts that final vowel is spoken, and it is the difference between words."""
    out, after_virama = [], False
    for c in unicodedata.normalize("NFC", word):
        try:
            name = unicodedata.name(c)
        except ValueError:
            continue
        if c.isascii():
            if c.isalnum():
                out.append(c.lower())
            continue
        if unicodedata.category(c).startswith(("P", "S")):     # danda, quotes, stray punctuation
            continue
        tail = name.split(" ", 1)[1] if " " in name else name
        if "VIRAMA" in tail:
            after_virama = True; continue
        glide = after_virama and tail in ("LETTER YA", "LETTER YYA") and out and out[-1] not in "aeiou"
        after_virama = False
        if glide:                                   # "च्यु" / "चु": the y-glide in a conjunct is a spelling choice
            continue
        if any(t in tail for t in ("NUKTA", "AVAGRAHA", "SIGN DANDA", "ZERO WIDTH")):
            continue
        if "ANUSVARA" in tail or "CANDRABINDU" in tail:
            out.append("n"); continue
        for pre in ("VOWEL SIGN ", "LETTER "):
            if tail.startswith(pre) and tail[len(pre):] in _VOWEL:
                out.append(_VOWEL[tail[len(pre):]]); break
        else:
            if tail.startswith("LETTER "):
                cons = tail[len("LETTER "):].split()[-1]          # KA, NNA, LLLA ...
                cons = cons[:-1] if cons.endswith("A") and len(cons) > 1 else cons
                # nasal letters before a consonant are written as an anusvara by some spellers: one nasal
                out.append({"N": "n", "NN": "n", "NNN": "n", "NG": "n", "NY": "n", "M": "m"}.get(cons, cons.lower()))
    return "".join(out) + ("_" if after_virama else "")       # ends on a bare consonant


@lru_cache(maxsize=16)
def lexicon(lang: str) -> dict[str, tuple[str, str]]:
    """key -> (Prisma's spelling, the English word), for words long enough that a key match is not a coincidence."""
    p = ROOT / "curate" / "loanword_lexicon.json"
    if not p.exists():
        return {}
    words = json.loads(p.read_text(encoding="utf-8")).get(lang, {}).get("words", {})
    out = {}
    for en, sp in words.items():
        k = key(sp)
        if len(k) >= 4 and len(en) >= 4:            # "no", "day", "okay": too short to tell from native words
            out.setdefault(k, (sp, en))
    return out


def loanwords(text: str, lang: str | None) -> list[tuple[str, str, str]]:
    """[(word as written, Prisma's spelling, English)] for every English loanword in the text."""
    lex = lexicon(lang) if lang else {}
    out = []
    for w in (text or "").split():
        if w.isascii() and any(c.isalpha() for c in w):
            out.append((w, w.lower(), w.lower())); continue
        hit = lex.get(key(w))
        if hit:
            out.append((w, hit[0], hit[1]))
    return out


def code_mix(text: str, lang: str | None) -> float:
    """Share of the words that are English."""
    n = len((text or "").split())
    return round(len(loanwords(text, lang)) / n, 3) if n else 0.0


def canonical(text: str, lang: str | None) -> str:
    """The text with every English loanword spelled Prisma's one way; everything else untouched."""
    lex = lexicon(lang) if lang else {}
    if not lex:
        return text or ""
    return " ".join(lex.get(key(w), (w,))[0] if not w.isascii() else w for w in (text or "").split())
