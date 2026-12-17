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


# Spoken numbers. Prisma's verbatim mode writes numbers as words (no digit appeared in 2,954 transcripts of this
# sample), so a number check that only looks for digits sees nothing. Units first (0-10), then scale words.
# Exact-token matching: inflected forms ("ಮೂರನೇ", "তিনটে") are not caught, a known limit.
NUMBER_WORDS = {
    "hi": "शून्य एक दो तीन चार पांच पाँच छह छः सात आठ नौ दस | सौ हज़ार हजार लाख करोड़",
    "mr": "शून्य एक दोन तीन चार पाच सहा सात आठ नऊ दहा | शंभर हजार लाख कोटी",
    "gu": "શૂન્ય એક બે ત્રણ ચાર પાંચ છ સાત આઠ નવ દસ | સો હજાર લાખ કરોડ",
    "bn": "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ | একশো হাজার লাখ কোটি",
    "pa": "ਸਿਫ਼ਰ ਇੱਕ ਦੋ ਤਿੰਨ ਚਾਰ ਪੰਜ ਛੇ ਸੱਤ ਅੱਠ ਨੌਂ ਦਸ | ਸੌ ਹਜ਼ਾਰ ਲੱਖ ਕਰੋੜ",
    "kn": "ಸೊನ್ನೆ ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು ಆರು ಏಳು ಎಂಟು ಒಂಬತ್ತು ಹತ್ತು | ನೂರು ಸಾವಿರ ಲಕ್ಷ ಕೋಟಿ",
    "ta": "பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது பத்து | நூறு ஆயிரம் லட்சம் கோடி",
    "te": "సున్నా ఒకటి రెండు మూడు నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది పది | వంద వెయ్యి లక్ష కోటి",
    "ml": "പൂജ്യം ഒന്ന് രണ്ട് മൂന്ന് നാല് അഞ്ച് ആറ് ഏഴ് എട്ട് ഒമ്പത് പത്ത് | നൂറ് ആയിരം ലക്ഷം കോടി",
    "en": "zero one two three four five six seven eight nine ten | hundred thousand lakh crore",
}
NUMBER_UNITS = {k: v.split("|")[0].split() for k, v in NUMBER_WORDS.items()}
NUMBER_SET = {k: set(v.replace("|", " ").split()) for k, v in NUMBER_WORDS.items()}


def _words(text: str) -> list[str]:
    return "".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in text).lower().split()


def number_words(text: str, lang: str | None) -> list[str]:
    if not lang or lang not in NUMBER_SET:
        return []
    return [w for w in _words(text) if w in NUMBER_SET[lang]]


def numbers(text: str, lang: str | None = None) -> list[str]:
    """Digits (any Indian script, normalised to 0-9) and, given the language, spoken number words."""
    return [m.replace(",", "") for m in DIGITS.findall(text.translate(INDIC_DIGITS))] + number_words(text, lang)
