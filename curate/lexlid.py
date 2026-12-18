"""Which language were the words in, whatever alphabet they came back in.

Prisma's language detection picks an alphabet for a clip. On a two-second turn that pick is often the wrong one
(Gujarati heard as Hindi), but the words it writes down still carry the speech: Gujarati "છે" written in Devanagari is
"छे", and no Hindi sentence is full of it. So the transcript is read for its sounds, not its script, and each language
says how likely those sounds are in its own words.

`sounds(word)` folds a word, in any Indic script, to the distinctions every one of these scripts can write: voicing
and aspiration are dropped (Tamil script has neither: க is ka and ga), retroflex is kept apart from dental (all of them
write it), and a word-final bare consonant counts the same whether Tamil writes it with a virama or Malayalam with a
chillu letter. Then a sound n-gram model per language, trained on FLEURS *test* sentences (the language-ID benchmark
measures on FLEURS *dev* and on the calls, never on its own training text), gives a log-likelihood per language.

Latin-script words carry no evidence (English is said the same way in every one of these languages); the scorer
skips them and reports how many sounds it actually used.
"""

from __future__ import annotations

import csv
import math
import pickle
import unicodedata
from collections import defaultdict
from functools import lru_cache

from .common import ROOT

ORDER = 4
_V = {"AA": "a", "A": "a", "I": "i", "II": "i", "U": "u", "UU": "u", "E": "e", "EE": "e", "AI": "E", "O": "o",
      "OO": "o", "AU": "O", "CANDRA O": "o", "CANDRA E": "e", "SHORT E": "e", "SHORT O": "o", "VOCALIC R": "R",
      "VOCALIC RR": "R", "VOCALIC L": "L"}
_C = {"KA": "k", "KHA": "k", "GA": "k", "GHA": "k", "QA": "k", "KHHA": "k", "GHHA": "k",
      "CA": "c", "CHA": "c", "JA": "c", "JHA": "c", "ZA": "c",
      "TTA": "T", "TTHA": "T", "DDA": "T", "DDHA": "T", "DDDHA": "T", "RHA": "T",
      "TA": "t", "THA": "t", "DA": "t", "DHA": "t",
      "PA": "p", "PHA": "p", "BA": "p", "BHA": "p", "FA": "p",
      "NGA": "n", "NYA": "n", "NNA": "n", "NA": "n", "NNNA": "n", "MA": "m",
      "YA": "y", "YYA": "y", "RA": "r", "RRA": "r", "LA": "l", "LLA": "L", "LLLA": "z", "VA": "v", "WA": "v",
      "SHA": "s", "SSA": "s", "SA": "s", "HA": "h"}
_CHILLU = {"N": "n", "NN": "n", "RR": "r", "L": "l", "LL": "L", "K": "k", "M": "m", "Y": "y", "LLL": "z"}
FLEURS = {"hi": "hi_in", "kn": "kn_in", "gu": "gu_in", "bn": "bn_in", "ta": "ta_in", "te": "te_in", "ml": "ml_in",
          "mr": "mr_in", "pa": "pa_in"}


@lru_cache(maxsize=200_000)
def sounds(word: str) -> tuple[str, ...]:
    """'വീട്ടിൽ' and 'வீட்டில்' -> ('v','i','T','T','i','l'); Latin and digits -> ()."""
    out = []
    for c in unicodedata.normalize("NFC", word):
        if c.isascii():
            return ()                       # a Latin word (or a number): no evidence about the Indian language
        try:
            name = unicodedata.name(c)
        except ValueError:
            continue
        if " " not in name or unicodedata.category(c).startswith(("P", "S", "N")):
            continue
        tail = name.split(" ", 1)[1]
        if "CHILLU" in tail:
            out.append(_CHILLU.get(tail.split()[-1], "")); continue
        if "ANUSVARA" in tail or "CANDRABINDU" in tail:
            out.append("n"); continue
        for pre in ("VOWEL SIGN ", "LETTER "):
            if tail.startswith(pre) and tail[len(pre):] in _V:
                out.append(_V[tail[len(pre):]]); break
        else:
            if tail.startswith("LETTER "):
                out.append(_C.get(tail[len("LETTER "):].split()[-1], ""))
    return tuple(s for s in out if s)


def tokens(text: str) -> list[tuple[str, ...]]:
    return [s for w in text.split() if (s := sounds(w.strip(".,!?;:'\"()[]-–—।॥")))]


class SoundLM:
    """Interpolated Witten-Bell n-gram over folded sounds, words padded with '<' and '>'."""

    def __init__(self, order: int = ORDER):
        self.n = order
        self.counts = [defaultdict(lambda: defaultdict(int)) for _ in range(order)]   # context -> next -> count
        self.vocab = set()

    def fit(self, sentences: list[str]) -> SoundLM:
        for s in sentences:
            for w in tokens(s):
                seq = ("<",) * (self.n - 1) + w + (">",)
                for i in range(self.n - 1, len(seq)):
                    for k in range(self.n):
                        self.counts[k][seq[i - k:i]][seq[i]] += 1
                    self.vocab.add(seq[i])
        self.counts = [{c: dict(nx) for c, nx in ck.items()} for ck in self.counts]
        self.tot = [{c: sum(nx.values()) for c, nx in ck.items()} for ck in self.counts]
        return self

    def prob(self, ctx: tuple, x: str) -> float:
        p = 1.0 / (len(self.vocab) + 1)
        for k in range(self.n):
            c = ctx[len(ctx) - k:] if k else ()
            nx = self.counts[k].get(c)
            if not nx:
                break
            t, u = self.tot[k][c], len(nx)
            p = (nx.get(x, 0) + u * p) / (t + u)
        return p

    def logprob(self, w: tuple[str, ...]) -> float:
        seq = ("<",) * (self.n - 1) + w + (">",)
        return sum(math.log(self.prob(seq[i - self.n + 1:i], seq[i])) for i in range(self.n - 1, len(seq)))


def _sentences(lang: str, split: str = "test") -> list[str]:
    p = ROOT / "data" / "fleurs" / f"{FLEURS[lang]}_{split}.tsv"
    if not p.exists():
        return []
    csv.field_size_limit(10**7)
    seen = []
    with open(p, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) > 2:
                seen.append(row[2])
    return list(dict.fromkeys(seen))


@lru_cache(maxsize=1)
def models() -> dict[str, SoundLM]:
    """One model per language that has FLEURS test text on disk; cached in models/ (rebuilt when the text changes)."""
    stamp = tuple((l, (ROOT / "data" / "fleurs" / f"{c}_test.tsv").stat().st_size)
                  for l, c in FLEURS.items() if (ROOT / "data" / "fleurs" / f"{c}_test.tsv").exists())
    cache = ROOT / "models" / "lexlid.pkl"
    if cache.exists():
        saved = pickle.loads(cache.read_bytes())
        if saved.get("stamp") == stamp:
            return saved["models"]
    out = {l: SoundLM().fit(_sentences(l)) for l, _ in stamp}
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(pickle.dumps({"stamp": stamp, "models": out}))
    return out


def score(text: str, langs: list[str]) -> tuple[dict[str, float], int]:
    """Per-language log-likelihood of the text's sounds (0 for a language without a model), and how many sounds
    were scored. Differences between languages are what matter; the absolute values are not comparable across texts."""
    m = models()
    ws = tokens(text or "")
    n = sum(len(w) + 1 for w in ws)
    out = {}
    for l in langs:
        out[l] = sum(m[l].logprob(w) for w in ws) if l in m and ws else 0.0
    if ws:                                  # a language with no model gets the mean, so it is neither helped nor hurt
        have = [out[l] for l in langs if l in m]
        for l in langs:
            if l not in m:
                out[l] = sum(have) / len(have) if have else 0.0
    return out, n
