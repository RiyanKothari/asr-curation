"""Learn how Prisma spells every number 0-99, in every language, from Gnani's own speech stack.

    python tools/harvest_numbers.py [--langs hi,kn,...]

Timbre reads the numbers aloud (digits in, speech out); Prisma transcribes them. Since curation labels are Prisma's
text, these are exactly the spellings the redaction must recognise, including the irregular 11-99 words of Hindi,
Bengali, Gujarati, Marathi and Punjabi and the fused tens+unit words of the Dravidian languages.

Two readings: batches of 5 ("41, 42, 43, 44, 45"), then the same batches reversed ("45, 44, ..."), so a word slipping
one place in a batch is caught. A batch whose transcript does not have exactly 5 words is redone one number per call.
A word the two readings place on different numbers goes to the number that, asked alone, is read as that word. A single-number reply of more than one word, or a word given for two different numbers, is recorded as
a conflict and left out: a wrong entry would cut ordinary words out of the audio. Numbers left out are then asked
again one per call, and kept only if the word is not already another number's. Writes curate/number_lexicon.json.
"""

import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from curate.gnani import Prisma, Timbre, load_env  # noqa: E402
from curate.lid import PRISMA  # noqa: E402
from curate.redact import COLLOQUIAL  # noqa: E402

LANGS = ["hi", "mr", "gu", "bn", "pa", "kn", "ta", "te", "ml"]


def words(t: str) -> list[str]:
    return "".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in t or "").lower().split()


def read(tts, stt, nums, code, tries=4):
    import time
    for k in range(tries):                              # the API sometimes drops the connection: back off and retry
        try:
            a, sr = tts.synthesize(", ".join(map(str, nums)), code)
            return words(stt.transcribe(a, sr, code).get("transcript"))
        except Exception as e:
            if k == tries - 1:
                raise
            print(f"retry {nums[0]} after {type(e).__name__}", flush=True)
            time.sleep(5 * 2 ** k)


def reading(tts, stt, code, reverse):
    """One reading of 0-99 in batches of 5 (reversed inside each batch when `reverse`): {word: {numbers}}, odd replies."""
    got, odd = defaultdict(set), []
    for start in range(0, 100, 5):
        nums = list(range(start, start + 5))[::-1 if reverse else 1]
        ws = read(tts, stt, nums, code)
        pairs = list(zip(nums, ws)) if len(ws) == len(nums) else None
        if pairs is None:
            pairs = []
            for n in nums:
                w = read(tts, stt, [n], code)
                (pairs.append((n, w[0])) if len(w) == 1 else odd.append({"n": n, "heard": " ".join(w)}))
        for n, w in pairs:
            if w.isascii() and w.isdigit():
                odd.append({"n": n, "heard": w})
            else:
                got[w].add(n)
    return got, odd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(LANGS))
    args = ap.parse_args()
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    tts, stt = Timbre(ROOT / "runs/numlex/cache/timbre"), Prisma(ROOT / "runs/numlex/cache/prisma")
    out_p = ROOT / "curate" / "number_lexicon.json"
    lex = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    for lang in args.langs.split(","):
        code = PRISMA[lang]
        fwd, odd1 = reading(tts, stt, code, False)
        rev, odd2 = reading(tts, stt, code, True)
        conflicts, table, agreed = odd1 + odd2, {}, 0
        single = lambda n, code=code: read(tts, stt, [n], code)
        for w in sorted(set(fwd) | set(rev)):
            ns = fwd.get(w, set()) | rev.get(w, set())
            if len(ns) == 1:
                table[w] = next(iter(ns)); agreed += w in fwd and w in rev
                continue
            # the two readings put this word on different numbers: the number that says it alone owns it
            owners = [n for n in sorted(ns) if single(n) == [w]]
            if len(owners) == 1:
                table[w] = owners[0]
            else:
                conflicts.append({"word": w, "numbers": sorted(ns), "single_owners": owners})
        # a number with no word yet is asked on its own
        for n in sorted(set(range(100)) - set(table.values())):
            w = single(n)
            if len(w) == 1 and w[0] not in table and not (w[0].isascii() and w[0].isdigit()):
                table[w[0]] = n
            else:
                conflicts.append({"n": n, "repair_heard": " ".join(w)})
        # two-word readings: "ఇరవై ఒకటి" (a tens word + a unit) needs nothing new, since the run detector joins them;
        # "இருபத்தி ரெண்டு" (a tens *prefix* + a unit) teaches the prefix, stored with its tens value
        units = {w: v for w, v in (table | COLLOQUIAL.get(lang, {})).items() if 1 <= v <= 9}
        prefixes, covered = {}, set()
        for c in conflicts:
            heard = (c.get("heard") or c.get("repair_heard") or "").split()
            if len(heard) != 2 or heard[1] not in units or c["n"] < 20:
                continue
            tens = c["n"] - units[heard[1]]
            if tens % 10:
                continue
            if table.get(heard[0]) == tens or prefixes.get(heard[0]) == tens:
                covered.add(c["n"])
            elif heard[0] not in table:
                prefixes[heard[0]] = tens; covered.add(c["n"])
        # a word that is the start of another number's word, 2+ letters shorter, may be a clipped reading ("முப்ப" for
        # "முப்பது"): kept only if that number, asked alone, comes back as exactly this word
        for w, v in list(table.items()):
            if len(w) >= 4 and any(o != w and o.startswith(w) and len(o) - len(w) >= 2 for o in table):
                again = single(v)
                if again != [w]:
                    del table[w]
                    conflicts.append({"n": v, "dropped_clipped": w, "single_heard": " ".join(again)})
        table.update(prefixes)
        missing = sorted(set(range(100)) - set(table.values()) - covered)
        lex[lang] = {"words": dict(sorted(table.items(), key=lambda kv: kv[1])), "prefixes": prefixes,
                     "agreed_by_both_readings": agreed, "missing": missing, "conflicts": conflicts}
        out_p.write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{lang}: {len(table)} words ({agreed} agreed by both readings), {len(prefixes)} tens prefixes, "
              f"missing {missing}, {len(conflicts)} notes", flush=True)


if __name__ == "__main__":
    main()
