"""Learn how Prisma spells common English words inside each Indian language, from Gnani's own speech stack.

    python tools/harvest_loanwords.py [--langs hi,kn,...]

Indian call speech is full of English ("mera account balance check karna hai"). Prisma writes those words in the
native script, and the same word turns up spelled several ways across a corpus ("ऑपर्चुनिटी", "ऑपर्च्युनिटी",
"अपॉर्चुनिटी"). That makes training targets noisy and inflates disagreement between models. Timbre reads each English
word under the language's code, Prisma transcribes it, and the reply is Prisma's own spelling: the canonical form.

Two readings (batches of 5, then the same batches reversed); a word keeps its spelling only if both readings agree on
the batch position, else it is asked alone. Writes curate/loanword_lexicon.json: {lang: {english: spelling}}.
"""

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from curate.gnani import Prisma, Timbre, load_env  # noqa: E402
from curate.lid import PRISMA  # noqa: E402

LANGS = ["hi", "mr", "gu", "bn", "pa", "kn", "ta", "te", "ml"]
# what Indian call traffic borrows from English: banking, insurance, telecom, commerce, collections, health, travel,
# plus the everyday words that every language now uses
WORDS = """account balance bank loan card credit debit payment transfer branch cheque interest amount limit statement
transaction deposit withdraw refund cashback discount offer charges premium policy claim insurance renewal nominee
mobile phone number recharge plan data network sim signal call message internet wifi
order delivery courier address pincode return exchange product price booking ticket
customer service care complaint problem issue support executive manager team office officer
doctor hospital medicine appointment report test
time date day week month year minute hour
okay sorry please thank yes no hello
email password login online application form document verification process update details information
option opportunity example effect exam result college school company job salary
car bike train bus flight hotel
""".split()


# Prisma's spelling of the English word is also an everyday native word, and FLEURS cannot show it (the native word is
# absent from its text): found by reading every match in the sample. Tamil கால் is "leg" / "a quarter".
REVIEWED_HOMOGRAPHS = {"ta": {"call"}}


def drop_homographs(lex: dict) -> None:
    """A spelling that is one of a language's 50 commonest words in FLEURS (formal native text) is a native word, not a
    loanword: rewriting it would corrupt native speech. Hindi "year" came back as यह ("this"), Tamil "hour" as அவர்
    ("he/she"). Those entries move to `homographs`."""
    from collections import Counter

    from curate.bench import load_refs
    from curate.codemix import key
    refs = load_refs(ROOT / "data" / "fleurs")
    for lang, e in lex.items():
        cnt = Counter(key(w) for _, _, n in refs.get(lang, []) for w in n.split())
        top = {k for k, _ in cnt.most_common(50)}
        out = {}
        for en, sp in list(e["words"].items()):
            why = ("one of the 50 commonest native words in FLEURS" if key(sp) in top else
                   "reviewed: an everyday native word" if en in REVIEWED_HOMOGRAPHS.get(lang, ()) else None)
            if why:
                out[en] = {"spelling": e["words"].pop(en), "why": why}
        e["homographs"] = out
        e["homograph_check"] = "fleurs_top50" if lang in refs else "reviewed_list_only"


def words(t: str) -> list[str]:
    return "".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in t or "").lower().split()


def read(tts, stt, ws, code, tries=4):
    for k in range(tries):
        try:
            a, sr = tts.synthesize(", ".join(ws), code)
            return words(stt.transcribe(a, sr, code).get("transcript"))
        except Exception as e:
            if k == tries - 1:
                raise
            print(f"retry {ws[0]} after {type(e).__name__}", flush=True)
            time.sleep(5 * 2 ** k)


def reading(tts, stt, code, reverse):
    got = {}
    for i in range(0, len(WORDS), 5):
        batch = WORDS[i:i + 5][::-1 if reverse else 1]
        heard = read(tts, stt, batch, code)
        if len(heard) == len(batch):
            got.update(zip(batch, heard))
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--clean-only", action="store_true", help="only re-run the homograph check on the saved lexicon")
    args = ap.parse_args()
    out_p = ROOT / "curate" / "loanword_lexicon.json"
    if args.clean_only:
        lex = json.loads(out_p.read_text(encoding="utf-8"))
        for e in lex.values():                                  # put back anything dropped before, then re-check
            e["words"].update({en: h["spelling"] for en, h in e.pop("homographs", {}).items()})
        drop_homographs(lex)
        out_p.write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8")
        print({lang: list(e["homographs"]) for lang, e in lex.items()})
        return
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    tts, stt = Timbre(ROOT / "runs/loanlex/cache/timbre"), Prisma(ROOT / "runs/loanlex/cache/prisma")
    lex = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    for lang in args.langs.split(","):
        code = PRISMA[lang]
        fwd, rev = reading(tts, stt, code, False), reading(tts, stt, code, True)
        table, agreed, alone, odd = {}, 0, 0, []
        for w in WORDS:
            if w in fwd and fwd[w] == rev.get(w):
                table[w] = fwd[w]; agreed += 1
                continue
            heard = read(tts, stt, [w], code)                      # the two readings differ, or one lost it
            if len(heard) == 1:
                table[w] = heard[0]; alone += 1
            else:
                odd.append({"word": w, "heard": " ".join(heard)})
        # a spelling given for two different English words cannot say which it is: drop both
        seen = {}
        for w, s in table.items():
            seen.setdefault(s, []).append(w)
        clash = {s: ws for s, ws in seen.items() if len(ws) > 1}
        for s, ws in clash.items():
            for w in ws:
                table.pop(w); odd.append({"word": w, "clash": s, "with": ws})
        # a reply in Latin letters is the English word itself, not a native spelling: nothing to learn
        table = {w: s for w, s in table.items() if not s.isascii()}
        lex[lang] = {"words": table, "agreed_by_both_readings": agreed, "asked_alone": alone, "notes": odd}
        drop_homographs({lang: lex[lang]})
        out_p.write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{lang}: {len(table)}/{len(WORDS)} spellings ({agreed} agreed by both readings, {alone} asked alone), "
              f"{len(odd)} notes", flush=True)


if __name__ == "__main__":
    main()
