"""Stage 3b: transcripts that arrive with the audio (vendor labels, subtitles, an old corpus) are checked, not trusted.

A supplied transcript is held to the same test as Prisma's: does the audio support it? MMS scores both texts against
the same audio (fit, speech the text leaves out, script), so each segment ends with one of:

    supplied_ok         the supplied text fits the audio: it becomes the label, and the gap between it and Prisma's
                        text is a real-speech measurement of Prisma's error (ground truth the sample never had)
    supplied_suspect    it does not: wrong script, words the audio does not contain, speech it leaves out, or Prisma's
                        own transcript fits the audio clearly better. The segment goes to review with both texts.

So the same stage that labels new audio also audits a purchased or legacy corpus, segment by segment.

When a transcript's stated language is not the one detected, the detectors may be wrong: a 2-second Tamil turn can sound
Malayalam to both. Prisma is then asked again in the stated language, MMS scores that reading with the stated
language's adapter, and the audio decides. The segment switches language only if the stated language's reading clearly
explains the audio better (`language_from_supplied`). Otherwise the detected language stands and the mismatch is
flagged for review.

Timed transcripts (SRT, VTT, JSON with segments) are matched to segments by time; a single text for a whole file is
used per segment only when the file is one utterance, and otherwise measured at file level (report).
"""

from __future__ import annotations

import soundfile as sf

from .asr import acoustic_score, mms_pass, use_cache
from .common import ROOT, Run, read_jsonl, write_jsonl
from .text import LANG_SCRIPT, cer, contrast_numbers, normalize, number_words, script_mix


def text_for(seg: dict, sup: dict, n_segments: int) -> str | None:
    if sup.get("cues"):
        t0, t1 = seg["start_s"], seg["end_s"]
        hit = [c["text"] for c in sup["cues"] if t0 <= (c["start"] + c["end"]) / 2 <= t1]
        return " ".join(hit).strip() or None
    if sup.get("text") and n_segments == 1:
        return sup["text"].strip()
    return None


def audit(row: dict, supplied: str, m: dict, prisma_check: list | None = None) -> tuple[bool, list[str]]:
    why = []
    want = LANG_SCRIPT.get(row.get("language"))
    mix = script_mix(supplied)
    if want and mix and mix.get(want, 0) < 0.7:
        why.append("wrong_script")
    s_fit, p_fit = m.get("fit_prisma"), row.get("fit_prisma")
    if s_fit is None or s_fit < -2.0:
        why.append("does_not_match_audio")
    elif s_fit < -1.0:
        why.append("weak_fit")
    if (m.get("unexplained_speech_s") or 0) >= 1.2:
        why.append("leaves_out_speech")
    if (m.get("weakest_word") or 0) < -15:
        why.append("word_not_heard")
    nums = set(number_words(supplied, row.get("language")))
    if any(sc is not None and sc < -6 and w in nums for w, sc in (m.get("word_check") or [])) or any(
            c["prefers"] == "b" for c in contrast_numbers(m.get("word_check"), prisma_check, row.get("language"))):
        why.append("number_not_heard")              # the amount, date or ID in the label is not what was said
    if s_fit is not None and p_fit is not None and s_fit < p_fit - 0.5 and cer(row.get("prisma_text", ""), supplied) > 0.3:
        why.append("machine_transcript_fits_better")
    if row.get("supplied_language") and row["supplied_language"] != row.get("language"):
        why.append("language_differs_from_detected")
    return not why, why


MMS_FIELDS = ("mms_text", "fit_prisma", "oov_prisma", "unexplained_speech_s", "frames", "weakest_word", "word_check",
              "mms_conf")


def second_opinion(x: dict, lang: str, a, prisma, margin: float = 0.3) -> dict | None:
    """Re-read the segment in the supplied language; return the fields to switch to if the audio prefers that reading."""
    from .lid import MMS, PRISMA
    if lang not in PRISMA or lang not in MMS or x.get("fit_prisma") is None:
        return None
    try:
        res = prisma.transcribe(a, 16000, PRISMA[lang])
    except Exception:                               # no second reading: the detected language stands, flagged
        return None
    text = (res.get("transcript") or "").strip()
    if not text:
        return None
    m = mms_pass(a, MMS[lang], text)
    if m.get("fit_prisma") is None:
        return None
    here, there = acoustic_score(x), acoustic_score(m)
    if there <= here + margin:                    # the reviewer still sees the other reading and both scores
        return {"language_check": {"supplied": lang, "score_detected": round(here, 3), "score_supplied": round(there, 3),
                                   "switched": False, "text_supplied_language": text}}
    return {k: m.get(k) for k in MMS_FIELDS} | {
        "language": lang, "prisma_lang": PRISMA[lang], "mms_lang": MMS[lang], "prisma_text": text,
        "prisma_model": res.get("model"), "text_source": "supplied_language", "lid_source": "supplied_language_verified",
        "lid_before_supplied": x["language"], "language_conf": 0.9, "word_check_fixed": None, "word_check_auto": None,
        "version_winner": None, "language_check": {"supplied": lang, "score_detected": round(here, 3),
                                                   "score_supplied": round(there, 3), "switched": True,
                                                   "text_detected_language": x.get("prisma_text")}}


def run(r: Run) -> list[dict]:
    rows = list(read_jsonl(r.path("03_asr.jsonl")))
    sp = r.path("supplied.jsonl")
    sup = {x["file_id"]: x for x in read_jsonl(sp)} if sp.exists() else {}
    if sup:
        use_cache(r.path("cache/mms"))
    per_file = {}
    for x in rows:
        per_file[x["file_id"]] = per_file.get(x["file_id"], 0) + 1
    n_ok = n_bad = n_switch = 0
    prisma = None
    for x in rows:
        for k in ("supplied_text", "supplied_text_ok", "supplied_issues", "supplied_fit", "prisma_cer_vs_supplied",
                  "supplied_language", "supplied_source"):
            x.pop(k, None)
        s = sup.get(x["file_id"])
        if not s:
            continue
        x["supplied_language"] = s.get("language")
        x["supplied_source"] = s.get("source")
        t = text_for(x, s, per_file[x["file_id"]])
        if not t or not normalize(t):
            continue
        a, _ = sf.read(r.work / x["audio_path"], dtype="float32")
        if x["supplied_language"] and x["supplied_language"] != x.get("language"):
            if prisma is None:
                from .gnani import Prisma, load_env
                load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
                prisma = Prisma(r.path("cache/prisma"))
            alt = second_opinion(x, x["supplied_language"], a, prisma)
            if alt:
                x |= alt
                n_switch += bool(alt["language_check"]["switched"])
        try:
            m = mms_pass(a, x["mms_lang"], t)
        except Exception as e:                     # no check possible: keep the text, let a person decide
            m = {"fit_prisma": None, "mms_error": str(e)[:150]}
        ok, why = audit(x, t, m, x.get("word_check"))
        x |= {"supplied_text": t, "supplied_text_ok": ok, "supplied_issues": why, "supplied_fit": m.get("fit_prisma"),
              "supplied_unexplained_s": m.get("unexplained_speech_s"), "supplied_weakest_word": m.get("weakest_word"),
              "prisma_cer_vs_supplied": round(cer(t, x.get("prisma_text", "")), 4)}
        n_ok += ok; n_bad += not ok
    write_jsonl(r.path("03_labels.jsonl"), rows)
    if sup:
        print(f"labels: {len(sup)} files with supplied transcripts; {n_ok} segments verified, {n_bad} suspect; "
              f"{n_switch} segments moved to the supplied language by a second reading", flush=True)
    return rows
