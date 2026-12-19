"""Stages 4-6: is a transcript good enough to train on, what is wrong with it, and what to do when signals disagree.

Signals per segment (all stored, so any decision can be audited and re-made with new thresholds):
  acoustic fit     fit_prisma: do Prisma's characters explain the audio under an independent acoustic model (MMS)
  agreement        CER between Prisma and MMS transcripts (character level: Indian scripts tokenise badly into words)
  speaking rate    characters per second of speech; too high = text the audio cannot hold, too low = text missing
  script           the transcript is in the script its language uses (Prisma writes whatever script it is asked for)
  repetition       decoding loops: a word or phrase repeating, or text that compresses suspiciously well
  numbers          amounts, dates and IDs: any number in the transcript must be backed by a good acoustic fit
  audio            SNR, clipping, overlap with another speaker, language confidence

Detectors turn signals into named issues. Each issue is "reject" (the label would teach the model something false)
or "review" (a person should listen). The tier then follows a fixed precedence (stage 6):

  1. any reject issue                         -> reject
  2. Prisma fits but MMS disagrees, or the reverse -> review   (one model alone never makes a label: no self-teaching)
  3. any review issue                         -> review
  4. quality >= accept                        -> accept
  5. quality <  reject                        -> reject
  6. otherwise                                -> review
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from .common import Run, read_jsonl, write_jsonl
from .text import LANG_SCRIPT, NUMBER_SET, cer, contrast_numbers, normalize, numbers, repetition, script_mix, script_of


def clip01(v: float) -> float:
    return max(0.0, min(1.0, v))


def features(row: dict) -> dict:
    p, m = row.get("prisma_text") or "", row.get("mms_text") or ""
    speech_s = max(row["duration_s"] - 0.3, 0.3)         # padding is not speech
    chars = len(normalize(p).replace(" ", ""))
    mix = script_mix(p)
    want = LANG_SCRIPT[row["language"]]
    rep = repetition(p)
    fit = row.get("fit_prisma")
    return {
        "agree_cer": round(cer(p, m), 3) if p and m else 1.0,
        "fit": fit if fit is not None else -9.0,
        "cps": round(chars / speech_s, 2),
        "chars": chars,
        "script_share": mix.get(want, 0.0) + (mix.get("latin", 0.0) if want != "latin" else 0.0),   # Latin is allowed code-mix
        "script_main": next(iter(mix), None),
        "latin_share": mix.get("latin", 0.0),
        # letters of another Indian script inside the label (Prisma switching script mid-sentence): a model cannot
        # learn a Kannada word spelled in Malayalam letters. Latin is code-mix and allowed; punctuation is ignored.
        "foreign_letters": sum(1 for ch in p if unicodedata.category(ch)[0] in "LM"
                               and script_of(ch) not in (None, want, "latin")),
        "len_ratio": round(len(normalize(p)) / max(1, len(normalize(m))), 2) if m else (9.0 if p else 1.0),
        **rep,
        "oov": row.get("oov_prisma") or 0.0,
        "unexplained_s": row.get("unexplained_speech_s") or 0.0,
        "weakest_word": row["weakest_word"] if row.get("weakest_word") is not None else 0.0,
        "numbers": numbers(p, row.get("language")),
        "number_word_scores": [sc for w, sc in (row.get("word_check") or [])
                               if sc is not None and (w in NUMBER_SET.get(row.get("language"), ()) or any(ch.isdigit() for ch in w))],
    }


def language_issues(row: dict) -> list[tuple[str, str]]:
    """Is the language label safe to train on without a person?"""
    issues = []
    if row["language_conf"] < 0.6:
        issues.append(("uncertain_language", "review"))
    # The conversation overruled a turn that was sure of itself on its own (calibrated for its length): a real switch
    # to another language is rare but costly (a transcript in the wrong language), so a person looks. Older runs
    # without the flag keep the old rule.
    held = row["lid_held"] if "lid_held" in row else row["lid_source"] == "speaker_prior" and row["lid_audio_conf"] > 0.8
    if held:
        issues.append(("language_switch", "review"))
    # The other way round: the turn won against the rest of its speaker's conversation. Both models can agree and
    # still be wrong together (a Hindi speaker's turns heard as Punjabi, and those turns then vouch for each other),
    # and real switches are rare (2 of 1,504 long turns), so every one is checked by a person.
    elif (row.get("lid_prior") and row["language"] != row["lid_prior"] and row.get("lid_prior_conf", 0) >= 0.6
          and row["language"] != "en"):
        issues.append(("against_speaker_language", "review"))
    return issues


def detect(row: dict, f: dict, cfg: dict) -> list[tuple[str, str]]:
    lo, hi = cfg["score"]["cps_range"]["default"]
    issues: list[tuple[str, str]] = []
    speechy = row["duration_s"] >= 1.0
    if row.get("prisma_error"):
        issues.append(("asr_error", "reject"))
    if row.get("mms_error"):
        issues.append(("independent_check_failed", "review"))      # no second opinion: a person decides
    if not f["chars"]:
        issues.append(("empty_transcript" if speechy else "no_speech", "reject"))
        return issues
    if f["script_share"] < 0.7:
        issues.append(("wrong_script", "reject"))
    elif f.get("foreign_letters", 0) > 0:
        issues.append(("mixed_script", "review"))
    if row.get("oov_prisma", 0) > 0.25:
        issues.append(("chars_outside_alphabet", "review"))
    if f["max_word_run"] >= 4 or f["ngram_repeat"] > 0.5 or f["compression"] > 3.5:
        issues.append(("repetition_loop", "reject"))
    if f["cps"] > hi:
        issues.append(("too_much_text_for_audio", "reject" if f["cps"] > hi * 1.5 else "review"))
    if f["cps"] < lo and row["duration_s"] >= 2:
        issues.append(("too_little_text_for_audio", "reject" if f["cps"] < lo / 2 else "review"))
    if f["len_ratio"] < 0.5 and row["duration_s"] >= 2:
        issues.append(("possibly_truncated", "review"))
    if f["unexplained_s"] >= 1.2:
        issues.append(("speech_missing_from_transcript", "reject"))   # forced alignment: words were said that the text lacks
    elif f["unexplained_s"] >= 0.5:
        issues.append(("some_speech_unaccounted", "review"))
    if f["fit"] < -2.0:
        issues.append(("text_does_not_match_audio", "reject"))
    elif f["fit"] < -1.0:
        issues.append(("weak_acoustic_fit", "review"))
    sc = cfg["score"]
    if f["number_word_scores"] and min(f["number_word_scores"]) < sc.get("number_word_min", -6.0):
        issues.append(("number_not_heard", "review"))            # the audio does not support this amount, date or ID
    elif f["numbers"] and f["fit"] < -0.6:
        issues.append(("unverified_number", "review"))
    # the two Prisma versions wrote different numbers for the same audio: an amount, date or ID is in doubt
    for c in contrast_numbers(row.get("word_check_fixed"), row.get("word_check_auto"), row.get("language")):
        chosen_is_a = row.get("text_source") != "auto"
        if c["prefers"] is None:
            issues.append(("versions_disagree_on_number", "review")); break
        if (c["prefers"] == "a") != chosen_is_a:
            issues.append(("number_contested", "review")); break
    if f["weakest_word"] < sc.get("word_min", -15.0):
        issues.append(("word_not_heard", "review"))              # one word the audio flatly contradicts
    if row["overlap_frac"] > 0.6:
        issues.append(("overlapping_speech", "reject"))
    elif row["overlap_frac"] > 0.2:
        issues.append(("some_overlap", "review"))
    if row.get("speaker_ambiguity", 0) > 0.5:
        issues.append(("uncertain_speaker", "review"))            # mono only: may hold two voices
    if row["clipped_frac"] > 0.01:
        issues.append(("clipped_audio", "review"))
    if isinstance(row.get("snr_db"), (int, float)) and not math.isnan(row["snr_db"]) and row["snr_db"] < 6:
        issues.append(("low_snr", "review"))
    issues += language_issues(row)
    return issues


def excess_disagreement(f: dict, base: float) -> float:
    """How much more MMS disagrees with Prisma than it typically does in this language when Prisma's text fits.

    MMS decodes without a language model, so on conversational Indic speech its own transcript is often a phonetic
    guess (measured: median CER vs Prisma 0.17 Hindi, 0.23 Kannada, 0.33 Gujarati, on well-fitting segments). An
    absolute threshold therefore punishes languages where MMS is weak, not transcripts that are wrong.
    """
    return max(0.0, f["agree_cer"] - base)


def quality(row: dict, f: dict) -> float:
    fit_term = clip01((f["fit"] + 2.0) / 2.0)                    # fit 0 -> 1, fit -2 -> 0
    agree_term = clip01(1 - excess_disagreement(f, f["agree_base"]) / 0.4)   # typical for the language -> 1
    q = 0.55 * fit_term + 0.45 * agree_term
    if row["language_conf"] < 0.8:
        q *= 0.9
    if row["overlap_frac"] > 0.1:
        q *= 0.9
    return round(q, 3)


def tier(issues: list[tuple[str, str]], f: dict, q: float, cfg: dict) -> tuple[str, str]:
    if any(s == "reject" for _, s in issues):
        return "reject", next(n for n, s in issues if s == "reject")
    fit_ok = f["fit"] > -0.6
    agree_ok = excess_disagreement(f, f["agree_base"]) < cfg["score"].get("agree_margin", 0.25)
    if fit_ok != agree_ok:
        return "review", "models_disagree" if fit_ok else "fit_disagrees_with_agreement"
    if issues:
        return "review", issues[0][0]
    if q >= cfg["score"]["accept"]:
        return "accept", "all_signals_agree"
    if q < cfg["score"]["reject"]:
        return "reject", "low_quality"
    return "review", "borderline_quality"


def review_priority(rows: list[dict]) -> None:
    """Order the review queue by what a minute of human time buys: uncertain clips, rare languages, numbers first."""
    hours = Counter()
    for r in rows:
        hours[r["language"]] += r["duration_s"]
    total = sum(hours.values()) or 1
    for r in rows:
        if r["tier"] != "review":
            r["review_priority"] = None
            continue
        q = r["p_good"] if r.get("p_good") is not None else r["quality"]   # calibrated, once the self-test has run
        uncertainty = 1 - abs(q - 0.5) * 2
        rarity = min(3.0, (total / len(hours)) / max(hours[r["language"]], 1))
        r["review_priority"] = round((0.4 + uncertainty) * (0.5 + rarity) * (1.5 if r["signals"]["numbers"] else 1.0), 3)
    # diversity: the 10th doubtful clip of one speaker teaches less than the 1st of another, so each speaker's clips
    # are discounted in order of value (1, 1/1.3, 1/1.6, ...): review time spreads across voices, as in active learning
    by_spk = defaultdict(list)
    for r in rows:
        if r.get("review_priority") is not None:
            by_spk[r.get("speaker_id")].append(r)
    for clips in by_spk.values():
        for k, r in enumerate(sorted(clips, key=lambda r: -r["review_priority"])):
            r["review_priority"] = round(r["review_priority"] / (1 + 0.3 * k), 3)


def agreement_baselines(rows: list[dict], min_n: int = 20) -> dict[str, float]:
    """Per language: median Prisma-vs-MMS CER over segments whose text fits the audio well (fit >= -0.3).

    A median of the well-fitting segments, so it measures MMS's own noise floor, not a quota of what passes.
    """
    by = defaultdict(list)
    for x in rows:
        if x.get("fit_prisma") is not None and x["fit_prisma"] >= -0.3 and x.get("prisma_text") and x.get("mms_text"):
            by[x["language"]].append(cer(x["prisma_text"], x["mms_text"]))
    allv = [v for vs in by.values() for v in vs]
    base = {"_all": round(float(np.median(allv)), 3) if allv else 0.25}
    base.update({l: round(float(np.median(v)), 3) for l, v in by.items() if len(v) >= min_n})
    return base


AUDIO_ISSUES = ("overlapping_speech", "some_overlap", "uncertain_speaker", "clipped_audio", "low_snr", "no_speech")


def score_row(row: dict, cfg: dict, base: dict | None = None) -> dict:
    f = features(row)
    base = base or {}
    f["agree_base"] = base.get(row.get("language"), base.get("_all", 0.25))
    issues = detect(row, f, cfg)
    q = quality(row, f)
    t, why = tier(issues, f, q, cfg)
    machine = t
    if row.get("supplied_text"):
        # a supplied transcript that the audio supports becomes the label; problems with the AUDIO still count
        names = dict(issues)
        audio_bad = [n for n in AUDIO_ISSUES if n in names]
        if not row.get("supplied_text_ok"):
            t, why = "review", "supplied_transcript_suspect"
        elif any(names[n] == "reject" for n in audio_bad):
            t, why = "reject", next(n for n in audio_bad if names[n] == "reject")
        elif audio_bad:
            t, why = "review", audio_bad[0]
        else:
            t, why = "accept", "supplied_transcript_verified"
    pre = {}
    if not row.get("supplied_text"):
        from .third_ear import promote
        if (got := promote(row, t, why, [n for n, _ in issues])):
            pre = {"tier_without_third_ear": t, "tier_reason_without_third_ear": why}
            t, why = got
    return row | pre | {"tier_machine": machine,"signals": f, "issues": [n for n, _ in issues], "issue_severity": dict(issues), "quality": q,
                  "tier": t, "tier_reason": why}


def run(r: Run) -> list[dict]:
    raw = list(read_jsonl(r.path("03_labels.jsonl") if r.path("03_labels.jsonl").exists() else r.path("03_asr.jsonl")))
    from .third_ear import texts
    ear = texts(r)                                     # IndicConformer's text, when `curate third-ear` has run
    raw = [x | ear.get(x["segment_id"], {}) for x in raw]
    base = agreement_baselines(raw)
    r.path("04_agree_base.json").write_text(json.dumps(base, indent=1))
    print("MMS noise floor (median CER vs Prisma on well-fitting segments):", base)
    rows = [score_row(x, r.cfg, base) for x in raw]
    review_priority(rows)
    write_jsonl(r.path("04_scored.jsonl"), rows)
    c = Counter(x["tier"] for x in rows)
    h = Counter()
    for x in rows:
        h[x["tier"]] += x["duration_s"] / 3600
    print({k: f"{c[k]} segs / {h[k]:.2f} h" for k in c})
    print("top reasons:", Counter(x["tier_reason"] for x in rows).most_common(8))
    return rows
