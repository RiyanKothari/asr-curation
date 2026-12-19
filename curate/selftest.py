"""Self-test: the pipeline is run against errors and answers it does not know are planted.

Without labels nobody can say how good a filter is, so two kinds of known truth are planted:

A. Planted bad transcripts (canaries). Real segments the pipeline accepted get a corrupted transcript of a known kind:
   truncated, a middle chunk dropped, words swapped for other words, a hallucinated tail, a decoding loop, a changed
   number, another segment's transcript (misaligned label), and Prisma's real output with the WRONG language code.
   Each is re-scored on the real audio. Catch rate = share no longer auto-accepted, per kind.

B. Known-answer audio. Sentences in each language are spoken by Gnani Timbre, passed through Diapason's phone-line
   simulator (clean, landline, fan room, street, market) and sent through the whole pipeline blind: language ID,
   Prisma, MMS, scoring. Because the true text is known, the true error rate of what the pipeline accepts is measured,
   and the language ID is checked.

C. Calibration. A small logistic model learns, from A and B, P(transcript usable | signals). Its reliability (does
   0.8 mean 80%?) is reported, and it is applied to the real segments as p_good next to the rule-based tier.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf

from . import lid as lidmod
from .asr import best_of_two, mms_pass
from .audio import snr_db
from .channel.sim import PRESETS, apply_channel
from .channel._audio import resample
from .common import ROOT, Run, read_jsonl, write_jsonl
from .gnani import Prisma, Timbre, load_env
from .score import score_row
from .text import NUMBER_UNITS, cer

KINDS = ["truncate", "drop_middle", "swap_words", "hallucinated_tail", "repetition_loop", "change_number",
         "misaligned_label", "wrong_language"]
WRONG = {"hi": "kn-IN", "kn": "hi-IN", "gu": "hi-IN", "bn": "hi-IN", "ta": "hi-IN", "te": "hi-IN", "ml": "hi-IN",
         "mr": "kn-IN", "pa": "hi-IN", "or": "hi-IN", "en": "hi-IN", "ur": "kn-IN"}
BASE: dict = {}
FEATS = ["fit", "agree_excess", "cps", "script_share", "len_ratio", "ngram_repeat", "max_word_run", "oov", "unexplained_s",
         "weakest_word"]


def corrupt(kind: str, row: dict, pool: list[str], rng: random.Random, prisma: Prisma) -> str | None:
    w = row["prisma_text"].split()
    if kind == "truncate":
        return " ".join(w[: max(1, len(w) // 2)]) if len(w) >= 4 else None
    if kind == "drop_middle":
        a, b = len(w) // 3, 2 * len(w) // 3
        return " ".join(w[:a] + w[b:]) if len(w) >= 6 else None
    if kind == "swap_words":
        other = " ".join(pool).split()
        if len(w) < 4 or not other:
            return None
        return " ".join(rng.choice(other) if rng.random() < 0.35 else t for t in w)
    if kind == "hallucinated_tail":
        return row["prisma_text"] + " " + rng.choice(pool) if pool else None
    if kind == "repetition_loop":
        tail = " ".join(w[-2:]) if len(w) >= 2 else row["prisma_text"]
        return row["prisma_text"] + (" " + tail) * 5
    if kind == "change_number":
        # the realistic error: one spoken number heard as another ("ಮೂರು" -> "ಐದು"); in call data that is a wrong
        # amount, date or account digit. Clips without a number word get one spoken number inserted instead.
        units = NUMBER_UNITS.get(row["language"], [])
        hits = [i for i, t in enumerate(w) if t in units]
        if hits and len(units) > 1:
            i = rng.choice(hits)
            return " ".join(w[:i] + [rng.choice([u for u in units if u != w[i]])] + w[i + 1:])
        if len(w) < 3 or not units:
            return None
        i = rng.randrange(len(w))
        return " ".join(w[:i] + [rng.choice(units[1:])] + w[i:])
    if kind == "misaligned_label":
        return rng.choice([p for p in pool if p != row["prisma_text"]] or [None])
    if kind == "wrong_language":
        x, _ = sf.read(row["_abs"], dtype="float32")
        try:
            return (prisma.transcribe(x, 16000, WRONG[row["language"]]).get("transcript") or "").strip() or None
        except Exception:                         # API failure: this canary is not planted (counted as not planted)
            return None
    return None


def canaries(r: Run, rows: list[dict], prisma: Prisma, rng: random.Random, frozen: list | None = None) -> list[dict]:
    """Plant bad transcripts on real audio. With `frozen` (from an earlier run) the exact same bad texts are replayed
    on the same segments, so two versions of the pipeline are graded on the same exam."""
    byid = {x["segment_id"]: x for x in rows}
    if frozen:
        plan = [(byid[c["segment_id"]] | {"prisma_text": c["original"]}, c["kind"], c["planted"])
                for c in frozen if c["segment_id"] in byid]
    else:
        good = [x for x in rows if x["tier"] == "accept"]
        by_lang = defaultdict(list)
        for x in good:
            by_lang[x["language"]].append(x["prisma_text"])
        n = max(len(KINDS) * 6, int(len(rows) * r.cfg["selftest"]["canary_rate"]))
        picks = rng.sample(good, min(n, len(good))) if good else []
        plan = []
        for i, row in enumerate(picks):
            kind = KINDS[i % len(KINDS)]
            pool = [t for t in by_lang[row["language"]] if t != row["prisma_text"]]
            plan.append((row, kind, corrupt(kind, row | {"_abs": str(r.work / row["audio_path"])}, pool, rng, prisma)))
    out = []
    for row, kind, bad in plan:
        row = row | {"_abs": str(r.work / row["audio_path"])}
        if not bad or bad == row["prisma_text"]:
            continue
        x, _ = sf.read(row["_abs"], dtype="float32")
        m = mms_pass(x, row["mms_lang"], bad)
        planted = {k: v for k, v in row.items() if k not in ("signals", "issues", "issue_severity", "quality", "tier",
                                                              "tier_reason", "review_priority", "_abs")}
        s = score_row(planted | {"prisma_text": bad} | m, r.cfg, BASE)     # every acoustic signal recomputed on the bad text
        out.append({"kind": kind, "segment_id": row["segment_id"], "language": row["language"], "original": row["prisma_text"],
                    "planted": bad, "tier": s["tier"], "reason": s["tier_reason"], "issues": s["issues"],
                    "caught": s["tier"] != "accept", "signals": s["signals"], "label_good": 0})
    return out


def pick_known_texts(rows: list[dict], rng: random.Random, per_lang: int = 5) -> list[list[str]]:
    texts = defaultdict(list)
    for x in rows:
        if x["tier"] == "accept" and 5 <= len(x["prisma_text"].split()) <= 18:
            texts[x["language"]].append(x["prisma_text"])
    return [[lang, t] for lang, ts in sorted(texts.items()) for t in rng.sample(ts, min(per_lang, len(ts)))]


def known_answer(r: Run, rows: list[dict], prisma: Prisma, rng: random.Random, chosen: list | None = None) -> list[dict]:
    timbre = Timbre(r.path("cache/timbre"))
    profiles = ["clean", "landline", "fan_room", "street", "market"]
    items = []
    failed = set()
    for lang, t in (chosen if chosen is not None else pick_known_texts(rows, rng)):
        if lang in failed:
            continue
        try:
            clean, sr = timbre.synthesize(t, lidmod.PRISMA[lang])
        except Exception as e:
            print(f"timbre {lang}: {str(e)[:100]}")
            failed.add(lang)
            continue
        for k, prof in enumerate(profiles):
            seed = int(hashlib.sha256(f"{t}|{prof}".encode()).hexdigest()[:8], 16)   # stable across runs, unlike hash()
            y, ysr, _ = apply_channel(clean, sr, PRESETS[prof], seed=seed)
            y = resample(y, ysr, 16000)
            items.append({"truth": t, "true_lang": lang, "profile": prof, "audio": y})
    if not items:
        return []
    kdir = r.path("known_answer"); kdir.mkdir(exist_ok=True)
    seg_rows = []
    for i, it in enumerate(items):
        p = kdir / f"ka_{i:04d}.wav"
        sf.write(p, it["audio"], 16000, subtype="PCM_16")
        d = it["audio"].size / 16000
        seg_rows.append({"segment_id": f"ka_{i:04d}", "file_id": f"ka_{i:04d}", "speaker_id": f"ka_{i:04d}",
                         "audio_path": str(p.relative_to(r.work)), "duration_s": d, "overlap_frac": 0.0,
                         "snr_db": snr_db(it["audio"]), "clipped_frac": float(np.mean(np.abs(it["audio"]) >= 0.999))})
    seg_rows = lidmod.resolve(seg_rows, r, prisma)    # the same language decision as the real data (no speaker prior)
    from . import third_ear
    ear = third_ear.Cached(r.path("cache/indicconformer")) if third_ear.available() else None
    out = []
    for it, s in zip(items, seg_rows):
        x = it["audio"]
        try:
            o = prisma.transcribe(x, 16000, s["prisma_lang"])
        except Exception as e:                    # one API failure costs one test item, never the whole self-test
            print(f"known-answer {s['segment_id']}: skipped, Prisma failed ({str(e)[:80]})")
            continue
        fixed = (o.get("transcript") or "").strip()
        res = best_of_two(x, s, fixed, o.get("model"))           # exactly what the real data gets
        ptxt = res["prisma_text"]
        ic = {}
        if ear is not None and s["language"] in third_ear.LANGS:      # the third ear, as the real data gets it
            ic = {"ic_text": ear(x, s["language"]), "ic_lang": s["language"]}
        sc = score_row(s | {"prisma_error": None} | res | ic, r.cfg, BASE)
        true_cer = cer(it["truth"], ptxt)
        auto = (s.get("prisma_auto_text") or "").strip()
        out.append({"segment_id": s["segment_id"], "profile": it["profile"], "true_lang": it["true_lang"],
                    "lid": s["language"], "lid_ok": s["language"] == it["true_lang"], "truth": it["truth"],
                    "lid_voxlingua": s["lid_audio"], "lid_prisma_auto": s["lid_prisma"],
                    "prisma_text": ptxt, "true_cer": round(true_cer, 3), "tier": sc["tier"], "reason": sc["tier_reason"],
                    "tier_without_third_ear": sc.get("tier_without_third_ear", sc["tier"]),
                    "true_cer_fixed": round(cer(it["truth"], fixed), 3),
                    "true_cer_auto": round(cer(it["truth"], auto), 3) if auto else None,
                    "text_source": res.get("text_source"), "version_winner": res.get("version_winner"),
                    "issues": sc["issues"], "signals": sc["signals"], "label_good": int(true_cer <= 0.10)})
    return out


def featvec(sig: dict) -> list[float]:
    return [sig["fit"], max(0.0, sig["agree_cer"] - sig.get("agree_base", 0.25)), min(sig["cps"], 40), sig["script_share"],
            min(sig["len_ratio"], 4), sig["ngram_repeat"], min(sig["max_word_run"], 8), sig.get("oov", 0.0),
            min(sig.get("unexplained_s", 0.0), 5), max(sig.get("weakest_word", 0.0), -20)]


def promote_threshold(p: np.ndarray, y: np.ndarray, target: float = 0.95, min_n: int = 30, src=None) -> dict | None:
    """The lowest calibrated confidence above which transcripts are good at least `target` of the time, measured on
    cross-validated predictions (each label scored by a model that never saw it). None if no threshold reaches it."""
    for t in np.round(np.arange(0.50, 0.995, 0.01), 2):
        sel = p >= t
        if sel.sum() >= min_n and y[sel].mean() >= target:
            by = {}
            if src is not None:                          # precision above the line, per kind of evidence
                for k in sorted(set(src)):
                    m = sel & (src == k)
                    if m.any():
                        by[k] = {"n": int(m.sum()), "precision": round(float(y[m].mean()), 3)}
            return {"threshold": float(t), "precision_cv": round(float(y[sel].mean()), 3), "n_above": int(sel.sum()),
                    "target": target, "by_source": by}
    return None


def calibrate(examples: list[dict], target=0.92):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    X = np.array([featvec(e["signals"]) for e in examples])
    y = np.array([e["label_good"] for e in examples])
    src = np.array([e.get("src", "?") for e in examples])
    if len(set(y)) < 2 or len(y) < 20:
        return None, {}
    clf = LogisticRegression(max_iter=2000, C=1.0)
    p = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]       # honest: each example scored by a model that never saw it
    clf.fit(X, y)
    bins = []
    for lo in np.arange(0, 1, 0.2):
        sel = (p >= lo) & (p < lo + 0.2 + (1e-9 if lo >= 0.8 else 0))
        if sel.any():
            bins.append({"p_range": f"{lo:.1f}-{lo + 0.2:.1f}", "n": int(sel.sum()), "mean_p": round(float(p[sel].mean()), 3),
                         "actual_good": round(float(y[sel].mean()), 3)})
    brier = float(np.mean((p - y) ** 2))
    # the bar a promoted segment must clear: a fixed precision on held-out labels (selftest.promote_precision, default
    # 0.92, above the accept tier's own measured precision so promotions raise the average), or "match_accept"
    tiers = np.array([e.get("tier") for e in examples])
    acc = tiers == "accept"
    acc_prec = round(float(y[acc].mean()), 3) if acc.any() else None
    tgt = (acc_prec if acc_prec is not None else 0.95) if target == "match_accept" else float(target)
    return clf, {"n": int(len(y)), "positives": int(y.sum()), "brier": round(brier, 4), "reliability": bins,
                 "accept_precision_labelled": acc_prec,
                 "promote": promote_threshold(p, y, tgt, src=src),
                 # the whole dial, so a data lead can choose a different point knowingly
                 "promote_curve": [{"threshold": float(t), "n": int((p >= t).sum()),
                                    "precision": round(float(y[p >= t].mean()), 3) if (p >= t).any() else None,
                                    "planted_through": int(((p >= t) & (src == "planted")).sum())}
                                   for t in np.round(np.arange(0.5, 0.96, 0.05), 2)],
                 "weights": dict(zip(FEATS, np.round(clf.coef_[0], 3).tolist())), "intercept": round(float(clf.intercept_[0]), 3)}


def supplied_summary(rows: list[dict]) -> dict | None:
    sup = [x for x in rows if x.get("supplied_text")]
    if not sup:
        return None
    ok = [x for x in sup if x.get("supplied_text_ok")]
    acc = [x for x in ok if x.get("tier_machine") == "accept"]
    w = lambda xs: sum(len(x["supplied_text"]) for x in xs) or 1
    return {"segments": len(sup), "verified": len(ok), "suspect": len(sup) - len(ok),
            "suspect_reasons": dict(Counter(i for x in sup for i in (x.get("supplied_issues") or []))),
            "prisma_cer_vs_verified": round(sum(x["prisma_cer_vs_supplied"] * len(x["supplied_text"]) for x in ok) / w(ok), 4) if ok else None,
            "machine_accepted": len(acc),
            "machine_precision": round(float(np.mean([x["prisma_cer_vs_supplied"] <= 0.10 for x in acc])), 3) if acc else None,
            "machine_cer_of_accepted": round(sum(x["prisma_cer_vs_supplied"] * len(x["supplied_text"]) for x in acc) / w(acc), 4) if acc else None}


def run(r: Run) -> list[dict]:
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    rng = random.Random(r.cfg["selftest"]["seed"])
    prisma = Prisma(r.path("cache/prisma"))
    from .asr import use_cache
    use_cache(r.path("cache/mms"))
    rows = list(read_jsonl(r.path("04_scored.jsonl")))
    bp = r.path("04_agree_base.json")
    BASE.clear(); BASE.update(json.loads(bp.read_text()) if bp.exists() else {})   # same baselines as the real data
    # the exam is frozen at first use (selftest_frozen.json): later runs replay the same planted texts and the same
    # known-answer sentences, so results compare across pipeline versions. Delete the file to draw a new exam.
    fp = r.path("selftest_frozen.json")
    frozen = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}
    # a small run has too few accepted sentences to build its own known-answer exam: it can borrow a larger run's
    # (selftest.exam_from: path to that run's selftest_frozen.json). Planted canaries stay this run's own: they need
    # this run's audio.
    borrowed = r.cfg.get("selftest", {}).get("exam_from")
    if not frozen.get("known_answer") and borrowed:
        bp2 = (r.config_path.parent / borrowed).resolve()
        frozen_ka = json.loads(bp2.read_text(encoding="utf-8")).get("known_answer") if bp2.exists() else None
        if frozen_ka:
            frozen = frozen | {"known_answer": frozen_ka}
            print(f"selftest: known-answer exam borrowed from {bp2} ({len(frozen_ka)} sentences)")
    chosen = frozen.get("known_answer") or pick_known_texts(rows, rng)
    can = canaries(r, rows, prisma, rng, frozen.get("canaries"))
    ka = known_answer(r, rows, prisma, rng, chosen)
    if not fp.exists():
        fp.write_text(json.dumps({"canaries": [{k: c[k] for k in ("segment_id", "kind", "original", "planted")} for c in can],
                                  "known_answer": chosen}, ensure_ascii=False, indent=0), encoding="utf-8")
    # real speech with a human reference (FLEURS matches): the most trustworthy labels we have
    real = [{"signals": x["signals"], "label_good": int(x["benchmark_match"]["prisma_cer_vs_reference"] <= 0.10)}
            for x in rows if x.get("benchmark_match")]
    # reviewers' verdicts from earlier rounds (curate apply-review): real call audio, real labels
    hp = r.path("human_labels.jsonl")
    sig = {x["segment_id"]: x["signals"] for x in rows}
    human = [{"signals": sig[h["segment_id"]], "label_good": h["label_good"]}
             for h in (read_jsonl(hp) if hp.exists() else []) if h["segment_id"] in sig]
    # outside transcripts the audio verified (curate ingest): real speech, a real reference for Prisma's text
    sup_rows = [x for x in rows if x.get("supplied_text_ok") and x.get("prisma_cer_vs_supplied") is not None]
    supplied = [{"signals": x["signals"], "label_good": int(x["prisma_cer_vs_supplied"] <= 0.10)} for x in sup_rows]
    tagged = ([c | {"src": "planted"} for c in can] + [k | {"src": "known_answer"} for k in ka] +
              [x | {"src": "benchmark"} for x in real] + [h | {"src": "human"} for h in human] +
              [x | {"src": "supplied"} for x in supplied])
    clf, cal = calibrate(tagged, r.cfg.get("selftest", {}).get("promote_precision", 0.92))
    if cal:
        cal["sources"] = {"planted_bad": len(can), "known_answer": len(ka), "real_speech_with_reference": len(real),
                          "human_review": len(human), "supplied_transcripts": len(supplied)}
    if clf is not None:
        for x in rows:
            x["p_good"] = round(float(clf.predict_proba([featvec(x["signals"])])[0, 1]), 3)
        write_jsonl(r.path("04_scored.jsonl"), rows)

    by_kind = defaultdict(lambda: [0, 0])
    for c in can:
        by_kind[c["kind"]][0] += c["caught"]; by_kind[c["kind"]][1] += 1
    acc = [k for k in ka if k["tier"] == "accept"]
    good = [k for k in ka if k["label_good"]]
    summary = {
        "canaries": {"planted": len(can), "caught": sum(c["caught"] for c in can),
                     "by_kind": {k: {"caught": v[0], "planted": v[1]} for k, v in sorted(by_kind.items())}},
        "known_answer": {
            "items": len(ka), "lid_accuracy": round(np.mean([k["lid_ok"] for k in ka]), 3) if ka else None,
            "lid_accuracy_by_source": {src: round(float(np.mean([k[f] == k["true_lang"] for k in ka])), 3) if ka else None
                                       for src, f in (("voxlingua_alone", "lid_voxlingua"), ("prisma_auto_alone", "lid_prisma_auto"),
                                                      ("fused", "lid"))},
            "tiers": dict(Counter(k["tier"] for k in ka)),
            "true_cer_of_accepted": round(float(np.mean([k["true_cer"] for k in acc])), 3) if acc else None,
            "true_cer_of_all": round(float(np.mean([k["true_cer"] for k in ka])), 3) if ka else None,
            "true_cer_by_text": {"prisma_fixed_code_v2.5": round(float(np.mean([k["true_cer_fixed"] for k in ka])), 3),
                                 "prisma_auto_v3.0": round(float(np.mean([k["true_cer_auto"] for k in ka if k["true_cer_auto"] is not None])), 3),
                                 "chosen_by_audio": round(float(np.mean([k["true_cer"] for k in ka])), 3)} if ka else None,
            "precision_accept": round(np.mean([k["label_good"] for k in acc]), 3) if acc else None,
            "recall_good": round(np.mean([k["tier"] == "accept" for k in good]), 3) if good else None,
            "by_profile": {p: {"n": len(v), "true_cer": round(float(np.mean([k["true_cer"] for k in v])), 3),
                               "accepted": sum(k["tier"] == "accept" for k in v)}
                           for p in ["clean", "landline", "fan_room", "street", "market"]
                           if (v := [k for k in ka if k["profile"] == p])},
        },
        "calibration": cal,
        # what verified outside transcripts say about the machine's own decisions: precision of what it would have
        # accepted on its own, measured on real labelled speech instead of planted errors or synthetic audio
        "supplied_transcripts": supplied_summary(rows),
        "prisma_calls": prisma.calls,
    }
    write_jsonl(r.path("05_canaries.jsonl"), can)
    write_jsonl(r.path("05_known_answer.jsonl"), ka)
    r.path("05_selftest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:3000])
    return can + ka
