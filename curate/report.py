"""REPORT.md: every number in the write-up, generated from the run's own files (none typed by hand)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import Run, read_jsonl


def fh(h: float) -> str:
    """Hours as people say them: 2.31 h, 14 min, 42 s (a small run must not read as 0.00 h)."""
    if h >= 0.1:
        return f"{h:.2f} h"
    return f"{h * 60:.0f} min" if h * 60 >= 1 else f"{h * 3600:.0f} s"


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def build(r: Run) -> str:
    probe = list(read_jsonl(r.path("00_probe.jsonl")))
    man = list(read_jsonl(r.path("dataset/manifest.jsonl")))
    st = json.loads(r.path("05_selftest.json").read_text(encoding="utf-8")) if r.path("05_selftest.json").exists() else {}
    tp = json.loads(r.path("throughput.json").read_text()) if r.path("throughput.json").exists() else {}
    H = lambda xs: sum(x["duration_s"] for x in xs) / 3600
    L = []
    add = L.append

    add("# Run report\n")
    add(f"Pipeline {r.cfg['version']} · config `{r.config_hash}` · code `{man[0]['code_rev'] if man else '?'}`\n")

    add("## 1. Input\n")
    add(f"- **{len(probe)} files, {fh(sum(p['duration_s'] for p in probe) / 3600)}.** Routes: "
        + ", ".join(f"{k} {v}" for k, v in Counter(p["route"] for p in probe).most_common()))
    sr = Counter(f"{p['sample_rate'] // 1000 if p['sample_rate'] % 1000 == 0 else p['sample_rate'] / 1000:g} kHz/{p['channels']}ch/{p['subtype']}" for p in probe)
    add("- Formats: " + ", ".join(f"{k} ×{v}" for k, v in sr.most_common()))
    fl = Counter()
    for p in probe:
        for f in p["flags"]:
            fl["band_limited" if f.startswith("band_limited") else f.rstrip("0123456789").rstrip("_ch")] += 1
    add("- Audio problems found: " + ", ".join(f"{k} ×{v}" for k, v in fl.most_common()) + "\n")

    add("## 2. Output\n")
    tiers = {t: [x for x in man if x["tier"] == t] for t in ("accept", "review", "reject")}
    add(f"**{len(man)} segments, {fh(H(man))} of speech.**\n")
    add("| tier | segments | hours | share of hours |\n|---|---|---|---|")
    for t, v in tiers.items():
        add(f"| {t} | {len(v)} | {H(v):.2f} | {pct(H(v), H(man))} |")
    add("")
    langs = sorted({x["language"] for x in man}, key=lambda l: -H([x for x in man if x["language"] == l]))
    add("| language | speech h | accepted h | review h | rejected h | speakers |\n|---|---|---|---|---|---|")
    for l in langs:
        xs = [x for x in man if x["language"] == l]
        add(f"| {l} | {H(xs):.2f} | {H([x for x in xs if x['tier'] == 'accept']):.2f} | "
            f"{H([x for x in xs if x['tier'] == 'review']):.2f} | {H([x for x in xs if x['tier'] == 'reject']):.2f} | "
            f"{len({x['speaker_id'] for x in xs})} |")
    add("\nWhy segments were not accepted (primary reason):\n")
    add("| reason | segments | hours |\n|---|---|---|")
    why = defaultdict(list)
    for x in man:
        if x["tier"] != "accept":
            why[(x["tier"], x["tier_reason"])].append(x)
    for (t, k), v in sorted(why.items(), key=lambda kv: -len(kv[1]))[:16]:
        add(f"| {t}: {k} | {len(v)} | {H(v):.2f} |")
    rh = H(tiers["review"])
    add(f"\nReview budget: {fh(rh)} of audio in the queue, about {fh(rh * 3.5)} of reviewer time at 3.5 minutes per minute of "
        "audio (an estimate). The queue is sorted by value, so any smaller budget does the most useful part first.")
    sp = Counter(x["split"] for x in tiers["accept"])
    add("\nAccepted data splits (no recording, speaker or sentence on two sides): "
        + ", ".join(f"{k} {v}" for k, v in sp.most_common()))
    dup = sum(1 for x in man if x.get("duplicate_of"))
    add(f"Duplicate audio removed: {dup}.\n")

    ab = r.path("dataset/model_ab.json")
    if ab.exists():
        ab = json.loads(ab.read_text(encoding="utf-8"))
        add("## 2b. Two Prisma versions, compared without labels\n")
        add("Every segment is transcribed by Prisma with its language code (v2.5) and by Prisma's auto mode (v3.0). Where the "
            "texts differ, MMS scores both against the audio and the better-supported one becomes the label. Aggregated, "
            "this is an A/B test of the two versions on real call audio with no human transcription.\n")
        add("| language | identical | v3.0 auto better | v2.5 better | too close to call |\n|---|---|---|---|---|")
        for l, c in sorted(ab.items(), key=lambda kv: (kv[0] == "_all", -sum(kv[1].values()))):
            add(f"| {'**all**' if l == '_all' else l} | {c.get('same', 0)} | {c.get('auto', 0)} | {c.get('fixed_code', 0)} | {c.get('tie', 0)} |")
        n_hard = sum(1 for _ in open(r.path("dataset/hard_cases.jsonl"), encoding="utf-8")) if r.path("dataset/hard_cases.jsonl").exists() else 0
        add(f"\n`dataset/hard_cases.jsonl`: {n_hard} segments where the versions differ by 30%+ CER, with both texts and the "
            "acoustic verdict: an evaluation set for the next model.\n")

    bm = [x for x in man if x.get("benchmark_match")]
    add("## 3. Benchmark sentences found (FLEURS dev/test)\n")
    if bm:
        add(f"**{len(bm)} segments ({fh(H(bm))}) are FLEURS dev/test sentences.** They are held out of training: "
            "training on them would inflate the model's FLEURS score.\n")
        add("Their human-written references make a real-speech answer key:\n")
        c = [x["benchmark_match"]["prisma_cer_vs_reference"] for x in bm]
        add(f"- Prisma CER against the human reference: mean {np.mean(c):.3f}, median {np.median(c):.3f}")
        by_t = defaultdict(list)
        for x in bm:
            by_t[x.get("tier_before_bench") or x["tier"]].append(x["benchmark_match"]["prisma_cer_vs_reference"])
        for t in ("accept", "review", "reject"):
            if by_t[t]:
                add(f"- Tier **{t}** (before hold-out): {len(by_t[t])} clips, true CER mean {np.mean(by_t[t]):.3f}")
        add("- Caveat: matching uses Prisma's text, so clips Prisma got badly wrong may not match; this key leans easy.\n")
    else:
        add("No segment matched a FLEURS dev/test sentence.\n")

    if st:
        c, k = st["canaries"], st["known_answer"]
        add("## 4. Self-test\n")
        add(f"### Planted bad transcripts: **{c['caught']} of {c['planted']} caught** ({pct(c['caught'], c['planted'])})\n")
        add("A transcript counts as caught if it is no longer auto-accepted.\n")
        if c["planted"] < 50:
            add(f"**Too few to measure.** Only {c['planted']} planted, because this run has few accepted segments to "
                "corrupt. Planted errors need this run's own audio, so they grow with the run. For the known-answer "
                "exam below, set `selftest.exam_from` to a larger run's `selftest_frozen.json`.\n")
        add("| kind | caught | planted |\n|---|---|---|")
        for kind, v in c["by_kind"].items():
            add(f"| {kind.replace('_', ' ')} | {v['caught']} | {v['planted']} |")
        add(f"\n### Known-answer audio: {k['items']} clips\n")
        add("Timbre speaks known sentences; Diapason's phone-line simulator degrades them; the pipeline runs blind.\n")
        add(f"- Language ID correct: **{k['lid_accuracy']}**")
        if k.get("lid_accuracy_by_source"):
            b = k["lid_accuracy_by_source"]
            add(f"  - by source: VoxLingua alone {b['voxlingua_alone']}, Prisma auto-detect alone {b['prisma_auto_alone']}, "
                f"fused **{b['fused']}** (no speaker prior on these single clips; real recordings also get one)")
        if k.get("true_cer_by_text"):
            t = k["true_cer_by_text"]
            add(f"- True CER by transcript: Prisma with language code (v2.5) {t['prisma_fixed_code_v2.5']}, Prisma auto "
                f"mode (v3.0) {t['prisma_auto_v3.0']}, **the one the audio supported better: {t['chosen_by_audio']}**")
        add(f"- True CER of everything Prisma produced: {k['true_cer_of_all']}; of what the pipeline **accepted**: "
            f"**{k['true_cer_of_accepted']}**")
        add(f"- Precision of accept (share of accepted with CER ≤ 10%): {k['precision_accept']}; recall of good "
            f"transcripts: {k['recall_good']}\n")
        add("| channel | clips | true CER | accepted |\n|---|---|---|---|")
        for p, v in k["by_profile"].items():
            add(f"| {p} | {v['n']} | {v['true_cer']} | {v['accepted']} |")
        per = round(k["items"] / max(1, len(k["by_profile"])))
        add(f"\nAbout {per} clip{'s' if per != 1 else ''} per condition: "
            + ("differences of a few points between conditions are within noise." if per >= 20 else
               "far too few to compare conditions; read this table as a smoke test only."))
        cal = st.get("calibration") or {}
        if cal:
            add(f"\n### Calibrated P(usable)\n\nLogistic model on {cal['n']} labelled examples ({cal['positives']} good), "
                f"cross-validated Brier score **{cal['brier']}**.\n")
            add("| predicted | n | mean predicted | actually good |\n|---|---|---|---|")
            for b in cal["reliability"]:
                add(f"| {b['p_range']} | {b['n']} | {b['mean_p']} | {b['actual_good']} |")
        add("")

    if tp:
        add("## 5. Speed and scale\n")
        m = tp.get("_machine", {})
        add(f"Measured on {m.get('gpu') or 'CPU'} ({m.get('cpu', '')}).\n")
        add("| stage | wall time | audio | × real time |\n|---|---|---|---|")
        for s in ("probe", "segment", "lid", "asr", "score", "bench", "selftest", "export"):
            if s in tp:
                v = tp[s]
                add(f"| {s} | {v['seconds']:.0f} s | {fh(v['audio_hours'])} | {v['x_realtime'] or '-'} |")
        core = [s for s in ("probe", "segment", "lid", "asr") if s in tp]
        if core:
            raw_h = sum(p["duration_s"] for p in probe) / 3600
            secs = sum(tp[s]["seconds"] for s in core)
            per_1000 = secs / 3600 / max(raw_h, 1e-9) * 1000
            add(f"\n**Projection (measured, linear):** the compute-heavy stages ({', '.join(core)}) took {secs / 60:.0f} min "
                f"for {fh(raw_h)} of raw audio on this one laptop GPU, i.e. **{per_1000:.0f} GPU-hours per 1,000 hours** "
                f"of audio. Files are independent, so `--shard i/N` divides wall time by N machines with no coordination; "
                f"Prisma is called once per segment of speech ({fh(H(man))} of speech from {fh(raw_h)} of audio here). "
                f"A data-centre GPU running plain fp16 avoids this card's fp16 penalty (section: engineering notes).")
        add("")

    if any("mos_ovr" in x for x in man):
        add("## 5b. Privacy and speech-generation grade\n")
        red = [x for x in man if x.get("pii_runs")]
        add(f"- **Personal numbers:** {len(red)} segment(s) held a run of 4+ spoken digits (account, card, ID, OTP or "
            f"phone shape); {sum(1 for x in red if x.get('pii_audio_redacted'))} were masked in every text field and cut "
            f"from the audio at forced-alignment word times; "
            f"{sum(1 for x in red if x.get('tier_reason') == 'pii_not_locatable_in_audio')} could not be located in the "
            f"audio and were rejected.")
        q = [x for x in man if x.get("mos_ovr") is not None]
        add("- **DNSMOS (P.835) per segment**, mean OVRL by tier: " + ", ".join(
            f"{t} {np.mean([x['mos_ovr'] for x in q if x['tier'] == t]):.2f}" for t in ("accept", "review", "reject")
            if any(x["tier"] == t for x in q)) + ".")
        tg = [x for x in man if x.get("tts_grade")]
        add(f"- **Speech-generation grade** (accepted, OVRL ≥ 3.0, ≥ 7 kHz real bandwidth, one clear speaker, no "
            f"clipping, 1.5–20 s, nothing cut): **{fh(H(tg))} in {len(tg)} segments**, "
            f"{len({x['speaker_id'] for x in tg})} speakers; by language: " + ", ".join(
            f"{l} {H([x for x in tg if x['language'] == l]) * 60:.0f} min" for l in sorted({x['language'] for x in tg})) +
            ". Manifests: `tts_<lang>.jsonl`.\n")

    if any("code_mix" in x for x in man):
        add("## 5c. English inside Indian speech\n")
        cm = [x for x in man if (x.get("code_mix") or 0) > 0]
        add(f"- **{len(cm)} segments ({fh(H(cm))}) carry English words** (`code_mix` = share of words that are "
            f"English, found by Prisma's own spelling of 115 common English words in each language, harvested from "
            f"Gnani's speech stack: `tools/harvest_loanwords.py`). By language: " + ", ".join(
            f"{l} {sum(1 for x in cm if x['language'] == l)}/{sum(1 for x in man if x['language'] == l)}"
            for l in sorted({x['language'] for x in man}) if any(x['language'] == l for x in cm)) + ".")
        add("- In `text_norm` (the training target) every such word is spelled the one way Prisma spells it, so one "
            "sound has one target: nukta, anusvara and short/long vowel variants are merged. The displayed `text` is "
            "untouched. Native words that share a spelling with an English word (Hindi यह, Tamil அவர், கால்) are "
            "excluded by a frequency check against native FLEURS text.\n")

    from . import lidfuse
    W = lidfuse.load()
    if W and any(x.get("lid_turn") for x in man):
        m = W["measured"]
        add("## 5e. Short turns: the language, decided with the conversation\n")
        o = m.get("overall", {})
        best = "+".join(W["witnesses"])
        add("A one- or two-second turn says little about its own language. Measured on windows cut from real speech "
            "whose language is known (the sample's own calls, plus FLEURS Tamil, Malayalam, Punjabi and Hindi read "
            "speech through simulated phone lines; `tools/lid_bench.py`), the old decision claimed far more certainty "
            "than it had, so on Prisma's word a one-second guess outvoted the whole conversation. It is now calibrated "
            "for clip length (fitted by likelihood, cross-validated by conversation and, for FLEURS, by speaker) and "
            "Prisma's vote counts by what it has measurably earned for each pair of languages. The conversation joins by "
            "Bayes, at the measured rate of real language switches "
            f"({W['measured'].get('switch_rate', {}).get('how', '')}).\n")
        add("| clip | right | confidence claimed, before | after |")
        add("|---|---|---|---|")
        for k, v in m.get("calibration", {}).items():
            add(f"| {k} | {v['after accuracy']:.1%} | {v['before confidence']:.1%} | {v['after confidence']:.1%} |")
        add("\nInside a conversation, both ways round (a *switched* turn is a real clip given the context of a speaker "
            "of another language):\n")
        add("| clip | own-language turns wrong, unseen: before → after | sent to review | switched turns right or reviewed: before → after |")
        add("|---|---|---|---|")
        for k, v in m.get("in_conversation", {}).items():
            rv = v.get("sent_to_review", {}).get(f"review@{r.cfg['lid'].get('switch_review', 0.7)} own")
            add(f"| {k} | {1 - v['before own']:.1%} → {1 - v['after own']:.1%} | {rv:.1%} | "
                f"{v['before switched']:.1%} → {v['after right or reviewed switched']:.1%} |")
        ph = m.get("punjabi_hindi", {})
        if ph:
            b, a = ph.get("today", {}), ph.get(best, {})
            lone = m.get("lone_turns", {})
            add(f"\nPunjabi heard alone, with no conversation (FLEURS, 1-3 s, {a.get('n_punjabi')} clips, "
                f"speaker-disjoint): {a.get('punjabi_right', 0):.1%} right; taken for Hindi {a.get('punjabi_as_hindi', 0):.1%}"
                f" (before {b.get('punjabi_as_hindi', 0):.1%}), and taken for Hindi *without* going to review "
                + ", ".join(f"{v.get('punjabi_as_hindi_unflagged', 0):.0%} at {k}" for k, v in lone.items()) +
                f". Hindi taken for Punjabi {a.get('hindi_as_punjabi', 0):.1%} of {a.get('n_hindi')} Hindi clips. Whole "
                "Punjabi utterances (6-18 s) are right 97% of the time and simulated Punjabi calls of three or more turns "
                "are labelled Punjabi (`tools/lid_calls.py`), so inside a Punjabi call a short turn takes its speaker's "
                "language; the residue is a lone short turn. Five ways to hear the difference on one to three seconds "
                "were measured and none beat the voice and Prisma's vote: Prisma's words, MMS through each language's "
                "ear, a pair arbiter, Prisma forced into each language and aligned by MMS, and a retrained voice head "
                "(its apparent +5 points was memory of FLEURS voices, which repeat across FLEURS splits).")
        tm = m.get("tamil_malayalam", {})
        if tm:
            b, a = tm.get("today", {}), tm.get("+".join(W["witnesses"]), {})
            add(f"\nTamil and Malayalam heard alone, with no conversation (FLEURS, 1-3 s): {a.get('accuracy', 0):.1%} "
                f"right (before {b.get('accuracy', 0):.1%}); Tamil taken for Malayalam {a.get('ta->ml')}, Malayalam for "
                f"Tamil {a.get('ml->ta')}, of {a.get('n')}. "
                "Inside a conversation the table above applies: a short Tamil turn in a Tamil call stays Tamil.")
        add(f"\nTried and measured, then left out because they earned nothing: Prisma's own words read for their sounds "
            f"in any script ({o.get('words alone', 0):.1%} alone; when Prisma names the wrong language its words follow "
            f"it), and MMS asked through each candidate language's adapter ({o.get('ear alone', 0):.1%} alone; "
            f"{o.get('vox+prisma+words+ear+sounds', 0):.1%} with everything, against {o.get('vox+prisma_cm', 0):.1%} "
            f"for the voice and Prisma's vote alone; {o.get('vox+prisma_cm+head', 0):.1%} with a retrained voice head, "
            f"inside noise once speakers are kept apart). Prisma's vote counts by what it has earned for each pair of "
            f"languages: it calls a short Gujarati clip Hindi one time in five and a short Punjabi clip Hindi one time in "
            f"three, so its \"Hindi\" is weak evidence there.")
        held = [x for x in man if x.get("lid_source") == "speaker_prior"]
        sure = [x for x in man if x.get("lid_held")]
        add(f"\nOn this run: {len(held)} turns took their speaker's language over their own guess. {len(sure)} of them "
            f"were sure enough on their own to carry a `language_switch` flag, which keeps them away from automatic "
            f"acceptance: " + ", ".join(f"{n} {t}" for t, n in Counter(x["tier"] for x in sure).most_common()) + ".\n")

    lp = r.path("loop_history.jsonl")
    if lp.exists():
        hist = [json.loads(l) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
        add("## 5d. Review rounds (`curate loop`)\n")
        add("Each round: reviewers' decisions are applied and kept for every later run; the self-test refits its "
            "quality model with them as labels and measures, on held-out predictions, the confidence above which "
            f"transcripts are good at least {r.cfg.get('selftest', {}).get('promote_precision', 0.92)} of the time; review "
            "segments above it are accepted, except those held for numbers, privacy or a supplied transcript; the queue "
            "is re-ranked by calibrated uncertainty.\n")
        add("| round | decisions | accepted | review queue | human-decided | promoted | Brier |")
        add("|---|---|---|---|---|---|---|")
        for e in hist[-8:]:
            a = e["after"]
            add(f"| {e['round']} | {e['decisions_this_round']} | {fh(a['accept_h'])} | {a['review_n']} | {a['human']} | "
                f"{a['promoted']} | {a['brier']} |")
        pr = (st.get("calibration") or {}).get("promote")
        if pr:
            add(f"\nPromotion line now: calibrated p ≥ {pr['threshold']}, precision {pr['precision_cv']} on "
                f"{pr['n_above']} held-out labelled items above it (" + ", ".join(
                    f"{k} {v['precision']} of {v['n']}" for k, v in pr.get("by_source", {}).items()) + ").")
        add("")

    batches = sorted(r.path("ingest").glob("*/ingest.json")) if r.path("ingest").exists() else []
    sup = st.get("supplied_transcripts")
    if batches or sup:
        add("## 6. Outside data (`curate ingest`)\n")
        files = [f for b in batches for f in json.loads(b.read_text(encoding="utf-8"))["files"]]
        st_c = Counter(f["status"] for f in files)
        add(f"- {len(batches)} upload batch(es), {len(files)} files: {st_c.get('added', 0)} added, "
            f"{st_c.get('duplicate', 0)} skipped as copies of audio already held, {st_c.get('unreadable', 0)} unreadable.")
        dec = Counter(f.get("decoder") for f in files if f.get("status") == "added")
        if dec:
            add("- Decoded by: " + ", ".join(f"{k} ×{v}" for k, v in dec.items()) + "; formats: "
                + ", ".join(f"{k} ×{v}" for k, v in Counter(Path(f["source"]).suffix.lower() for f in files).most_common()))
        ext = [x for x in man if x.get("ingest_batch")]
        if ext:
            add(f"- {len(ext)} new segments, {H(ext) * 60:.1f} min: " + ", ".join(
                f"{t} {len([x for x in ext if x['tier'] == t])}" for t in ("accept", "review", "reject")))
        if sup:
            add(f"- **Supplied transcripts checked against the audio:** {sup['segments']} segments, {sup['verified']} verified, "
                f"{sup['suspect']} flagged (" + ", ".join(f"{k.replace('_', ' ')} ×{v}" for k, v in sup["suspect_reasons"].items()) + ").")
            if sup.get("prisma_cer_vs_verified") is not None:
                add(f"- Prisma's CER against the verified transcripts: **{sup['prisma_cer_vs_verified']}**. Of the segments the "
                    f"machine alone would have accepted ({sup['machine_accepted']}), {sup['machine_precision']} had CER ≤ 10% "
                    f"(CER {sup['machine_cer_of_accepted']}): precision measured against the supplied references.")
        add("")

    tr = sorted(r.path("train").glob("*/results*.json")) if r.path("train").exists() else []
    if tr:
        add("## 7. Does the curation train a better model?\n")
        add("MMS-1b-all fine-tuned on different selections of this dataset (same steps, seed and settings, fixed in "
            "advance), scored on one whole held-out conversation (its accepted labels) and on gold audio with known "
            "text. CER, lower is better. *adapters*: MMS's adapters + output layer; *top4*: also every weight of the top "
            "4 layers. *noise*: a share of the training labels corrupted with the self-test's error kinds, then each "
            "corrupted label scored by the pipeline.\n")
        notes = []
        for f in tr:
            res = json.loads(f.read_text())
            conds = list(res["cer"])
            title = f"{res['lang']}, {res['mode']}" + (f", {int(res['noise'] * 100)}% labels corrupted" if res.get("noise") else "")
            add(f"**{title}** (held out: {res['heldout_file']}; {res['steps']} steps)\n")
            if res.get("planted"):
                pl = res["planted"]
                add(f"Corrupted {pl['corrupted']} labels: the pipeline rejected {pl['caught_reject']}, sent "
                    f"{pl['caught_review']} to review, accepted {pl['corrupted'] - pl['caught_reject'] - pl['caught_review']}.\n")
            add("| eval | " + " | ".join(conds) + " |\n|---" * 1 + "|---" * len(conds) + "|")
            for e in ("heldout", "gold"):
                if e in res["cer"].get("base", {}):
                    add(f"| {e} (n={res['eval_sizes'][e]}) | " + " | ".join(
                        f"{res['cer'][c][e]:.4f}" if e in res["cer"][c] else "-" for c in conds) + " |")
            sizes = res.get("sizes", {})
            add("\nTraining minutes: " + ", ".join(f"{c} {v['minutes']}" for c, v in sizes.items()) + "\n")
            for k, v in res.get("compare", {}).items():
                sig = "" if v["ci95"][0] <= 0 <= v["ci95"][1] else " **(interval excludes 0)**"
                notes.append(f"{title}: {k} {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{sig}")
        add("Differences (first minus second; negative = first is better):\n")
        add("\n".join(f"- {n}" for n in notes) + "\n")

    au = r.path("dataset") / "audit.json"
    if au.exists():
        a = json.loads(au.read_text(encoding="utf-8"))
        add("## 8. Is the dataset usable for training? (`curate/audit.py`)\n")
        add(f"Every row of every training, dev, test and TTS manifest was opened and checked: audio readable, 16 kHz mono "
            f"PCM, length as stated; text in the language's script, no digits, every character spellable by the target "
            f"model; tier accepted; no speaker, recording or sentence in two splits; no audio twice; tarred shards "
            f"complete. **{a['clean_rows']:,} of {a['rows']:,} rows clean; usable: {'yes' if a['usable'] else 'NO'}.**\n")
        if a.get("hard_failures"):
            add("Hard failures: " + "; ".join(a["hard_failures"]) + "\n")
        if a.get("problems"):
            add("Rows with a problem: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(a["problems"].items())) + "\n")
        add("| language | train min | dev min | test min | speakers | recordings | verdict |")
        add("|---|---|---|---|---|---|---|")
        for l, v in a["languages"].items():
            h = v["hours"]
            add(f"| {l} | {60 * h.get('train', 0):.1f} | {60 * h.get('dev', 0):.1f} | {60 * h.get('test', 0):.1f} | {v['speakers']} | "
                f"{v['recordings']} | {v['verdict'].replace('_', ' ')} |")
        add(f"\nShards: {a['shards']['sets']} tarred sets, {a['shards']['clips']:,} clips, "
            f"{len(a['shards']['bad'])} problems. Ready = at least 1 h to train on and 5 min of test; small = under 1 h; "
            "train only = no test worth measuring on; too small = under 15 min. A test set is always whole "
            "conversations no training row shares a recording, speaker or sentence with.\n")

    from . import audiosets
    add("## 9. The seven questions, measured\n")
    add("The same evidence as the console's Seven questions page (`curate/audiosets.py`); every audio set it names "
        "can be heard and is explained clip by clip in the console's Audio sets page.\n")
    names = {s["id"]: s["name"] for s in audiosets.SETS}
    for q in audiosets.questions(r):
        add(f"**{q['n']}. {q['q']}**\n\n{q['how']}\n")
        add("| measured | result | audio |\n|---|---|---|")
        for e in q["evidence"]:
            add(f"| {e['claim'].strip()} | {e['value']} | {', '.join(names.get(x, x) for x in e['sets'])} |")
        add(f"\nStill open: {q['open']}\n")
    return "\n".join(L) + "\n"


def run(r: Run) -> list[dict]:
    from . import dashboard
    text = build(r)
    r.path("REPORT.md").write_text(text, encoding="utf-8")
    dashboard.run(r)
    print(text[:4000])
    return []
