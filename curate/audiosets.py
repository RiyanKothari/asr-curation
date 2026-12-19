"""Every audio set the pipeline curates or is tested on, explained, and every clip in it reviewable.

For each set: what it is, where the audio came from, what it is used to measure, how it was built (the command), what
it cannot tell you, and its headline result computed from the files. For each clip: the truth (when there is one),
what each model said, whether the pipeline got it right, and one plain sentence saying why. The console's Audio sets
page reads this; audio is served only from the folders listed here.

Nothing here leaves the machine: the sample calls and their transcripts are confidential.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .common import ROOT, Run

LANG = {"hi": "Hindi", "mr": "Marathi", "gu": "Gujarati", "bn": "Bengali", "pa": "Punjabi", "kn": "Kannada", "ta": "Tamil",
        "te": "Telugu", "ml": "Malayalam", "en": "English", "or": "Odia", "ur": "Urdu", None: "none"}
BENCH = ROOT / "runs" / "lidbench"
SAFE_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,80}$")


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def _n(name):
    return LANG.get(name, name)


def _secs(kv):
    return float(kv[0].split()[-1].rstrip("s"))


def _pct(x):
    return f"{100 * x:.1f}%"


# ── sets ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _calls(r: Run) -> dict:
    rows = _jsonl(r.path("dataset") / "manifest.jsonl") or _jsonl(r.path("04_scored.jsonl"))   # the shipped tiers
    tiers = Counter(x["tier"] for x in rows)
    clips = []
    for x in rows:
        why = (f"Heard as {_n(x['language'])} ({_pct(x.get('language_conf') or 0)} sure"
               + (", taken from the speaker's other turns" if x.get("lid_source") == "speaker_prior" else "") + "). "
               f"Tier {x['tier']}: {x.get('tier_reason', '').replace('_', ' ')}.")
        clips.append({"id": x["segment_id"], "language": x["language"], "duration_s": x["duration_s"], "verdict": x["tier"],
                      "truth": None, "said": x["language"], "why": why, "_audio": ("segment", x["segment_id"])})
    return {"summary": f"{len(rows):,} segments from {len({x['file_id'] for x in rows})} recordings, "
                       f"{sum(x['duration_s'] for x in rows) / 3600:.2f} h: accept {tiers['accept']:,}, review "
                       f"{tiers['review']:,}, reject {tiers['reject']:,}.", "clips": clips}


def _known_answer(r: Run) -> dict:
    rows = _jsonl(r.path("05_known_answer.jsonl"))
    clips = []
    for x in rows:
        ok_lid = x["lid"] == x["true_lang"]
        good = bool(x.get("label_good"))                     # the self-test's own rule: true CER <= 10%
        verdict = "right" if ok_lid and (x["tier"] != "accept" or good) else "wrong"
        why = (f"Timbre spoke a known {_n(x['true_lang'])} sentence; the phone-line simulator applied '{x['profile']}'. "
               f"Language: {_n(x['lid'])} ({'right' if ok_lid else 'wrong'}; VoxLingua {_n(x.get('lid_voxlingua'))}, "
               f"Prisma {_n(x.get('lid_prisma_auto'))}). Transcript error against the truth: CER {x.get('true_cer', 0):.2f}. "
               f"Tier {x['tier']}" + (" with a good transcript." if x["tier"] == "accept" and good else
                                      " although the transcript is wrong." if x["tier"] == "accept" else
                                      f" ({x.get('reason', '').replace('_', ' ')})."))
        clips.append({"id": x["segment_id"], "language": x["true_lang"], "duration_s": None, "verdict": verdict,
                      "truth": f"{_n(x['true_lang'])}: {x['truth']}", "said": x["lid"], "why": why,
                      "_audio": ("file", r.path("known_answer") / f"{x['segment_id']}.wav")})
    acc = [x for x in rows if x["tier"] == "accept"]
    return {"summary": f"{len(rows)} clips: language right {_pct(sum(x['lid'] == x['true_lang'] for x in rows) / max(len(rows), 1))}; "
                       f"{len(acc)} accepted, {_pct(sum(bool(x.get('label_good')) for x in acc) / max(len(acc), 1))} of "
                       "them with a transcript within 10% CER of the truth.", "clips": clips}


def _canaries(r: Run) -> dict:
    rows = _jsonl(r.path("05_canaries.jsonl"))
    clips = [{"id": f"{x['segment_id']}~{x['kind']}", "language": x["language"], "duration_s": None,
              "verdict": "right" if x["caught"] else "wrong", "truth": f"planted error: {x['kind'].replace('_', ' ')}",
              "said": x["tier"],
              "why": (f"A real accepted segment whose transcript was deliberately damaged ({x['kind'].replace('_', ' ')}). "
                      f"Every signal was recomputed on the damaged text: tier {x['tier']} "
                      f"({x.get('reason', '').replace('_', ' ')}), so it was {'caught' if x['caught'] else 'MISSED'}."),
              "_audio": ("segment", x["segment_id"])} for x in rows]
    kinds = Counter((x["kind"], x["caught"]) for x in rows)
    by = {k for k, _ in kinds}
    return {"summary": f"{len(rows)} planted errors, {sum(x['caught'] for x in rows)} caught: " + ", ".join(
        f"{k.replace('_', ' ')} {kinds[(k, True)]}/{kinds[(k, True)] + kinds[(k, False)]}" for k in sorted(by)) + ".",
            "clips": clips}


def _fleurs_matches(r: Run) -> dict:
    rows = [x for x in _jsonl(r.path("04_scored.jsonl")) if x.get("benchmark_match")]
    clips = []
    for x in rows:
        m = x["benchmark_match"]
        c = m.get("prisma_cer_vs_reference")
        clips.append({"id": x["segment_id"], "language": x["language"], "duration_s": x["duration_s"],
                      "verdict": x["tier"], "truth": f"FLEURS {m.get('set', '')} reference: {m.get('reference', '')}",
                      "said": x["tier"],
                      "why": (f"Someone in the sample read a FLEURS {m.get('set', '')} sentence. It is kept out of training "
                              f"(a public test sentence) and gives a human reference: Prisma's error against it "
                              f"{'' if c is None else f'CER {c:.2f}'}; tier {x['tier']}."),
                      "_audio": ("segment", x["segment_id"])})
    return {"summary": f"{len(rows)} sample segments are FLEURS test or dev sentences: taken out of training, used as "
                       "real-speech gold.", "clips": clips}


def _lid_windows(r: Run, name: str) -> dict:
    rows = _jsonl(BENCH / name)
    pred = json.loads((BENCH / f"{Path(name).stem}.predictions.json").read_text(encoding="utf-8")) \
        if (BENCH / f"{Path(name).stem}.predictions.json").exists() else {}
    spk = json.loads((BENCH / "fleurs_speakers.json").read_text(encoding="utf-8")) if (BENCH / "fleurs_speakers.json").exists() else {}
    clips, right = [], []
    for x in rows:
        p = pred.get(x["id"], {})
        said = p.get("language")
        ok = None if said is None else said == x["true_lang"]
        right.append(ok)
        vox = max(zip(x["vox_logp"], ["hi", "kn", "gu", "bn", "ta", "te", "ml", "mr", "pa", "en"]))[1]
        src = (f"cut from a {x['dur']:g} s stretch of a long call segment ({x['parent']}) whose language is near-certain"
               if x["source"] == "call" else
               f"FLEURS read speech, speaker {spk.get(x['file_id'][7:], '?')}, through the '{x.get('profile')}' phone line")
        why = (f"{_n(x['true_lang'])}, {src}. VoxLingua heard {_n(vox)}; Prisma said {_n(x.get('prisma_code'))}"
               + (f"; the fused decision, from weights that never saw this {'call' if x['source'] == 'call' else 'voice'}, "
                  f"is {_n(said)} at {_pct(p.get('conf', 0))} ({'right' if ok else 'wrong'}"
                  + ("" if ok or p.get("conf", 1) >= 0.6 else ", and sent to review") + ")." if said else "."))
        clips.append({"id": x["id"], "language": x["true_lang"], "duration_s": x["dur"],
                      "verdict": "n/a" if ok is None else "right" if ok else "wrong",
                      "truth": _n(x["true_lang"]), "said": said, "why": why, "_audio": ("file", BENCH / "windows" / f"{x['id']}.wav")})
    scored = [o for o in right if o is not None]
    src = Counter((x["source"], x["true_lang"]) for x in rows)
    return {"summary": f"{len(rows):,} windows of 1-3 s (" + ", ".join(f"{s} {_n(l)} {n}" for (s, l), n in sorted(src.items()))
                       + ")" + (f"; fused decision right on {_pct(sum(scored) / len(scored))}" if scored else "") + ".",
            "clips": clips}


def _utterances(r: Run) -> dict:
    rows = _jsonl(BENCH / "utterances.jsonl")
    clips = [{"id": x["stem"], "language": x["true_lang"], "duration_s": round(x["dur"], 1),
              "verdict": "right" if x.get("prisma_code") == x["true_lang"] else "wrong", "truth": _n(x["true_lang"]),
              "said": x.get("prisma_code"),
              "why": (f"A whole FLEURS {_n(x['true_lang'])} sentence (speaker {x['speaker']}) through the '{x['profile']}' "
                      f"phone line: a long turn, as a call's longer turns are. Prisma said {_n(x.get('prisma_code'))}. "
                      "The audio here is the clean original, before the phone line."),
              "_audio": ("file", ROOT / "data" / "fleurs" / "audio" / f"{x['true_lang']}_in" / "dev" / f"{x['stem']}.wav")}
             for x in rows]
    return {"summary": f"{len(rows)} whole utterances, 6-18 s. Prisma right on "
                       + ", ".join(f"{_n(l)} {_pct(sum(c['verdict'] == 'right' for c in clips if c['language'] == l) / n)}"
                                   for l, n in sorted(Counter(c["language"] for c in clips).items())) + ".", "clips": clips}


def _seg_bench(r: Run) -> dict:
    res = _read(ROOT / "runs" / "segbench" / "results.json")
    clips = []
    for x in res.get("calls", []):
        for route in ("mono", "stereo"):
            der = x.get(f"{route}_der", 1)
            clips.append({"id": f"{x['call']}_{route}", "language": x["lang"], "duration_s": round(x["minutes"] * 60),
                          "verdict": "right" if der <= 0.10 else "wrong", "truth": f"{x['turns']} turns by 2 voices",
                          "said": f"{x.get(f'{route}_speakers_found')} voices",
                          "why": (f"{x['turns']} known turns in {_n(x['lang'])}, '{x['profile']}' line, {route}. Segmenter: "
                                  f"{x.get(f'{route}_utterances')} utterances, {x.get(f'{route}_speakers_found')} voices; DER "
                                  f"{_pct(der)} (missed {_pct(x.get(f'{route}_miss', 0))}, false {_pct(x.get(f'{route}_false_alarm', 0))}, "
                                  f"wrong speaker {_pct(x.get(f'{route}_confusion', 0))}); purity {_pct(x.get(f'{route}_purity', 0))}; "
                                  f"coverage {_pct(x.get(f'{route}_coverage', 0))}. Counted right at DER 10% or less."),
                          "_audio": ("file", ROOT / "runs" / "segbench" / "calls" / f"{x['call']}_{route}.wav")})
    sm = res.get("summary", {})
    return {"summary": (f"{len(res.get('calls', []))} calls; DER mono {_pct(sm['mono']['der'])}, stereo "
                        f"{_pct(sm['stereo']['der'])}; purity mono {_pct(sm['mono']['purity'])}.") if sm else "not run yet",
            "clips": clips}


def _demo(r: Run, folder: str, truth: str, what: str) -> dict:
    rows = json.loads((ROOT / "runs" / truth).read_text(encoding="utf-8")) if (ROOT / "runs" / truth).exists() else []
    clips = [{"id": x["file"], "language": x.get("lang"), "duration_s": None, "verdict": "n/a",
              "truth": x.get("spoken", ""), "said": None,
              "why": what + (f" Case: {x.get('case') or x.get('kind')}." if x.get("case") or x.get("kind") else ""),
              "_audio": ("file", ROOT / "runs" / folder / x["file"])} for x in rows]
    return {"summary": f"{len(rows)} synthetic recordings with a written truth.", "clips": clips}


SETS = [
    {"id": "calls", "name": "The sample calls", "kind": "curated",
     "what": "The 82 conversational recordings this pipeline was given, segmented into single-speaker turns. This is "
             "the data being curated, not a test: no transcript or language is known in advance.",
     "source": "SharePoint folder supplied for the assignment (read-only, confidential).",
     "measures": "Nothing by itself. Every other set exists to say how far the labels made from it can be trusted.",
     "built": "python -m curate.cli run", "limits": "No truth. Its tiers are the pipeline's own judgement.", "load": _calls},
    {"id": "known_answer", "name": "Known-answer clips", "kind": "test",
     "what": "Accepted sentences from the sample, spoken again by Gnani's Timbre voice and passed through five simulated "
             "phone lines (clean, landline, fan room, street, market). The words and language are known exactly.",
     "source": "Timbre (Gnani TTS) + Diapason's phone-line simulator; frozen so every version takes the same exam.",
     "measures": "Language-ID accuracy and the precision of the accept tier (accepted clips whose transcript is within "
                 "10% CER of the truth), blind.",
     "built": "python -m curate.cli run --from selftest --to selftest",
     "limits": "One synthetic voice. Prisma itself hears its Punjabi as Hindi, so Punjabi results here say more about "
               "the voice than the pipeline (docs/V2.md section 12).", "load": _known_answer},
    {"id": "canaries", "name": "Planted transcript errors", "kind": "test",
     "what": "Real accepted segments whose transcripts were deliberately damaged in eight ways: truncated, middle "
             "dropped, words swapped, a hallucinated tail, a repetition loop, a changed number, a label from another "
             "segment, and the wrong language.",
     "source": "The sample's own segments; the damage is generated, the audio is real.",
     "measures": "Whether the checks catch incorrect, incomplete and hallucinated transcripts (question 5): caught means "
                 "not accepted.", "built": "python -m curate.cli run --from selftest --to selftest",
     "limits": "The damage is typical, not adversarial; errors a real model makes may be subtler.", "load": _canaries},
    {"id": "fleurs_matches", "name": "FLEURS sentences found in the sample", "kind": "test",
     "what": "Sample segments whose transcript matches a FLEURS dev or test sentence: people in the sample read public "
             "benchmark sentences.", "source": "The sample, matched against FLEURS text (curate/bench.py).",
     "measures": "Benchmark leakage (they are kept out of training) and, with FLEURS's human transcript, Prisma's true "
                 "error rate on real speakers.", "built": "python -m curate.cli run --from bench --to bench",
     "limits": "Matching uses Prisma's text, so a clip Prisma got badly wrong can fail to match: the set leans easy.",
     "load": _fleurs_matches},
    {"id": "lid_benchmark", "name": "Short-clip language benchmark", "kind": "benchmark",
     "what": "1-3 s windows of real speech whose language is known: cut from the sample's near-certain long call "
             "segments, and from FLEURS read speech in Tamil, Malayalam, Punjabi, Hindi, Telugu and Marathi through the "
             "phone-line simulator.", "source": "The sample + FLEURS dev (Google, CC-BY-4.0).",
     "measures": "Short-turn language ID: accuracy, calibration, confusions per pair; cross-validated so no window is "
                 "scored by weights that saw its conversation or its voice.",
     "built": "python tools/lid_bench.py --build --add pa,hi,te,mr --mms --eval",
     "limits": "FLEURS is read speech through a simulated line; few FLEURS voices (Punjabi ~5, Malayalam ~3).",
     "load": lambda r: _lid_windows(r, "windows.jsonl")},
    {"id": "lid_fresh", "name": "Fresh call windows (confirmatory test)", "kind": "benchmark",
     "what": "2,000 windows from 500 call segments the benchmark never used, built after the rule for the test was "
             "committed.", "source": "The sample.",
     "measures": "Whether a gain found on the benchmark replicates (docs/V2.md section 13).",
     "built": "python tools/lid_bench.py --fresh 100 --confirm-gate",
     "limits": "Only 19 conversations had unused long segments.", "load": lambda r: _lid_windows(r, "fresh_windows.jsonl")},
    {"id": "utterances", "name": "Whole FLEURS utterances", "kind": "benchmark",
     "what": "Complete FLEURS sentences (6-18 s) in Punjabi, Hindi, Tamil and Malayalam through the phone line: the "
             "long turns of a call.", "source": "FLEURS dev.",
     "measures": "Whether a call's long turns get the right language, which decides its short turns.",
     "built": "python tools/lid_calls.py --build", "limits": "Read speech; the audio shown is before the phone line.",
     "load": _utterances},
    {"id": "pii_demo", "name": "Personal-number recordings", "kind": "test",
     "what": "Synthetic calls in which a speaker says an account number or an amount.",
     "source": "Timbre, generated by tools/make_pii_demo.py.",
     "measures": "Whether personal numbers are removed from text and silenced in audio, and amounts left alone.",
     "built": "python tools/make_pii_demo.py", "limits": "Synthetic voice, one sentence each.",
     "load": lambda r: _demo(r, "pii_demo", "pii_demo_truth.json",
                             "A spoken personal number (or a money amount, which must be kept) to test redaction.")},
    {"id": "upload_demo", "name": "Outside-data uploads", "kind": "test",
     "what": "Recordings in mixed formats with supplied transcripts, some deliberately wrong, as a customer would upload.",
     "source": "Timbre, generated by tools/make_upload_demo.py.",
     "measures": "Ingestion of odd formats, duplicate detection, and catching wrong supplied transcripts.",
     "built": "python tools/make_upload_demo.py", "limits": "Synthetic.",
     "load": lambda r: _demo(r, "upload_demo", "upload_demo_truth.json",
                             "An uploaded recording with a supplied transcript, right or deliberately wrong.")},
    {"id": "seg_bench", "name": "Two-speaker calls with known turns", "kind": "benchmark",
     "what": "Synthetic calls: two different FLEURS voices take turns (full sentences and 1-3 s replies), with pauses "
             "and some overlapping speech, through a phone line; as one mixed channel and as one channel per voice.",
     "source": "FLEURS dev and test (voices told apart by tools/fleurs_speakers.py).",
     "measures": "Segmentation (question 1): diarization error rate, speaker purity, speech coverage, turn changes and "
                 "overlaps found, the number of voices found.", "built": "python tools/seg_bench.py --calls 24",
     "limits": "Read speech taking turns is tidier than a real call: no laughter, interruptions mid-word or crosstalk "
               "from a speakerphone.", "load": _seg_bench},
    {"id": "head_pool", "name": "Retired: retrained-head training pool", "kind": "retired",
     "what": "15,223 windows (the sample's long turns + FLEURS test split) used to retrain VoxLingua's last layer.",
     "source": "The sample + FLEURS test.", "measures": "Nothing now: the head was dropped.",
     "built": "python tools/lid_bench.py --embed --pool",
     "limits": "Its apparent +5 points was memory of FLEURS voices, which repeat across FLEURS splits. Kept so the "
               "negative result can be reproduced. No audio is stored, only embeddings.", "load": None},
]


def index(r: Run) -> list[dict]:
    out = []
    for s in SETS:
        d = {k: v for k, v in s.items() if k != "load"}
        try:
            got = s["load"](r) if s["load"] else {"summary": "", "clips": []}
            d["summary"], d["n"] = got["summary"], len(got["clips"])
            d["verdicts"] = dict(Counter(c["verdict"] for c in got["clips"]))
        except Exception as e:                    # a set whose files are absent on this machine
            d["summary"], d["n"], d["verdicts"] = f"not available here ({type(e).__name__})", 0, {}
        out.append(d)
    return out


def clips(r: Run, set_id: str, verdict: str | None = None, lang: str | None = None, offset: int = 0, limit: int = 100) -> dict:
    s = next((x for x in SETS if x["id"] == set_id), None)
    if not s or not s["load"]:
        return {"set": set_id, "clips": [], "total": 0}
    got = s["load"](r)["clips"]
    got = [c for c in got if (not verdict or c["verdict"] == verdict) and (not lang or c["language"] == lang)]
    return {"set": set_id, "total": len(got),
            "clips": [{k: v for k, v in c.items() if not k.startswith("_")} for c in got[offset: offset + limit]]}


def clip_audio(r: Run, set_id: str, clip_id: str):
    """('segment', id) for the console's own segment audio, or a file path; only clips listed in a set are served."""
    if not SAFE_ID.match(clip_id.replace("~", "_")):
        return None
    s = next((x for x in SETS if x["id"] == set_id), None)
    if not s or not s["load"]:
        return None
    c = next((c for c in s["load"](r)["clips"] if c["id"] == clip_id), None)
    if not c:
        return None
    kind, ref = c["_audio"]
    return ("segment", ref) if kind == "segment" else (Path(ref) if Path(ref).exists() else None)


# ── the seven questions ──────────────────────────────────────────────────────────────────────────────────────────
def questions(r: Run) -> list[dict]:
    """Each assignment question: how the pipeline answers it, the measurements behind that (read from this run's
    files, never typed in), the audio sets that hold the evidence, and what is still open."""
    st = _read(r.path("05_selftest.json"))
    ka, can, cal = st.get("known_answer", {}), st.get("canaries", {}), st.get("calibration", {})
    W = _read(ROOT / "curate" / "lid_weights.json").get("measured", {})
    sb = _read(ROOT / "runs" / "segbench" / "results.json").get("summary", {})
    au = _read(r.path("dataset") / "audit.json")
    rows = _jsonl(r.path("dataset") / "manifest.jsonl") or _jsonl(r.path("04_scored.jsonl"))
    n = max(len(rows), 1)
    dur = [x["duration_s"] for x in rows]
    tiers = Counter(x["tier"] for x in rows)
    reasons = Counter(x.get("tier_reason") for x in rows if x["tier"] != "accept")
    gold = [x["benchmark_match"].get("prisma_cer_vs_reference") for x in rows if x.get("benchmark_match")]
    gold = [g for g in gold if g is not None]
    cal_b = W.get("calibration", {})
    conv = W.get("in_conversation", {})
    lone = W.get("lone_turns", {})
    mono, stereo = sb.get("mono", {}), sb.get("stereo", {})

    def ev(claim, value, sets=()):
        return {"claim": claim, "value": value, "sets": list(sets)}
    q = [
        {"n": 1, "q": "How would you segment long recordings with multiple speakers into suitable utterances?",
         "how": "Each file is measured first (bandwidth, channels, level). Stereo calls split by channel, with crosstalk "
                "marked; mono calls use voice activity (Silero), speaker embeddings (ECAPA) and spectral clustering that counts "
                "the voices from the whole recording (at least two in a conversation) to find who speaks when. "
                "Utterances are cut at pauses, never cross a speaker change, and are kept between 1 and 20 s.",
         "evidence": [
             ev("Diarization error rate, synthetic two-speaker calls with known turns (mono / stereo)",
                f"{_pct(mono.get('der', 0))} / {_pct(stereo.get('der', 0))}" if mono else "not run", ["seg_bench"]),
             ev("Speech in an utterance that belongs to its main speaker (mono / stereo)",
                f"{_pct(mono.get('purity', 0))} / {_pct(stereo.get('purity', 0))}" if mono else "not run", ["seg_bench"]),
             ev("True speech inside some utterance (mono / stereo)",
                f"{_pct(mono.get('coverage', 0))} / {_pct(stereo.get('coverage', 0))}" if mono else "not run", ["seg_bench"]),
             ev("Calls where the right number of voices (2) was found, mono", _pct(mono.get("speakers_right", 0)) if mono else "not run", ["seg_bench"]),
             ev("Overlapping speech flagged, mono / stereo",
                f"{_pct(mono.get('overlaps_flagged', 0))} / {_pct(stereo.get('overlaps_flagged', 0))}" if mono else "not run", ["seg_bench"]),
             ev("Sample utterances between 1 and 20 s", _pct(sum(1 <= d <= 20.5 for d in dur) / n), ["calls"])],
         "open": "The segmentation truth is synthetic (FLEURS voices taking turns); the sample itself has no reference. "
                 "A voice that drifts a lot over a call can still be split in two, and overlapping speech on one channel "
                 "is flagged about one time in ten (docs/V2.md section 18). The sample's segments predate the new "
                 "clustering: re-segmenting it would re-transcribe about 440 segments."},
        {"n": 2, "q": "How would you identify the language of each recording or segment, even for short utterances/turns?",
         "how": "VoxLingua107 hears the voice; Gnani's Prisma names the language it heard; each is weighed by what it has "
                "earned at that clip length and, for Prisma, for that pair of languages. A short turn then joins its "
                "speaker's other turns by Bayes, at the measured rate of real switches. Either way round, a turn labelled "
                "against its conversation goes to a person: overruled but sure of itself, or winning against the rest of "
                "the speaker's turns.",
         "evidence": [
             ev("Short clips heard alone, right / confidence claimed (1 s, 2 s, 3 s)",
                ", ".join(f"{k} {_pct(v['after accuracy'])} / {_pct(v['after confidence'])}" for k, v in cal_b.items() if k in ("1s", "2s", "3s")),
                ["lid_benchmark"]),
             ev("Short call turns in their own conversation left wrong and unseen (1-3 s)",
                ", ".join(f"{k.split()[1]} {_pct(1 - v['after own'])}" for k, v in sorted(conv.items(), key=_secs) if k.startswith("call")), ["lid_benchmark"]),
             ev("Real language switches right or sent to review (call clips 1-3 s)",
                ", ".join(f"{k.split()[1]} {_pct(v['after right or reviewed switched'])}" for k, v in sorted(conv.items(), key=_secs) if k.startswith("call")),
                ["lid_benchmark"]),
             ev("Whole utterances (6-18 s) right, Prisma", _utterances(r)["summary"].split("Prisma right on ")[-1].rstrip("."), ["utterances"]),
             ev("Known-answer clips, language right", _pct(ka.get("lid_accuracy", 0)), ["known_answer"])],
         "open": "Clips heard alone are averaged over every language in the benchmark, Marathi included (Prisma hears "
                 "short Marathi as Hindi more often than as Marathi; section 15 of docs/V2.md). "
                 "A lone short turn with no conversation: Punjabi taken for Hindi "
                 + ", ".join(f"{_pct(v.get('punjabi_as_hindi') or 0)} at {k}" for k, v in lone.items())
                 + "; Gujarati turns cost review (docs/V2.md sections 12-13)."},
        {"n": 3, "q": "How would you generate transcripts for the audio segments?",
         "how": "Prisma transcribes twice: with the decided language code (v2.5) and in auto mode (v3.0). MMS-1b-all, an "
                "independent model with no language model, aligns each transcript to the audio; the one the audio "
                "supports better is kept, and MMS's own reading is a second opinion.",
         "evidence": [
             ev("Known-answer clips: true CER of every transcript produced", f"{ka.get('true_cer_of_all', 0):.3f}", ["known_answer"]),
             ev("Real speakers reading FLEURS sentences: Prisma's CER against the human transcript (median)",
                f"{float(np.median(gold)):.3f} over {len(gold)}" if gold else "none", ["fleurs_matches"]),
             ev("Segments transcribed", f"{len(rows):,}", ["calls"])],
         "open": "No human transcript exists for the sample's own speech beyond the FLEURS matches."},
        {"n": 4, "q": "How would you determine whether an automatically generated transcript is accurate enough for supervised training?",
         "how": "Signals from the audio, not from the text alone: how well MMS can align the exact characters (fit), "
                "speech left unexplained, characters per second, the two Prisma versions and MMS agreeing, number words "
                "heard. A calibrated model turns them into P(usable); tiers follow fixed rules.",
         "evidence": [
             ev("Accepted known-answer clips within 10% CER of the truth (precision)", _pct(ka.get("precision_accept", 0)), ["known_answer"]),
             ev("Good known-answer transcripts that were accepted (recall)", _pct(ka.get("recall_good", 0)), ["known_answer"]),
             ev("True CER: everything produced vs what was accepted",
                f"{ka.get('true_cer_of_all', 0):.3f} vs {ka.get('true_cer_of_accepted', 0):.3f}", ["known_answer"]),
             ev("P(usable) calibration, cross-validated Brier score", f"{cal.get('brier', 0):.4f} on {cal.get('n', 0)} labelled", ["known_answer", "canaries"]),
             ev("Dataset rows that pass the training audit", f"{au.get('clean_rows', 0):,} of {au.get('rows', 0):,}", ["calls"])],
         "open": "Fine-tuning on one hour of Kannada did not show the curation in the error rate (docs/V2.md section 4); "
                 "the filter's value is measured where it acts."},
        {"n": 5, "q": "What techniques would you use to identify incorrect, incomplete, or hallucinated transcripts?",
         "how": "Forced alignment finds words the audio does not contain (hallucination) and speech the text leaves out "
                "(incomplete); repetition and compression catch decoding loops; script checks catch wrong-language and "
                "mixed-alphabet text; number words are checked against the audio one by one.",
         "evidence": [ev("Planted errors caught (not accepted)",
                         f"{can.get('caught', 0)} of {can.get('planted', 0)} ({_pct(can.get('caught', 0) / max(can.get('planted', 1), 1))})", ["canaries"])]
                     + [ev(f"  {k.replace('_', ' ')}", f"{v.get('caught', 0)} of {v.get('planted', 0)}", ["canaries"])
                        for k, v in sorted((can.get("by_kind") or {}).items())],
         "open": "Planted damage is typical, not adversarial; a real model's mistakes can be subtler."},
        {"n": 6, "q": "How would you handle cases where different validation signals disagree?",
         "how": "Each signal raises a named issue with a severity; a fixed precedence turns issues into a tier, so the "
                "reason is always one readable sentence. Disagreement never auto-accepts: it goes to review, ranked by "
                "calibrated uncertainty, and reviewers' decisions are kept and re-applied on every run.",
         "evidence": [ev("Sample tiers", f"accept {tiers['accept']:,}, review {tiers['review']:,}, reject {tiers['reject']:,}", ["calls"]),
                      ev("Most common reasons a segment was not accepted",
                         ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in reasons.most_common(5)), ["calls"]),
                      ev("Calibrated P(usable): predicted vs actually good, top bin",
                         next((f"{_pct(b['mean_p'])} predicted, {_pct(b['actual_good'])} good ({b['n']} items, {b['p_range']})"
                               for b in (cal.get("reliability") or [])[-1:]), "n/a"), ["known_answer", "canaries"])],
         "open": "The review loop has been driven by a script that knows the answers, not yet by people at length."},
        {"n": 7, "q": "What metadata would you retain for each audio segment?",
         "how": "Provenance (source file hash, times, channel, route), audio measurements (bandwidth, SNR, level, "
                "clipping, overlap), language and how it was decided, every transcript and signal, the tier with its "
                "reason, splits and sampling weights, privacy actions, and the code and config that made it.",
         "evidence": [ev("Fields kept per segment", str(len(rows[0]) if rows else 0), ["calls"]),
                      ev("Training manifests audited: usable", "yes" if au.get("usable") else "no", ["calls"]),
                      ev("Per-language verdicts", ", ".join(f"{_n(l)} {v['verdict'].replace('_', ' ')}" for l, v in (au.get("languages") or {}).items()), ["calls"])],
         "open": "Nothing is dropped silently: rejected segments stay in the manifest with their reason."},
    ]
    return q
