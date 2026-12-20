"""The console's data: JSON views over one run's work folder, read fresh on every request (the files are the truth).

Every function takes the Run and returns plain JSON-able data. Nothing here writes, except `decide` (the reviewer's
pending decisions) and `align` (a cache of word times).
"""

from __future__ import annotations

import json
import re
import threading
from collections import Counter, defaultdict
from pathlib import Path

from .common import Run, read_jsonl

TIERS = ("accept", "review", "reject")
LANG_NAMES = {"hi": "Hindi", "mr": "Marathi", "gu": "Gujarati", "bn": "Bengali", "pa": "Punjabi", "kn": "Kannada",
              "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "en": "English", "or": "Odia", "ur": "Urdu", "as": "Assamese"}
_cache: dict[str, tuple[float, object]] = {}
ALIGN_LOCK = threading.Lock()


def _load(p: Path, kind: str = "jsonl"):
    """Parsed file, re-read only when it changes on disk."""
    if not p.exists():
        return [] if kind == "jsonl" else None
    m = p.stat().st_mtime
    hit = _cache.get(str(p))
    if hit and hit[0] == m:
        return hit[1]
    v = list(read_jsonl(p)) if kind == "jsonl" else json.loads(p.read_text(encoding="utf-8"))
    _cache[str(p)] = (m, v)
    return v


def manifest(r: Run) -> list[dict]:
    return _load(r.path("dataset/manifest.jsonl"))


def scored(r: Run) -> dict[str, dict]:
    rows = _load(r.path("04_scored.jsonl"))
    key = f"scored_index:{r.path('04_scored.jsonl')}:{id(rows)}"
    if key not in _cache:
        _cache[key] = (0, {x["segment_id"]: x for x in rows})
    return _cache[key][1]


def decisions_path(r: Run) -> Path:
    return r.path("console_decisions.json")


def decisions(r: Run) -> dict:
    return _load(decisions_path(r), "json") or {}


def overview(r: Run) -> dict:
    rows = manifest(r)
    by = defaultdict(lambda: {t: {"n": 0, "h": 0.0} for t in TIERS})
    spk = defaultdict(set)
    for x in rows:
        c = by[x["language"]][x["tier"]]
        c["n"] += 1; c["h"] += x["duration_s"] / 3600
        spk[x["language"]].add(x.get("speaker_id"))
    langs = sorted(by, key=lambda l: -sum(v["h"] for v in by[l].values()))
    table = [{"lang": l, "name": LANG_NAMES.get(l, l), "speakers": len(spk[l]),
              **{t: {"n": by[l][t]["n"], "h": round(by[l][t]["h"], 3)} for t in TIERS}} for l in langs]
    tot = {t: {"n": sum(v[t]["n"] for v in by.values()), "h": round(sum(v[t]["h"] for v in by.values()), 3)} for t in TIERS}
    st = _load(r.path("05_selftest.json"), "json") or {}
    ka, can, cal = st.get("known_answer") or {}, st.get("canaries") or {}, st.get("calibration") or {}
    queue = sorted((x for x in rows if x["tier"] == "review"), key=lambda x: -(x.get("review_priority") or 0))
    dec = decisions(r)
    tput = _load(r.path("throughput.json"), "json") or {}
    return {
        "run": str(r.work), "segments": len(rows), "files": len({x["file_id"] for x in rows}),
        "hours": round(sum(x["duration_s"] for x in rows) / 3600, 3), "table": table, "total": tot,
        "reasons": Counter(x["tier_reason"] for x in rows if x["tier"] != "accept").most_common(12),
        "tts": {"n": sum(1 for x in rows if x.get("tts_grade")),
                "h": round(sum(x["duration_s"] for x in rows if x.get("tts_grade")) / 3600, 3)},
        "pii": sum(1 for x in rows if x.get("pii_runs")),
        "supplied": {"n": sum(1 for x in rows if x.get("supplied_text")),
                     "ok": sum(1 for x in rows if x.get("supplied_text_ok"))},
        "trust": {"canaries": [can.get("caught"), can.get("planted")], "precision_accept": ka.get("precision_accept"),
                  "recall_good": ka.get("recall_good"), "known_answer": ka.get("items"),
                  "true_cer_accepted": ka.get("true_cer_of_accepted"), "brier": cal.get("brier")},
        "queue": {"pending": sum(1 for x in queue if x["segment_id"] not in dec), "decided": len(dec),
                  "minutes": round(sum(x["duration_s"] for x in queue if x["segment_id"] not in dec) / 60, 1),
                  "next": [{k: x.get(k) for k in ("segment_id", "language", "tier_reason", "review_priority", "duration_s")}
                           for x in queue if x["segment_id"] not in dec][:6]},
        "stages": [{"stage": k, **v} for k, v in tput.items() if not k.startswith("_")],
        "machine": tput.get("_machine"),
    }


SEG_FIELDS = ("segment_id", "file_id", "language", "tier", "tier_reason", "duration_s", "quality", "mos_ovr",
              "tts_grade", "review_priority", "split", "speaker_id", "label_source", "supplied_text_ok", "ingest_batch")


def segments(r: Run) -> list[dict]:
    dec = decisions(r)
    out = []
    for x in manifest(r):
        y = {k: x.get(k) for k in SEG_FIELDS}
        y["text"] = x.get("text") or ""
        y["pii"] = bool(x.get("pii_runs"))
        y["supplied"] = bool(x.get("supplied_text"))
        y["decided"] = (dec.get(x["segment_id"]) or {}).get("decision")
        y["code_mix"] = x.get("code_mix") or 0
        y["human"] = x.get("tier_reason") == "human_review"
        out.append(y)
    return out


def segment(r: Run, sid: str) -> dict | None:
    x = next((x for x in manifest(r) if x["segment_id"] == sid), None)
    if x is None:
        return None
    s = scored(r).get(sid, {})
    extra = {k: s.get(k) for k in ("signals", "word_check_fixed", "word_check_auto", "mms_lang", "prisma_lang",
                                   "mms_conf", "audio_path", "lid_prior")}
    ear = third_ear(r).get(sid)                           # IndicConformer, a third independent ear, when it has run
    return x | extra | {"decision": decisions(r).get(sid), "ic_text": ear and ear["ic_text"]}


def third_ear(r: Run) -> dict[str, dict]:
    rows = _load(r.path("06_third_ear.jsonl"))
    key = f"third_ear_index:{id(rows)}"
    if key not in _cache:
        _cache[key] = (0, {x["segment_id"]: x for x in rows})
    return _cache[key][1]


def audio_file(r: Run, sid: str, version: str) -> Path | None:
    x = next((x for x in manifest(r) if x["segment_id"] == sid), None)
    if x is None:
        return None
    s = scored(r).get(sid, {})
    if version == "original":
        p = s.get("audio_path") and r.work / s["audio_path"]
    else:                                                  # what the dataset ships: redacted if anything was cut
        p = r.path("dataset") / x["audio_filepath"]
    return p if p and p.exists() else None


def align(r: Run, sid: str, busy: threading.Lock, ingest_running: bool = False) -> dict:
    """Word start/end times of the label over the clip (MMS forced alignment), with each word's audio score. Cached."""
    cache = r.path("cache/console_align"); cache.mkdir(parents=True, exist_ok=True)
    x = segment(r, sid)
    if x is None:
        return {"error": "no such segment"}
    text = x.get("text") or ""
    import hashlib
    key = hashlib.sha1(f"{sid}|{text}".encode()).hexdigest()[:20]
    p = cache / f"{key}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    if ingest_running:
        return {"error": "busy", "message": "An ingest is using the GPU; word timing will be ready when it finishes."}
    src = audio_file(r, sid, "original")
    if not src or not x.get("mms_lang") or not text.strip():
        return {"error": "unavailable", "message": "No audio or no transcript to align."}
    import soundfile as sf
    from .asr import strip_punct
    from .redact import word_spans
    a, _ = sf.read(src, dtype="float32")
    with ALIGN_LOCK:                                         # one alignment at a time; the next waits its turn
        if p.exists():                                       # done by the request this one waited behind
            return json.loads(p.read_text(encoding="utf-8"))
        with busy:                                           # and never alongside an ingest or an apply
            spans = word_spans(a, x["mms_lang"], text)
    words = strip_punct(text).lower().split()
    if spans is None or len(spans) != len(words):
        res = {"error": "unaligned", "message": "MMS could not place every word of this transcript in the audio."}
    else:
        # per-word audio scores exist for the machine transcript; they belong to these words only if the label is it
        wc = x.get("word_check") if x.get("label_source") != "supplied" else None
        sc = [s for _, s in wc] if wc and len(wc) == len(words) else [None] * len(words)
        res = {"duration": x["duration_s"], "words": [{"w": w, "t0": round(t0, 3), "t1": round(t1, 3), "score": s}
                                                      for w, (t0, t1), s in zip(words, spans, sc)]}
    p.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def decide(r: Run, sid: str, decision: str | None, text: str | None, language: str | None = None) -> dict:
    d = dict(decisions(r))
    seg = segment(r, sid) or {}
    if language == seg.get("language"):
        language = None
    if language and decision == "accept":
        from .review import check_language
        check_language(text or seg.get("text") or "", language)          # ValueError: the server answers 400
    elif language and decision == "reject":
        language = None                                                 # a rejected clip ships in no language
    if decision in ("accept", "reject"):
        d[sid] = {"decision": decision} | ({"text": text} if text else {}) | ({"language": language} if language else {})
    else:
        d.pop(sid, None)                                    # undo
    p = decisions_path(r)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)
    return {"decided": len(d)}


def apply_decisions(r: Run) -> dict:
    from .review import apply
    d = decisions(r)
    if not d:
        return {"applied": 0, "labels_kept": None}
    res = apply(r, d)
    done = r.path("console_decisions.applied.json")
    old = _load(done, "json") or {}
    done.write_text(json.dumps(old | d, ensure_ascii=False, indent=1), encoding="utf-8")
    decide_all_clear(r)
    return res


def decide_all_clear(r: Run) -> None:
    p = decisions_path(r)
    p.write_text("{}", encoding="utf-8")


def trust(r: Run) -> dict:
    st = _load(r.path("05_selftest.json"), "json") or {}
    rows = manifest(r)
    bench = [x for x in rows if x.get("benchmark_match")]
    hl = _load(r.path("human_labels.jsonl"))
    return {"selftest": st, "benchmark_held_out": len(bench), "human_labels": len(hl),
            "frozen": r.path("selftest_frozen.json").exists(), "loop": _load(r.path("loop_history.jsonl")),
            "promoted": sum(1 for x in rows if x.get("tier_reason") == "confident_after_calibration")}


def training(r: Run) -> list[dict]:
    out = []
    for p in sorted(r.path("train").glob("*/results*.json")) if r.path("train").exists() else []:
        d = _load(p, "json")
        if d:
            ev = _load(p.parent / "evidence.json", "json") if p.name == "results.json" else None
            out.append({"file": f"{p.parent.name}/{p.name}"} | {k: v for k, v in d.items() if k != "loss"}
                       | ({"evidence": ev["summary"]} if ev else {}))
    return out


def _evidence(r: Run, lang: str, bundle: str | None = None) -> dict | None:
    if not re.fullmatch(r"[a-z]{2,3}", lang or ""):
        return None
    if bundle:
        from .handoff import _name
        p = r.path("handoff") / _name(bundle) / "results" / f"evidence.{lang}.json"
    else:
        p = r.path("train") / lang / "evidence.json"
    return _load(p, "json") if p.exists() else None


def training_examples(r: Run, lang: str, ev: str = "heldout", kind: str = "better", n: int = 12,
                      bundle: str | None = None) -> list[dict]:
    """The clips where training changed the output most, in either direction, to listen to."""
    e = _evidence(r, lang, bundle)
    if not e:
        return []
    xs = [x for x in e["items"] if x["eval"] == ev]
    key = (lambda x: x["cer_trained"] - x["cer_base"]) if kind == "better" else (lambda x: x["cer_base"] - x["cer_trained"])
    xs = [x for x in sorted(xs, key=key) if key(x) < 0][:n]
    return [{k: x[k] for k in ("id", "eval", "label", "base", "trained", "cer_base", "cer_trained")} for x in xs]


def training_audio(r: Run, lang: str, sid: str, bundle: str | None = None) -> Path | None:
    """Audio of a clip named in an evidence file, and only such a clip, from inside the run folder."""
    e = _evidence(r, lang, bundle)
    x = next((x for x in (e or {}).get("items", []) if x["id"] == sid and x.get("audio")), None)
    if not x:
        return None
    p = (r.work / x["audio"]).resolve()
    return p if p.is_file() and str(p).startswith(str(r.work.resolve())) else None


def privacy(r: Run) -> dict:
    rows = [x for x in manifest(r) if x.get("pii_runs") or x.get("tier_reason") == "pii_not_locatable_in_audio"]
    return {"segments": [{k: x.get(k) for k in ("segment_id", "language", "tier", "tier_reason", "duration_s", "text",
                                                 "pii_runs", "pii_spans_s", "pii_audio_redacted")} for x in rows],
            "config": r.cfg.get("redact", {})}


def exports(r: Run) -> dict:
    d = r.path("dataset")
    files = []
    for p in sorted(d.glob("*")):
        if p.is_file():
            files.append({"name": p.name, "bytes": p.stat().st_size})
    buckets = []
    for m in sorted(d.glob("nemo_tarred/*/*/tarred_audio_manifest.json")):
        items = list(read_jsonl(m))
        buckets.append({"lang": m.parent.parent.name, "bucket": m.parent.name, "clips": len(items),
                        "hours": round(sum(i["duration"] for i in items) / 3600, 3),
                        "shards": len(list(m.parent.glob("audio_*.tar")))})
    rows = manifest(r)
    splits = Counter((x.get("split"), x["language"]) for x in rows if x["tier"] == "accept")
    return {"files": files, "buckets": buckets, "shards": len(list(d.glob("shards/*.tar"))),
            "splits": [{"split": s, "lang": l, "n": n} for (s, l), n in sorted(splits.items(), key=str)],
            "tts": [{"lang": l, "n": sum(1 for x in rows if x.get("tts_grade") and x["language"] == l),
                     "h": round(sum(x["duration_s"] for x in rows if x.get("tts_grade") and x["language"] == l) / 3600, 3)}
                    for l in sorted({x["language"] for x in rows if x.get("tts_grade")})]}


def batches(r: Run) -> list[dict]:
    out = []
    root = r.path("ingest")
    for p in sorted(root.glob("*/ingest.json")) if root.exists() else []:
        d = _load(p, "json") or {}
        files = d.get("files") or []
        st = Counter((f.get("status") or "added") if isinstance(f, dict) else "added" for f in files)
        out.append({"batch": p.parent.name, "files": len(files), "statuses": dict(st),
                    "transcripts": d.get("transcripts"), "segments": d.get("segments")})
    return out
