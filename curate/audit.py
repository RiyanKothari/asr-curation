"""Is the exported dataset usable for supervised ASR training? Checked row by row, not assumed.

For every row of every training, dev, test and TTS manifest:
  audio     the file exists, opens, is 16 kHz mono 16-bit PCM, and its length matches the manifest (within 20 ms);
            0.3-30 s long (shorter carries no word; longer is cut by most trainers)
  text      not empty; letters in the language's own script (>= 95%); no digits (a CTC model learns to say words);
            every character spellable by the target model (MMS-1b-all's vocabulary for that language), else the
            trainer has to drop or map it
  label     the manifest row's tier is `accept` (train/dev/test) and the segment is in the dataset manifest
Across rows:
  leakage   no speaker, recording or sentence in two splits of one language
  copies    no audio file twice (byte hash) in the training data
  shards    every NeMo tarred shard opens, holds exactly what its manifest lists, and a member decodes
Per language, a verdict: ready (>= 1 h to train on and >= 5 min of test), train-only (no test worth measuring on),
or too small (< 15 min). Writes dataset/audit.json; the report and the console read it.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

from .common import Run
from .text import LANG_SCRIPT, script_of

MMS_ISO = {"hi": "hin", "kn": "kan", "gu": "guj", "bn": "ben", "ta": "tam", "te": "tel", "ml": "mal", "mr": "mar",
           "pa": "pan", "en": "eng", "or": "ory", "ur": "urd"}
DIGIT = re.compile(r"[0-9\u0966-\u096f\u09e6-\u09ef\u0a66-\u0a6f\u0ae6-\u0aef\u0b66-\u0b6f\u0be6-\u0bef\u0c66-\u0c6f"
                   r"\u0ce6-\u0cef\u0d66-\u0d6f]")
_vocab: dict[str, set] = {}


def vocab(lang: str) -> set | None:
    """The characters MMS-1b-all can write in this language (its CTC output vocabulary)."""
    if lang not in _vocab:
        try:
            from transformers import AutoProcessor
            tok = AutoProcessor.from_pretrained("facebook/mms-1b-all").tokenizer
            tok.set_target_lang(MMS_ISO[lang])
            _vocab[lang] = {c for c in tok.get_vocab() if len(c) == 1}
        except Exception:
            _vocab[lang] = None
    return _vocab[lang]


def check_row(m: dict, root: Path, lang: str, tts: bool = False) -> list[str]:
    """Problems with one manifest row; empty means a usable training example. TTS text keeps its punctuation (it
    carries prosody), so the ASR model's alphabet is not asked of it."""
    bad = []
    p = root / m["audio_filepath"]
    try:
        info = sf.info(p)
        if info.samplerate != 16000:
            bad.append("not_16k")
        if info.channels != 1:
            bad.append("not_mono")
        if info.subtype != "PCM_16":
            bad.append("not_pcm16")
        if abs(info.frames / info.samplerate - float(m["duration"])) > 0.02:
            bad.append("duration_mismatch")
    except Exception:
        return ["audio_unreadable"]
    d = float(m["duration"])
    if d < 0.3:
        bad.append("too_short")
    if d > 30:
        bad.append("too_long")
    t = (m.get("text") or "").strip()
    if not t:
        return bad + ["empty_text"]
    letters = [c for c in t if c.isalpha() or 0x0900 <= ord(c) <= 0x0dff]
    want = LANG_SCRIPT.get(lang)
    if want and letters and sum(script_of(c) == want for c in letters) / len(letters) < 0.95:
        bad.append("wrong_script")
    if DIGIT.search(t):
        bad.append("digits")
    if "[redacted]" in t:
        bad.append("mask_token_in_text")
    v = None if tts else vocab(lang)
    if v is not None:
        oov = {c for c in t.lower() if not c.isspace() and c not in v}
        if oov:
            bad.append("chars_model_cannot_spell")
    return bad


def run(r: Run) -> dict:
    out_dir = r.path("dataset")
    root = out_dir
    man = {x["audio_filepath"]: x for x in map(json.loads, open(out_dir / "manifest.jsonl", encoding="utf-8"))}
    files = sorted(out_dir.glob("train_*.jsonl")) + sorted(out_dir.glob("dev_*.jsonl")) + \
        sorted(out_dir.glob("test_*.jsonl")) + sorted(out_dir.glob("tts_*.jsonl"))
    res = {"files": {}, "problems": Counter(), "examples": defaultdict(list), "languages": {}, "hard_failures": []}
    by = defaultdict(lambda: defaultdict(list))            # lang -> split -> manifest rows
    hashes = defaultdict(list)
    for f in files:
        split, lang = f.stem.split("_", 1)
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        n_ok = 0
        for m in rows:
            bad = check_row(m, root, lang, tts=split == "tts")
            src = man.get(m["audio_filepath"])
            if src is None:
                bad.append("not_in_dataset_manifest")
            elif split != "tts" and src["tier"] != "accept":
                bad.append(f"tier_{src['tier']}")
            for b in bad:
                res["problems"][f"{split}:{b}"] += 1
                if len(res["examples"][b]) < 5:
                    res["examples"][b].append(m["audio_filepath"])
            n_ok += not bad
            if split != "tts":
                by[lang][split].append(src or {})
                if (root / m["audio_filepath"]).exists():
                    hashes[hashlib.sha1((root / m["audio_filepath"]).read_bytes()).hexdigest()].append(m["audio_filepath"])
        res["files"][f.name] = {"rows": len(rows), "clean": n_ok}
    dup = [v for v in hashes.values() if len(v) > 1]
    res["duplicate_audio"] = len(dup)
    for lang, sp in sorted(by.items()):
        leak = {}
        for key in ("speaker_id", "file_id", "text_norm"):
            seen = {s: {x.get(key) for x in rows if x.get(key)} for s, rows in sp.items()}
            leak[key] = sum(len(seen[a] & seen[b]) for a in seen for b in seen if a < b)
        hours = {s: round(sum(x.get("duration_s") or 0 for x in rows) / 3600, 3) for s, rows in sp.items()}
        tr = hours.get("train", 0)
        has_test = hours.get("test", 0) >= 5 / 60            # a test set worth measuring on: 5 minutes or more
        verdict = "too_small" if tr < 0.25 else "train_only" if not has_test else "ready" if tr >= 1 else "small"
        res["languages"][lang] = {"hours": hours, "speakers": len({x.get("speaker_id") for rows in sp.values() for x in rows}),
                                  "recordings": len({x.get("file_id") for rows in sp.values() for x in rows}),
                                  "leaks": leak, "verdict": verdict}
        if any(leak.values()):
            res["hard_failures"].append(f"{lang}: split leakage {leak}")
    res["shards"] = check_shards(out_dir / "nemo_tarred")
    if res["shards"]["bad"]:
        res["hard_failures"].append(f"tarred shards: {res['shards']['bad'][:3]}")
    if dup:
        res["hard_failures"].append(f"{len(dup)} audio files appear twice")
    hard = {"audio_unreadable", "not_16k", "not_mono", "not_pcm16", "duration_mismatch", "empty_text",
            "not_in_dataset_manifest", "tier_review", "tier_reject"}
    nhard = sum(v for k, v in res["problems"].items() if k.split(":", 1)[1] in hard)
    if nhard:
        res["hard_failures"].append(f"{nhard} rows with unreadable audio, a format or length mismatch, no text or a non-accepted tier")
    total = sum(v["rows"] for v in res["files"].values())
    clean = sum(v["clean"] for v in res["files"].values())
    res["rows"], res["clean_rows"] = total, clean
    res["usable"] = not res["hard_failures"]
    res["problems"] = dict(res["problems"]); res["examples"] = dict(res["examples"])
    (out_dir / "audit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"audit: {clean}/{total} manifest rows clean; usable={res['usable']}; "
          + "; ".join(f"{k} {v}" for k, v in sorted(res["problems"].items())) + "; "
          + ", ".join(f"{l} {v['verdict']}" for l, v in res["languages"].items()))
    return [res]


def check_shards(d: Path) -> dict:
    out = {"sets": 0, "clips": 0, "bad": []}
    for m in sorted(d.glob("*/*/tarred_audio_manifest.json")) if d.exists() else []:
        out["sets"] += 1
        want = Counter(json.loads(l)["audio_filepath"] for l in open(m, encoding="utf-8") if l.strip())
        have = Counter()
        for t in sorted(m.parent.glob("audio_*.tar")):
            try:
                with tarfile.open(t) as tar:
                    names = tar.getnames()
                    have.update(names)
                    sf.read(io.BytesIO(tar.extractfile(names[0]).read()))
            except Exception as e:
                out["bad"].append(f"{t.name}: {str(e)[:60]}")
        if want != have:
            out["bad"].append(f"{m.parent.name}: manifest {sum(want.values())} vs tar {sum(have.values())}")
        out["clips"] += sum(have.values())
    return out
