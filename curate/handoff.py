"""Hand the curated dataset to a model: choose the data, choose the model, get a folder any trainer reads.

A bundle (runs/<run>/handoff/<name>/) holds one selection of the dataset in every common training layout at once, so
the same folder feeds MMS, any Hugging Face CTC model, Whisper, NeMo, ESPnet/Kaldi or a Hugging Face `datasets`
pipeline, plus a ready training script for the model chosen:

    audio/<split>/<lang>/<id>.wav     the clips (hard links to the dataset's files: no extra disk, portable when zipped)
    audio/<split>/metadata.jsonl      Hugging Face audiofolder: load_dataset("audiofolder", data_dir="audio")
    manifests/<split>.jsonl           NeMo-style JSON lines (audio_filepath relative to the manifest, duration, text, lang)
    kaldi/<split>/                    wav.scp, text, utt2spk, spk2utt, utt2lang (ESPnet, k2/icefall, Kaldi)
    train_*.py / train_nemo.sh        the training script for the chosen model, its settings in config.json
    selection.json, README.md         what was chosen, the counts, the label-quality evidence, how to run it

Splits are the dataset's own leak-free ones (no recording, speaker or sentence on two sides). Review-tier segments,
when included, go to the side their recording is on. A language with no usable validation set gets one whole
recording moved out of train, and the README says so.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

from .common import Run, code_rev, read_jsonl, write_jsonl

TEMPLATES = Path(__file__).parent / "handoff_templates"
SPLITS = ("train", "validation", "test")
MIN_VALID = 20                                   # fewer validation segments than this and one recording is moved over

WHISPER = {"hi": "hindi", "bn": "bengali", "ta": "tamil", "te": "telugu", "kn": "kannada", "ml": "malayalam",
           "mr": "marathi", "gu": "gujarati", "pa": "punjabi", "ur": "urdu", "as": "assamese", "or": None, "en": "english"}

TARGETS = [
    {"id": "mms", "name": "Meta MMS-1b-all", "family": "CTC · adapters", "model": "facebook/mms-1b-all",
     "script": "train_ctc.py", "here": True,
     "what": "Trains each language's small adapter and output layer on top of MMS, the way MMS is meant to be "
             "fine-tuned. One adapter file per language, loaded with load_adapter.",
     "verified": "Script run here for a few steps on this machine; Train here runs the same recipe with cached features."},
    {"id": "hf-ctc", "name": "Any Hugging Face CTC model", "family": "CTC · full fine-tune", "model": "facebook/wav2vec2-xls-r-300m",
     "script": "train_ctc.py", "here": False,
     "what": "wav2vec2, XLS-R, IndicWav2Vec, HuBERT and others: a new character vocabulary from the training text, "
             "every layer trained except the convolutional front end.",
     "verified": "Script run here end to end on a small randomly initialised wav2vec2, so the code path is exercised; "
                 "a real model needs a larger GPU than this machine's 4 GB."},
    {"id": "whisper", "name": "OpenAI Whisper", "family": "Encoder-decoder", "model": "openai/whisper-small",
     "script": "train_whisper.py", "here": False,
     "what": "Sequence-to-sequence fine-tuning with each clip's language token, so one model learns every selected language.",
     "verified": "Script run here end to end with whisper-tiny for a few steps (train, validate, save, reload, test); "
                 "real fine-tuning wants whisper-small or larger on a bigger GPU."},
    {"id": "nemo", "name": "NVIDIA NeMo", "family": "Conformer · FastConformer", "model": "",
     "script": "train_nemo.sh", "here": False,
     "what": "NeMo-style manifests and the fine-tuning command for a pretrained NeMo checkpoint whose tokenizer "
             "covers the bundle's languages; the dataset's tarred buckets are in the export folder for large runs.",
     "verified": "Manifests written in NeMo's format; NeMo itself is not installed here, so the command was not run."},
    {"id": "espnet", "name": "ESPnet / k2 / Kaldi", "family": "Kaldi data directories", "model": "",
     "script": None, "here": False,
     "what": "wav.scp, text, utt2spk, spk2utt and utt2lang per split, ready to drop into a recipe's data/ folder.",
     "verified": "Files written in Kaldi's format; no recipe was run here."},
    {"id": "hf-datasets", "name": "Hugging Face datasets", "family": "Any trainer", "model": "",
     "script": None, "here": False,
     "what": "An audiofolder dataset: one line of Python loads every split with audio, text, language and speaker.",
     "verified": "Layout follows audiofolder's documented format; the datasets library is not installed here."},
]
TARGET = {t["id"]: t for t in TARGETS}


def _rows(r: Run) -> list[dict]:
    p = r.path("dataset") / "manifest.jsonl"
    return list(read_jsonl(p)) if p.exists() else []


def usable(x: dict) -> bool:
    """Never handed to a trainer: duplicates, public-benchmark sentences (they are the answer key), rejects."""
    return x["tier"] != "reject" and not x.get("duplicate_of") and not x.get("benchmark_match")


def options(r: Run) -> dict:
    """What can be selected: per language, minutes and segments by tier, with the third ear's share."""
    langs = defaultdict(lambda: {"accept": [0, 0.0], "third_ear": [0, 0.0], "review": [0, 0.0], "tts": [0, 0.0],
                                 "speakers": set(), "recordings": set()})
    for x in _rows(r):
        if not usable(x):
            continue
        L = langs[x["language"]]
        key = "review" if x["tier"] == "review" else "third_ear" if x.get("tier_reason") == "third_ear_agrees" else "accept"
        L[key][0] += 1; L[key][1] += x["duration_s"] / 60
        if x.get("tts_grade"):
            L["tts"][0] += 1; L["tts"][1] += x["duration_s"] / 60
        L["speakers"].add(x.get("speaker_id")); L["recordings"].add(x.get("file_id"))
    out = []
    for lang, L in sorted(langs.items(), key=lambda kv: -(kv[1]["accept"][1] + kv[1]["third_ear"][1])):
        out.append({"lang": lang, **{k: {"n": L[k][0], "min": round(L[k][1], 1)} for k in ("accept", "third_ear", "review", "tts")},
                    "speakers": len(L["speakers"]), "recordings": len(L["recordings"])})
    return {"languages": out, "targets": TARGETS, "bundles": bundles(r)}


def select(r: Run, spec: dict) -> tuple[list[dict], dict]:
    """The rows a spec picks, each with its split, and notes on anything the selection had to change."""
    langs = set(spec.get("langs") or [])
    tiers = spec.get("tiers", "accept")                   # accept | accept+review
    third_ear = spec.get("third_ear", True)
    min_p = float(spec.get("min_p_good") or 0)
    tts_only = bool(spec.get("tts_only"))
    cap = float(spec.get("max_minutes") or 0)
    all_rows = [x for x in _rows(r) if usable(x) and (not langs or x["language"] in langs)]
    # the side each recording is on, from its accepted segments (review rows follow their recording)
    side = defaultdict(Counter)
    for x in all_rows:
        if x["tier"] == "accept" and x.get("split"):
            side[x["file_id"]][x["split"]] += 1
    pick = []
    for x in all_rows:
        if x["tier"] == "review" and tiers != "accept+review":
            continue
        if not third_ear and x.get("tier_reason") == "third_ear_agrees":
            continue
        if tts_only and not x.get("tts_grade"):
            continue
        if min_p and (x.get("p_good") if x.get("p_good") is not None else 1.0) < min_p:
            continue
        s = x.get("split") or (side[x["file_id"]].most_common(1)[0][0] if side[x["file_id"]] else "train")
        pick.append(x | {"_split": "validation" if s == "dev" else s})
    notes = []
    by_lang = defaultdict(list)
    for x in pick:
        by_lang[x["language"]].append(x)
    for lang, xs in by_lang.items():
        if sum(x["_split"] == "validation" for x in xs) < MIN_VALID:
            # move one whole training recording (the smallest with enough segments) to validation: still leak-free by recording
            per = Counter(x["file_id"] for x in xs if x["_split"] == "train" and x["tier"] == "accept")
            cands = sorted((n, f) for f, n in per.items() if n >= MIN_VALID)
            if len(per) >= 2 and cands:
                f = cands[0][1]
                for x in xs:
                    if x["file_id"] == f:
                        x["_split"] = "validation"
                notes.append(f"{lang}: the dataset's validation split had under {MIN_VALID} segments, so recording {f} "
                             f"({cands[0][0]} segments) was moved from train to validation.")
            else:
                notes.append(f"{lang}: no validation set (too few recordings to move one).")
    # review-tier labels are uncertain: they may help training, but they never score a model
    held = sum(1 for x in pick if x["tier"] == "review" and x["_split"] != "train")
    if held:
        pick = [x for x in pick if x["tier"] != "review" or x["_split"] == "train"]
        by_lang = defaultdict(list)
        for x in pick:
            by_lang[x["language"]].append(x)
        notes.append(f"{held} review-tier segments from validation or test recordings were left out: uncertain labels "
                     "train, they never score.")
    if cap:
        for lang, xs in by_lang.items():
            tr = sorted((x for x in xs if x["_split"] == "train"), key=lambda x: -(x.get("p_good") or 0))
            acc, drop = 0.0, set()
            for x in tr:
                acc += x["duration_s"] / 60
                if acc > cap:
                    drop.add(x["segment_id"])
            if drop:
                notes.append(f"{lang}: training capped at {cap:g} minutes, highest-confidence labels first ({len(drop)} segments left out).")
                pick = [x for x in pick if x["segment_id"] not in drop]
    return pick, {"notes": notes}


def summarize(rows: list[dict]) -> dict:
    """Counts per language and split, and the expected share of wrong labels from the calibrated P(label is right)."""
    langs = defaultdict(lambda: {s: {"n": 0, "min": 0.0} for s in SPLITS})
    spk, rec = defaultdict(set), defaultdict(set)
    for x in rows:
        c = langs[x["language"]][x["_split"]]
        c["n"] += 1; c["min"] += x["duration_s"] / 60
        spk[x["language"]].add(x.get("speaker_id")); rec[x["language"]].add(x.get("file_id"))
    known = [x for x in rows if x.get("p_good") is not None]
    w = sum(x["duration_s"] for x in known) or 1
    return {"segments": len(rows), "hours": round(sum(x["duration_s"] for x in rows) / 3600, 3),
            "languages": [{"lang": l, **{s: {"n": v[s]["n"], "min": round(v[s]["min"], 1)} for s in SPLITS},
                           "speakers": len(spk[l]), "recordings": len(rec[l])} for l, v in sorted(langs.items())],
            "expected_wrong": round(sum((1 - x["p_good"]) * x["duration_s"] for x in known) / w, 4) if known else None,
            "expected_wrong_covered": round(len(known) / len(rows), 3) if rows else None,
            "tiers": dict(Counter(x["tier"] if x.get("tier_reason") != "third_ear_agrees" else "third_ear" for x in rows))}


def measured(r: Run) -> dict | None:
    """The self-test's measurement on clips whose truth is known: how often an accepted label misses by over 10%."""
    p = r.path("05_known_answer.jsonl")
    if not p.exists():
        return None
    acc = [x for x in read_jsonl(p) if x.get("tier") == "accept"]
    return {"accept_off": round(1 - sum(bool(x.get("label_good")) for x in acc) / len(acc), 4), "n": len(acc)} if acc else None


def preview(r: Run, spec: dict) -> dict:
    rows, info = select(r, spec)
    return summarize(rows) | info | {"measured": measured(r)}


def _name(s: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", (s or "").lower()).strip("-")[:40]
    return s or time.strftime("bundle-%Y%m%d-%H%M%S")


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)                         # same bytes, no extra disk; zips as a real file
    except OSError:
        shutil.copy2(src, dst)


def build(r: Run, spec: dict, target: str, name: str, params: dict | None = None) -> dict:
    """Write a bundle. Refuses to overwrite one that exists (pick another name)."""
    if target not in TARGET:
        raise ValueError(f"unknown target {target!r}")
    t = TARGET[target]
    name = _name(name)
    root = r.path("handoff") / name
    if root.exists():
        raise FileExistsError(f"a bundle named {name} exists; choose another name")
    rows, info = select(r, spec)
    if not rows:
        raise ValueError("the selection is empty")
    final, root = root, root.with_name(root.name + ".part")      # written aside, renamed when complete
    if root.exists():
        shutil.rmtree(root)
    try:
        _write(r, root, rows, info, spec, target, t, name, params)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    root.rename(final)
    return describe(r, name)


def _write(r: Run, root: Path, rows: list[dict], info: dict, spec: dict, target: str, t: dict, name: str, params) -> None:
    ds = r.path("dataset")
    (root / "manifests").mkdir(parents=True)
    per_split = defaultdict(list)
    for x in rows:
        rel = Path("audio") / x["_split"] / x["language"] / f"{x['segment_id']}.wav"
        _link(ds / x["audio_filepath"], root / rel)
        per_split[x["_split"]].append((x, rel))
    for s, items in per_split.items():
        # Hugging Face audiofolder: file_name relative to this metadata file
        write_jsonl(root / "audio" / s / "metadata.jsonl",
                    ({"file_name": f"{x['language']}/{x['segment_id']}.wav", "transcription": x["text"],
                      "text_norm": x.get("text_norm"), "language": x["language"], "speaker_id": x.get("speaker_id"),
                      "duration": x["duration_s"], "tier": x["tier"], "p_good": x.get("p_good"),
                      "sample_weight": x.get("sample_weight")} for x, _ in items))
        # NeMo-style manifest: audio_filepath relative to the manifest's folder (NeMo resolves it there)
        write_jsonl(root / "manifests" / f"{s}.jsonl",
                    ({"audio_filepath": f"../{rel.as_posix()}", "duration": x["duration_s"], "text": x["text"],
                      "lang": x["language"], "speaker": x.get("speaker_id"), "segment_id": x["segment_id"],
                      "weight": x.get("sample_weight")} for x, rel in items))
        k = root / "kaldi" / s
        k.mkdir(parents=True, exist_ok=True)
        items = sorted(items, key=lambda it: (f"{it[0].get('speaker_id')}-{it[0]['segment_id']}"))
        utt = lambda x: f"{x.get('speaker_id') or 'spk'}-{x['segment_id']}"          # Kaldi wants speaker-prefixed ids
        (k / "wav.scp").write_text("".join(f"{utt(x)} {rel.as_posix()}\n" for x, rel in items), encoding="utf-8")
        (k / "text").write_text("".join(f"{utt(x)} {' '.join(x['text'].split())}\n" for x, _ in items), encoding="utf-8")
        (k / "utt2spk").write_text("".join(f"{utt(x)} {x.get('speaker_id') or 'spk'}\n" for x, _ in items), encoding="utf-8")
        (k / "utt2lang").write_text("".join(f"{utt(x)} {x['language']}\n" for x, _ in items), encoding="utf-8")
        s2u = defaultdict(list)
        for x, _ in items:
            s2u[x.get("speaker_id") or "spk"].append(utt(x))
        (k / "spk2utt").write_text("".join(f"{sp} {' '.join(u)}\n" for sp, u in sorted(s2u.items())), encoding="utf-8")
    summary = summarize(rows)
    cfg = {"target": target, "model": (params or {}).get("model") or t["model"], "langs": sorted({x["language"] for x in rows}),
           "epochs": float((params or {}).get("epochs") or (4 if target == "mms" else 10)),
           "lr": float((params or {}).get("lr") or (1e-3 if target == "mms" else 3e-5 if target == "whisper" else 1e-4)),
           "batch_seconds": float((params or {}).get("batch_seconds") or 60), "whisper_languages": WHISPER}
    if t["script"]:
        if t["script"].endswith(".py"):
            shutil.copy2(TEMPLATES / t["script"], root / t["script"])
        else:
            (root / t["script"]).write_text(_nemo_sh(cfg), encoding="utf-8")
        (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    meta = {"name": name, "target": target, "spec": spec, "params": params or {}, "built": time.strftime("%Y-%m-%d %H:%M"),
            "code_rev": code_rev(), "summary": summary, "notes": info["notes"]}
    (root / "selection.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / "README.md").write_text(_readme(r, meta, cfg, t), encoding="utf-8")


def _nemo_sh(cfg: dict) -> str:
    return f"""#!/usr/bin/env bash
# Fine-tune a pretrained NeMo ASR model on this bundle. Needs NeMo (pip install "nemo_toolkit[asr]") and its repository
# for the example script. Run from this folder:
#   NEMO=/path/to/NeMo NEMO_MODEL=/path/to/model.nemo bash train_nemo.sh
# NEMO_MODEL is a .nemo file or a pretrained model name; its tokenizer must cover the bundle's languages
# ({", ".join(cfg["langs"])}). To train a new tokenizer instead, see NeMo's process_asr_text_tokenizer.py.
set -euo pipefail
: "${{NEMO:?set NEMO to your NeMo checkout}}"
: "${{NEMO_MODEL:?set NEMO_MODEL to a .nemo file or pretrained model name}}"
if [ -f "$NEMO_MODEL" ]; then INIT="+init_from_nemo_model=$NEMO_MODEL"; else INIT="+init_from_pretrained_model=$NEMO_MODEL"; fi
python "$NEMO/examples/asr/speech_to_text_finetune.py" \\
  --config-path="$NEMO/examples/asr/conf/asr_finetune" --config-name=speech_to_text_finetune \\
  "$INIT" \\
  model.train_ds.manifest_filepath="$PWD/manifests/train.jsonl" \\
  model.validation_ds.manifest_filepath="$PWD/manifests/validation.jsonl" \\
  model.tokenizer.update_tokenizer=false \\
  trainer.devices=-1 trainer.max_epochs={int(cfg['epochs'])} model.optim.lr={cfg['lr']}
"""


def _readme(r: Run, meta: dict, cfg: dict, t: dict) -> str:
    s = meta["summary"]
    rows = "\n".join(f"| {L['lang']} | {L['train']['min']} | {L['validation']['min']} | {L['test']['min']} | "
                     f"{L['train']['n'] + L['validation']['n'] + L['test']['n']} | {L['speakers']} | {L['recordings']} |"
                     for L in s["languages"])
    st = {}
    p = r.path("05_selftest.json")
    if p.exists():
        st = json.loads(p.read_text(encoding="utf-8"))
    run = {
        "mms": "python train_ctc.py            # one MMS adapter per language, settings in config.json\n"
               "# load one: model = Wav2Vec2ForCTC.from_pretrained('facebook/mms-1b-all', target_lang='tam',\n"
               "#   ignore_mismatched_sizes=True); then copy model/adapter.tam.safetensors' tensors into model._get_adapters()",
        "hf-ctc": f"python train_ctc.py --model {cfg['model']}",
        "whisper": f"python train_whisper.py --model {cfg['model']}",
        "nemo": "NEMO=/path/to/NeMo NEMO_MODEL=/path/to/model.nemo bash train_nemo.sh",
        "espnet": "cp -r kaldi/train kaldi/validation kaldi/test <espnet>/egs2/<recipe>/asr1/data/\n"
                  "# then run the recipe's asr.sh from the stage after data preparation",
        "hf-datasets": 'from datasets import load_dataset\nds = load_dataset("audiofolder", data_dir="audio")\n'
                       '# ds["train"][0] -> {"audio": {...}, "transcription": ..., "language": ..., "speaker_id": ...}',
    }[meta["target"]]
    ew = f"{s['expected_wrong'] * 100:.1f}%" if s.get("expected_wrong") is not None else "not available"
    me = measured(r)
    me_line = (f"**{me['accept_off'] * 100:.1f}%** of {me['n']} accepted known-answer clips (synthetic speech through a "
               "simulated phone line, true text known) had labels off by more than 10% of characters." if me else "not measured.")
    notes = "\n".join(f"- {n}" for n in meta["notes"]) or "- none"
    return f"""# {meta['name']}

A training set from the curation pipeline, prepared for **{t['name']}** ({t['family']}). Built {meta['built']} from
code revision `{meta['code_rev']}`. {s['segments']} segments, {s['hours']} hours.

## Run it

```
{run}
```

{t['what']}

Requirements for the scripts: `pip install torch transformers soundfile numpy`.

## What is inside

| language | train min | validation min | test min | segments | speakers | recordings |
|---|---|---|---|---|---|---|
{rows}

Tiers: {', '.join(f'{k} {v}' for k, v in s['tiers'].items())}. Splits keep every recording, speaker and sentence on one side.

Selection: `{json.dumps(meta['spec'], ensure_ascii=False)}`

Changes the selection needed:
{notes}

## How far to trust the labels

- Measured: {me_line}
- Estimated for this selection: {ew} of the audio has a label off by more than 10% (duration-weighted mean of
  1 - P(label right); calibration Brier score {st.get('calibration', {}).get('brier', 'n/a') if isinstance(st.get('calibration'), dict) else 'n/a'}). The calibration was fitted on
  the self-test's clips and is applied here to real calls it never saw, so treat it as a rough estimate.
- Labels are Prisma transcripts chosen and checked by the pipeline against the audio, MMS and (where it ran)
  IndicConformer. Public-benchmark sentences and duplicates are never included.
- Verified for this target: {t['verified']}

## The same data in other layouts

- `audio/<split>/metadata.jsonl`: Hugging Face audiofolder
- `manifests/<split>.jsonl`: NeMo-style JSON lines (paths relative to the manifest)
- `kaldi/<split>/`: ESPnet, k2/icefall, Kaldi

The audio is confidential: keep this folder on machines cleared for the source data.
"""


def _results(root: Path) -> list[dict]:
    """Train-here results, one <lang>.json per language (not the evidence files beside them)."""
    return [json.loads(x.read_text(encoding="utf-8")) for x in sorted((root / "results").glob("*.json"))
            if re.fullmatch(r"[a-z]{2,3}\.json", x.name)]


def bundles(r: Run) -> list[dict]:
    root = r.path("handoff")
    out = []
    for p in sorted(root.glob("*/selection.json"), key=lambda p: p.stat().st_mtime, reverse=True) if root.exists() else []:
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        res = _results(p.parent)
        out.append({"name": m["name"], "target": m["target"], "built": m["built"], "segments": m["summary"]["segments"],
                    "hours": m["summary"]["hours"], "langs": [L["lang"] for L in m["summary"]["languages"]],
                    "trained": res})
    return out


def describe(r: Run, name: str) -> dict:
    root = r.path("handoff") / _name(name)
    if not (root / "selection.json").exists():
        raise FileNotFoundError(name)
    m = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    tree = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not (rel.parts[0] == "audio" and p.suffix == ".wav"):
            tree.append({"path": rel.as_posix(), "bytes": p.stat().st_size})
    wavs = list(root.glob("audio/*/*/*.wav"))
    tree.append({"path": "audio/<split>/<lang>/*.wav", "bytes": sum(p.stat().st_size for p in wavs), "count": len(wavs)})
    return m | {"path": str(root), "files": tree, "readme": (root / "README.md").read_text(encoding="utf-8"),
                "trained": _results(root)}


def train_here(r: Run, name: str, log=print, k: int = 8, seed: int = 0) -> list[dict]:
    """Train an MMS adapter per language on a bundle's train split, here, and measure it on the bundle's test split
    and the gold clips against MMS as released. Uses the experiment's cached features (keyed by audio bytes)."""
    import copy
    import numpy as np
    import torch
    from .asr import mms, set_lang
    from .lid import MMS
    from .text import cer
    from . import train as T
    root = r.path("handoff") / _name(name)
    m = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8")) if (root / "config.json").exists() else {}
    epochs, lr = float(cfg.get("epochs", 4)), float(cfg.get("lr", 1e-3))
    (root / "results").mkdir(exist_ok=True)
    out = []
    for L in m["summary"]["languages"]:
        lang = L["lang"]
        if lang not in MMS:
            log(f"{lang}: MMS has no adapter code here; skipped"); continue
        def items(split, lang=lang):
            p = root / "manifests" / f"{split}.jsonl"
            return [{"id": x["segment_id"], "audio": (p.parent / x["audio_filepath"]).resolve(), "text": x["text"],
                     "dur": x["duration"]} for x in (read_jsonl(p) if p.exists() else []) if x["lang"] == lang]
        train, test, gold = items("train"), items("test"), T.gold_items(r, lang)
        if not train or not test:
            log(f"{lang}: needs both train and test segments; skipped"); continue
        cache = r.path("train") / lang / f"feats_k{k}"
        cache.mkdir(parents=True, exist_ok=True)
        log(f"{lang}: {len(train)} training segments ({sum(x['dur'] for x in train) / 60:.1f} min), test {len(test)}, gold {len(gold)}")
        T.extract(train + test + gold, lang, k, cache)
        s = mms(); set_lang(MMS[lang]); proc, tok, dev = s["proc"], s["proc"].tokenizer, s["dev"]
        base = T.Top(s["model"], k).to(dev)
        s["model"].to("cpu"); torch.cuda.empty_cache()
        steps = max(50, int(epochs * len(train) / 8))
        log(f"{lang}: training {steps} steps")
        top = copy.deepcopy(base)
        T.fit(top, train, cache, tok, dev, steps, "adapters", lr, seed, log=log)
        evals = {"test": test, "gold": gold}
        res = {"lang": lang, "bundle": m["name"], "steps": steps, "train_minutes": round(sum(x["dur"] for x in train) / 60, 1),
               "cer": {}, "compare": {}}
        for e, xs in evals.items():
            if not xs:
                continue
            hb, ht = T.decode(base, xs, cache, proc, dev), T.decode(top, xs, cache, proc, dev)
            cb = [cer(x["text"], h) for x, h in zip(xs, hb)]; ct = [cer(x["text"], h) for x, h in zip(xs, ht)]
            w = [max(1, len(x["text"])) for x in xs]
            res["cer"][e] = {"base": round(float(np.average(cb, weights=w)), 4), "trained": round(float(np.average(ct, weights=w)), 4), "n": len(xs)}
            res["compare"][e] = T.bootstrap_diff(ct, cb, w)
        T.write_evidence(root / "results", lang, base, top, evals, cache, proc, dev, r.work)
        (root / "results" / "evidence.json").rename(root / "results" / f"evidence.{lang}.json")
        T.save_adapter(s["model"], top, lang, k, root / "results")
        (root / "results" / f"{lang}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        log(f"{lang}: test CER {res['cer']['test']['base']:.3f} -> {res['cer']['test']['trained']:.3f}")
        s["model"].to(dev)
        del base, top; torch.cuda.empty_cache()
        out.append(res)
    return out
