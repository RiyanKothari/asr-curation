"""curate site: the console as a static, read-only snapshot for a web host (Vercel, Netlify, any static server).

    python -m curate.cli site --out site               # aggregates only: no transcript, no audio, no segment text
    python -m curate.cli site --out site --with-data   # also every segment, its transcript and its audio (Opus)

The console's pages call /api/...; the snapshot answers each call from a JSON file written here, so the same pages
render without a server. What needs the live console (building a bundle, training, review decisions, ingest, word
timing not yet computed) says so instead of failing.

Without --with-data the snapshot is checked before it is written: no Indic-script text, no file holding any
transcript from the run (labels, model outputs, known-answer truths), and no audio. Only aggregates, charts and the
hand-off builder's counts go out. With --with-data the transcripts and audio of the confidential source recordings are
included: host that build only behind access control.
"""

from __future__ import annotations

import itertools
import json
import re
import shutil
import time
from pathlib import Path

import soundfile as sf

from .common import Run, read_jsonl

CONSOLE = Path(__file__).parent / "web" / "console"
MARK = ".curate-site"
INDIC = re.compile("[\u0900-\u0DFF]")
TEXT_FIELDS = ("text", "prisma_text", "prisma_auto_text", "prisma_fixed_text", "mms_text", "supplied_text", "truth",
               "ic_text", "text_norm", "label")


def key(path: str) -> str:
    """The file a request is answered from; app.js computes the same name."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", path.lstrip("/"))


def _opus(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        a, sr = sf.read(str(src), dtype="float32", always_2d=True)
        a = a.mean(1)
    except sf.LibsndfileError:                                 # m4a, some mp3: decode with PyAV instead
        import av
        import numpy as np
        with av.open(str(src)) as f:
            rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
            parts = [fr.to_ndarray().reshape(-1) for frame in f.decode(audio=0) for fr in rs.resample(frame)]
            parts += [fr.to_ndarray().reshape(-1) for fr in rs.resample(None)]
        a, sr = np.concatenate(parts).astype("float32"), 16000
    if sr not in (8000, 12000, 16000, 24000, 48000):
        from .audio import to_16k
        a, sr = to_16k(a, sr), 16000
    sf.write(str(dst), a, sr, format="OGG", subtype="OPUS", compression_level=0.95)   # about 19 kbps: clear 16 kHz speech


def _secrets(r: Run) -> set[str]:
    """Every transcript string in the run: none of them may appear in a data-free snapshot."""
    out = set()
    files = [r.path("dataset") / "manifest.jsonl", r.path("04_scored.jsonl"), r.path("05_known_answer.jsonl"),
             r.path("06_third_ear.jsonl")]
    for p in files:
        for x in (read_jsonl(p) if p.exists() else []):
            for f in TEXT_FIELDS:
                v = x.get(f)
                if isinstance(v, str) and len(v.strip()) >= 12:
                    out.add(v.strip())
    return out


def build(r: Run, out: Path, with_data: bool = False, log=print) -> dict:
    from . import api, audiosets, handoff
    out = Path(out)
    if out.exists():
        if not (out / MARK).exists():
            raise FileExistsError(f"{out} exists and is not a curate site; choose another folder")
        shutil.rmtree(out)
    shutil.copytree(CONSOLE, out)
    (out / MARK).write_text("written by curate site; safe to delete\n")
    data = out / "data"
    data.mkdir()
    files = {}

    def put(path: str, obj) -> None:
        files[key(path)] = json.dumps(obj, ensure_ascii=False)

    put("/api/overview", api.overview(r) | {"run": f"snapshot/{r.work.name}"})
    put("/api/trust", api.trust(r))
    put("/api/training", api.training(r))
    put("/api/exports", api.exports(r))
    put("/api/batches", api.batches(r))
    put("/api/questions", audiosets.questions(r))
    put("/api/audiosets", audiosets.index(r))
    a = r.path("dataset") / "audit.json"
    put("/api/audit", json.loads(a.read_text(encoding="utf-8")) if a.exists() else {})
    opts = handoff.options(r)
    opts["bundles"] = []                                     # bundles live on the machine that built them
    put("/api/handoff", opts)
    # the hand-off builder's live summary, for every choice among the main languages
    main = [L["lang"] for L in opts["languages"] if L["accept"]["n"] >= 150]
    n = 0
    for k in range(1, len(main) + 1):
        for langs in itertools.combinations(sorted(main), k):
            for tiers, ear in itertools.product(("accept", "accept+review"), (True, False)):
                put(f"/preview/{'-'.join(langs)}_{tiers}_{int(ear)}",
                    handoff.preview(r, {"langs": list(langs), "tiers": tiers, "third_ear": ear}))
                n += 1
    log(f"  hand-off previews: {n}")

    media = {}
    if with_data:
        segs = api.segments(r)
        put("/api/segments", segs)
        put("/api/privacy", api.privacy(r))
        put("/api/decisions", {})
        for i, s in enumerate(segs, 1):
            sid = s["segment_id"]
            x = api.segment(r, sid)
            put(f"/api/segment?id={sid}", x)
            al = r.path("cache/console_align")
            import hashlib
            p = al / (hashlib.sha1(f"{sid}|{x.get('text') or ''}".encode()).hexdigest()[:20] + ".json")
            put(f"/api/align?id={sid}", json.loads(p.read_text(encoding="utf-8")) if p.exists() else
                {"error": "static", "message": "Word timing for this clip is computed by the live console (curate serve)."})
            src = api.audio_file(r, sid, "dataset")                 # the shipped, redacted version only
            if src:
                _opus(src, out / "media" / "seg" / f"{sid}.ogg")
            if i % 500 == 0:
                log(f"  segments {i}/{len(segs)}")
        for st in audiosets.SETS:
            got = audiosets.clips(r, st["id"], offset=0, limit=10 ** 9)
            put(f"/api/audioset-all?set={st['id']}", got)
            for c in got["clips"]:
                ref = audiosets.clip_audio(r, st["id"], c["id"])
                if isinstance(ref, tuple):
                    media.setdefault(st["id"], {})[c["id"]] = f"media/seg/{ref[1]}.ogg"
                elif ref:
                    rel = f"media/set/{st['id']}/{re.sub(r'[^A-Za-z0-9_.-]', '_', c['id'])}.ogg"
                    _opus(ref, out / rel)
                    media.setdefault(st["id"], {})[c["id"]] = rel
        for lang_dir in sorted(r.path("train").glob("*/evidence.json")):
            lang = lang_dir.parent.name
            for ev in ("heldout", "gold"):
                for kind in ("better", "worse"):
                    q = f"lang={lang}&eval={ev}&kind={kind}&n=8"
                    put(f"/api/training/examples?{q}", api.training_examples(r, lang, ev, kind, 8))
            for it in json.loads(lang_dir.read_text(encoding="utf-8"))["items"]:
                p = api.training_audio(r, lang, it["id"])
                if p:
                    _opus(p, out / "media" / "train" / lang / f"{it['id']}.ogg")
    put("/media-map", media)

    # no local path (it names the machine's user) in any build
    from .common import ROOT
    for local in sorted({str(r.work), str(ROOT), str(Path.home())}, key=len, reverse=True):
        for v in (local, local.replace("\\", "/"), json.dumps(local)[1:-1]):
            files = {k: b.replace(v, "") for k, b in files.items()}
    if any(re.search(r"[A-Za-z]:(\\\\|/)Users", b) for b in files.values()):
        raise RuntimeError("a local path is still in the snapshot")
    # nothing confidential leaves in a data-free build: checked, not assumed
    if not with_data:
        secrets = _secrets(r)
        for name, body in files.items():
            if INDIC.search(body):
                raise RuntimeError(f"{name}: Indic-script text in a data-free snapshot")
            hit = next((s for s in secrets if s in body), None)
            if hit:
                raise RuntimeError(f"{name}: holds a transcript from the run")
        if any(out.rglob("*.ogg")) or any(out.rglob("*.wav")):
            raise RuntimeError("audio in a data-free snapshot")
    for name, body in files.items():
        (data / f"{name}.json").write_text(body, encoding="utf-8")
    info = {"built": time.strftime("%Y-%m-%d %H:%M"), "with_data": with_data, "run": r.work.name,
            "files": len(files), "bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file())}
    # the pages learn they are a snapshot before app.js runs
    idx = out / "index.html"
    html = idx.read_text(encoding="utf-8")
    html = html.replace('<script type="module" src="app.js"></script>',
                        f'<script>window.CURATE_STATIC = {json.dumps(info)};</script>\n<script type="module" src="app.js"></script>')
    idx.write_text(html, encoding="utf-8")
    (out / "vercel.json").write_text(json.dumps({
        "cleanUrls": False,
        "headers": [{"source": "/(.*)", "headers": [{"key": "X-Content-Type-Options", "value": "nosniff"},
                                                     {"key": "Referrer-Policy", "value": "no-referrer"},
                                                     {"key": "X-Robots-Tag", "value": "noindex"}]}]}, indent=2))
    log(f"  wrote {info['files']} data files, {info['bytes'] / 2 ** 20:.1f} MB")
    return info
