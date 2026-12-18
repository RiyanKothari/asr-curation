"""curate ingest: add any outside audio (and any transcripts that come with it) to an existing dataset.

Input can be files, folders or zip archives, in any mix of formats:
    audio   wav flac mp3 ogg opus m4a aac amr wma aiff caf 3gp ... (anything ffmpeg reads, via PyAV)
    video   mp4 mkv webm mov ... (the audio track is taken)
    labels  a sidecar next to the audio with the same name: .txt (one text for the file), .srt / .vtt (timed),
            .json (a "text" field, or "segments" with start/end/text, as Whisper-style tools write);
            or a manifest anywhere in the input: .csv / .tsv / .jsonl with an audio column (path, file, audio,
            audio_filepath) and a text column (text, transcript, sentence), optionally language

What happens:
 1. Each file is decoded and stored once as a WAV under <work>/ingest/<batch>/input, with its original rate and
    channels (the probe stage measures them; a 48 kHz upload of an 8 kHz call is still found out).
 2. Copies are dropped before they cost anything: the same audio already in the corpus, by decoded-content hash, or
    re-encoded (another format or bitrate), by an acoustic fingerprint compared against files of similar length.
 3. The per-file stages (probe, segment, language ID, transcription) run on the new files alone, then their rows are
    merged into the main run, like a shard. Prisma and MMS caches are shared, so nothing is paid for twice.
 4. The global stages (labels, score, benchmark check, self-test, export, report) run again over everything, so the
    noise floors, calibration and splits see the new data. Supplied transcripts become verified labels or flagged ones.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import to_16k
from .common import Run, read_jsonl, write_jsonl
from .training import fingerprint, similarity

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".amr", ".wma", ".aiff", ".aif", ".caf",
             ".3gp", ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".mpga", ".weba"}
SIDE_EXT = (".txt", ".srt", ".vtt", ".json")
MANIFEST_EXT = {".csv", ".tsv", ".jsonl"}
PER_FILE = ["probe", "segment", "lid", "asr"]
FILES = {"probe": "00_probe.jsonl", "segment": "01_segments.jsonl", "lid": "02_lid.jsonl", "asr": "03_asr.jsonl"}


# ---------------------------------------------------------------- decoding

def decode_any(path: Path) -> tuple[np.ndarray, int, str]:
    """(samples [n, channels] float32, sample rate, decoder). libsndfile first; PyAV (ffmpeg) for the rest."""
    try:
        a, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return a, sr, "soundfile"
    except Exception:
        pass
    import av
    with av.open(str(path)) as c:
        st = next((s for s in c.streams if s.type == "audio"), None)
        if st is None:
            raise ValueError("no audio track")
        sr = st.rate or st.codec_context.sample_rate
        rs = av.AudioResampler(format="fltp", layout=st.codec_context.layout.name if st.codec_context.channels <= 2 else "mono", rate=sr)
        parts = []
        for frame in c.decode(st):
            for f in rs.resample(frame):
                parts.append(f.to_ndarray())
        for f in rs.resample(None):
            parts.append(f.to_ndarray())
    if not parts:
        raise ValueError("audio track is empty")
    a = np.concatenate(parts, axis=1).T.astype(np.float32)
    return np.clip(a, -1, 1), sr, "pyav"


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s).strip("-")[:40] or "file"


# ---------------------------------------------------------------- transcripts

def _ts(t: str) -> float:
    t = t.strip().replace(",", ".")
    parts = [float(p) for p in t.split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


def parse_timed(text: str) -> list[dict]:
    """SRT or WebVTT cues -> [{start, end, text}]."""
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = [l for l in block.split("\n") if l.strip()]
        for i, l in enumerate(lines):
            if "-->" in l:
                a, b = l.split("-->")
                body = " ".join(re.sub(r"<[^>]+>", "", x) for x in lines[i + 1:]).strip()
                if body:
                    cues.append({"start": _ts(a), "end": _ts(b.split()[0]), "text": body})
                break
    return cues


def read_sidecar(p: Path) -> dict | None:
    raw = p.read_text(encoding="utf-8-sig", errors="replace")
    if p.suffix == ".txt":
        return {"text": " ".join(raw.split())} if raw.strip() else None
    if p.suffix in (".srt", ".vtt"):
        cues = parse_timed(raw)
        return {"cues": cues} if cues else None
    if p.suffix == ".json":
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if isinstance(d, dict) and isinstance(d.get("segments"), list) and d["segments"] and "start" in d["segments"][0]:
            return {"cues": [{"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()}
                             for s in d["segments"] if s.get("text", "").strip()], "language": d.get("language")}
        if isinstance(d, dict) and isinstance(d.get("text"), str):
            return {"text": d["text"].strip(), "language": d.get("language")}
    return None


AUDIO_COLS = ("audio_filepath", "audio", "path", "file", "filename", "file_name", "wav")
TEXT_COLS = ("text", "transcript", "transcription", "sentence", "normalized_text")
LANG_COLS = ("language", "lang", "locale")


def read_manifest(p: Path) -> list[dict]:
    """A table of (audio, text[, language]) rows, whatever the column names are among the common ones."""
    raw = p.read_text(encoding="utf-8-sig", errors="replace")
    if p.suffix == ".jsonl":
        rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
    else:
        rows = list(csv.DictReader(io.StringIO(raw), delimiter="\t" if p.suffix == ".tsv" else ","))
    out = []
    for x in rows:
        k = {c.lower().strip(): v for c, v in x.items() if c}
        a = next((k[c] for c in AUDIO_COLS if k.get(c)), None)
        t = next((k[c] for c in TEXT_COLS if k.get(c)), None)
        if a and t:
            lang = next((k[c] for c in LANG_COLS if k.get(c)), None)
            out.append({"audio": str(a), "text": str(t).strip(), "language": (lang or "").split("-")[0].lower() or None})
    return out


# ---------------------------------------------------------------- collection

def collect(paths: list[str], scratch: Path) -> tuple[list[Path], list[Path]]:
    """All audio/video files and all label files under the given paths (zips extracted safely into scratch)."""
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found += [f for f in sorted(p.rglob("*")) if f.is_file()]
        elif p.suffix.lower() == ".zip":
            dest = scratch / slug(p.stem)
            with zipfile.ZipFile(p) as z:
                for m in z.infolist():
                    target = (dest / m.filename).resolve()
                    if m.is_dir() or not str(target).startswith(str(dest.resolve())):   # no path escapes
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(m) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            found += [f for f in sorted(dest.rglob("*")) if f.is_file()]
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(p)
    audio = [f for f in found if f.suffix.lower() in AUDIO_EXT]
    labels = [f for f in found if f.suffix.lower() in SIDE_EXT + tuple(MANIFEST_EXT)]
    return audio, labels


# ---------------------------------------------------------------- duplicates

class Index:
    """Every file the corpus already holds: decoded-content hash, duration, and a fingerprint of its first minute."""

    def __init__(self, r: Run):
        self.dir = r.path("ingest") / "index"; self.dir.mkdir(parents=True, exist_ok=True)
        self.p = self.dir / "index.json"
        self.items = json.loads(self.p.read_text()) if self.p.exists() else {}

    def build(self, r: Run, probes: list[dict]) -> None:
        for x in probes:
            if x["file_id"] not in self.items and Path(x["path"]).exists():
                a, sr, _ = decode_any(Path(x["path"]))
                self.add(x["file_id"], a, sr)
        self.save()

    def key(self, a: np.ndarray, sr: int) -> tuple[str, float, np.ndarray]:
        m = to_16k(a.mean(1), sr)
        h = hashlib.sha256(np.round(m * 32767).astype(np.int16).tobytes()).hexdigest()
        return h, m.size / 16000, fingerprint(m[: 16000 * 60])

    def add(self, fid: str, a: np.ndarray, sr: int) -> None:
        h, d, fp = self.key(a, sr)
        np.save(self.dir / f"{fid}.npy", fp.astype(np.float32))
        self.items[fid] = {"pcm_sha256": h, "duration_s": round(d, 3)}

    def match(self, a: np.ndarray, sr: int, thr: float = 0.92) -> tuple[str | None, str | None]:
        h, d, _ = self.key(a, sr)
        for fid, it in self.items.items():
            if it["pcm_sha256"] == h:
                return fid, "same_audio"
        near = [fid for fid, it in self.items.items() if abs(it["duration_s"] - d) <= max(1.0, 0.01 * d)]
        if not near:
            return None, None
        # a codec shifts the audio by a few ms (MP3 adds ~30 ms of encoder delay), so try small shifts both ways
        m = to_16k(a.mean(1), sr)
        shifted = [fingerprint(m[s: s + 16000 * 60]) for s in range(0, 800, 160)]
        for fid in near:
            ref = np.load(self.dir / f"{fid}.npy")
            best = max(similarity(f[i:], ref) if i >= 0 else similarity(f, ref[-i:])
                       for f in shifted for i in range(-2, 3))
            if best >= thr:
                return fid, "re_encoded_copy"
        return None, None

    def save(self) -> None:
        self.p.write_text(json.dumps(self.items, indent=0))


# ---------------------------------------------------------------- the command

def ingest(r: Run, paths: list[str], language: str | None = None, run_global: bool = True,
           stop: str = "report", log=print) -> dict:
    batch = time.strftime("%Y%m%d-%H%M%S")
    k = 1
    while (r.path("ingest") / batch).exists():           # two batches in one second must not share a folder
        batch = f"{time.strftime('%Y%m%d-%H%M%S')}-{k}"; k += 1
    bdir = r.path("ingest") / batch
    inp = bdir / "input"; inp.mkdir(parents=True, exist_ok=True)
    audio, label_files = collect(paths, bdir / "unzipped")
    log(f"ingest {batch}: {len(audio)} audio/video file(s), {len(label_files)} label file(s)")

    idx = Index(r)
    main_probe = r.path("00_probe.jsonl")
    if main_probe.exists():
        idx.build(r, list(read_jsonl(main_probe)))

    manifest_rows = [m for f in label_files if f.suffix.lower() in MANIFEST_EXT for m in read_manifest(f)]
    by_name = {}
    for m in manifest_rows:
        by_name[Path(m["audio"]).name.lower()] = m
        by_name.setdefault(Path(m["audio"]).stem.lower(), m)
    report = {"batch": batch, "files": [], "transcripts": 0}
    supplied = []
    for f in audio:
        entry = {"source": str(f)}
        try:
            a, sr, how = decode_any(f)
        except Exception as e:
            entry |= {"status": "unreadable", "error": str(e)[:200]}
            report["files"].append(entry); log(f"  {f.name}: unreadable ({e})"); continue
        if a.shape[0] < int(0.3 * sr) or not np.any(a):     # nothing to hear: no segment could come of it
            entry |= {"status": "empty", "duration_s": round(a.shape[0] / max(sr, 1), 2)}
            report["files"].append(entry); log(f"  {f.name}: skipped, no audio in it"); continue
        if a.shape[1] > 2:                                  # surround or multi-mic: keep a mono mix, say so
            entry["downmixed_from_channels"] = int(a.shape[1]); a = a.mean(1, keepdims=True)
        dup, how_dup = idx.match(a, sr)
        if dup:
            entry |= {"status": "duplicate", "duplicate_of": dup, "match": how_dup}
            report["files"].append(entry); log(f"  {f.name}: skipped, {how_dup} of {dup}"); continue
        h = hashlib.sha256(a.tobytes()).hexdigest()[:8]
        fid = f"ext_{slug(f.stem)}_{h}"
        sf.write(inp / f"{fid}.wav", a, sr, subtype="PCM_16")
        idx.add(fid, a, sr)
        entry |= {"status": "added", "file_id": fid, "decoder": how, "sample_rate": sr, "channels": int(a.shape[1]),
                  "duration_s": round(a.shape[0] / sr, 2)}
        # its transcript: a sidecar with the same stem, else a manifest row naming it
        s = None
        for ext in SIDE_EXT:
            side = f.with_suffix(ext)
            if side.exists() and side != f:
                s = read_sidecar(side)
                if s:
                    s["source"] = side.name; break
        if s is None:
            m = by_name.get(f.name.lower()) or by_name.get(f.stem.lower())
            if m:
                s = {"text": m["text"], "language": m.get("language"), "source": "manifest"}
        if s:
            s |= {"file_id": fid, "batch": batch}
            s["language"] = s.get("language") or language
            supplied.append(s); report["transcripts"] += 1
            entry["transcript"] = s["source"]
        report["files"].append(entry)
        log(f"  {f.name}: added as {fid} ({how}, {sr} Hz, {a.shape[1]} ch, {a.shape[0] / sr:.1f} s)"
            + (f", transcript from {s['source']}" if s else ""))
    idx.save()
    sp = r.path("supplied.jsonl")
    old = {x["file_id"]: x for x in read_jsonl(sp)} if sp.exists() else {}
    old.update({x["file_id"]: x for x in supplied})
    write_jsonl(sp, list(old.values()))
    (bdir / "ingest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    added = [e["file_id"] for e in report["files"] if e.get("status") == "added"]
    if not added:
        log("nothing new to process")
        return report
    # per-file stages on the new files only, in the batch folder, with the main run's caches
    import importlib
    sub = Run(r.config_path)
    sub.input_dir, sub.work, sub.shared = inp, bdir, r.work
    for name in PER_FILE:
        t = time.time()
        rows = importlib.import_module(f"curate.{name}").run(sub)
        log(f"== {name} (new files): {len(rows)} rows in {time.time() - t:.0f}s")
    merge_batch(r, bdir, set(added))
    report["segments"] = sum(1 for _ in read_jsonl(bdir / FILES["asr"]))
    if run_global:
        from .cli import STAGES
        for name in STAGES[STAGES.index("labels"): STAGES.index(stop) + 1]:
            t = time.time()
            rows = importlib.import_module(f"curate.{name}").run(r)
            log(f"== {name}: {len(rows)} rows in {time.time() - t:.0f}s")
    (bdir / "ingest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def merge_batch(r: Run, bdir: Path, file_ids: set[str]) -> None:
    """Fold a batch's per-file rows into the main run's files (rows of the same files are replaced, never doubled)."""
    rel = bdir.relative_to(r.work).as_posix()
    for name in FILES.values():
        main = r.path(name)
        rows = [x for x in read_jsonl(main) if x.get("file_id") not in file_ids] if main.exists() else []
        for x in read_jsonl(bdir / name):
            if "audio_path" in x:
                x["audio_path"] = f"{rel}/{x['audio_path']}"
            x["ingest_batch"] = bdir.name
            rows.append(x)
        rows.sort(key=lambda x: x.get("segment_id") or x.get("file_id"))
        write_jsonl(main, rows)
