"""What a training team needs beyond "validated transcripts": leak-free splits, duplicates found, a normalised training
target, sampling weights, and shards a trainer can stream.

- text_norm: one deterministic written form per transcript (NFC, native digits to ASCII, punctuation off). The raw
  Prisma text is kept beside it; teams with their own normaliser can ignore this column.
- duplicates: the same audio twice (a re-upload, a channel copied into both sides) is removed, not trained on twice.
  Found with a small spectral fingerprint, so re-encoded copies match too, not only byte-identical files.
- splits: train/dev/test are cut so no recording, no speaker and no sentence appears on two sides. Read-speech corpora
  reuse prompt sentences across speakers; a random split would put the same sentence in train and test and make the
  test score a memory test.
- weights: per-segment sampling weights that stop one language or one talkative speaker dominating a batch.
- shards: WebDataset-style .tar files (key.wav + key.json) for streaming training at scale.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from .text import INDIC_DIGITS


def text_norm(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").translate(INDIC_DIGITS)
    out = []
    for i, c in enumerate(t):
        cat = unicodedata.category(c)
        if cat.startswith(("P", "S")):
            # keep separators inside numbers: 4,500 / 12.5 stay whole
            if c in ",." and 0 < i < len(t) - 1 and t[i - 1].isdigit() and t[i + 1].isdigit():
                if c == ".":
                    out.append(c)
            else:
                out.append(" ")
        else:
            out.append(c.lower() if c.isascii() else c)
    return " ".join("".join(out).split())


def fingerprint(x: np.ndarray, sr: int = 16000, hop_s: float = 0.05, bands: int = 24, floor_db: float = 35) -> np.ndarray:
    """Log band energies over time, floored 35 dB under the loudest point and mean-removed: the floor makes faint
    noise irrelevant, the mean removal makes level irrelevant, so a quieter or re-encoded copy still matches."""
    n = int(hop_s * sr)
    frames = x[: (x.size // n) * n].reshape(-1, n)
    if frames.shape[0] < 5:
        return np.zeros((0, bands))
    spec = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2
    edges = np.geomspace(3, spec.shape[1] - 1, bands + 1).astype(int)
    e = 10 * np.log10(np.stack([spec[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])], 1) + 1e-12)
    e = np.maximum(e, e.max() - floor_db)
    return e - e.mean()


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of two fingerprints of near-equal length (1 = same audio)."""
    n = min(len(a), len(b))
    if n < 5 or abs(len(a) - len(b)) > max(3, 0.05 * n):
        return 0.0
    u, v = a[:n].ravel(), b[:n].ravel()
    if u.std() == 0 or v.std() == 0:
        return 0.0
    return float(np.corrcoef(u, v)[0, 1])


def find_duplicates(rows: list[dict], root: Path, thr: float = 0.92) -> dict[str, str]:
    """{segment_id: id of the earlier copy}. Compares only segments of near-equal length (cheap; LSH at scale)."""
    fps = {}
    for x in rows:
        a, _ = sf.read(root / x["audio_filepath"], dtype="float32")
        fps[x["segment_id"]] = (x["duration_s"], fingerprint(a))
    ids = sorted(fps, key=lambda k: fps[k][0])
    dup = {}
    for i, a in enumerate(ids):
        if a in dup:
            continue
        for b in ids[i + 1 :]:
            if fps[b][0] - fps[a][0] > 0.2:
                break
            if b not in dup and similarity(fps[a][1], fps[b][1]) >= thr:
                dup[b] = a
    return dup


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def assign_splits(rows: list[dict], dev: float = 0.05, test: float = 0.05) -> dict[str, str]:
    """Group segments linked by recording, speaker or sentence; whole groups go to one split, chosen by a stable hash."""
    uf = _UF()
    for x in rows:
        s = x["segment_id"]
        uf.union(s, "file:" + x["file_id"])
        uf.union(s, "spk:" + x["speaker_id"])
        if x.get("text_norm"):
            uf.union(s, "txt:" + x["language"] + ":" + x["text_norm"])
    # name each group by its smallest recording id, not by the union-find root: the root depends on insertion order,
    # so adding reviewed rows would otherwise move whole groups between train and test
    name = {}
    for x in rows:
        g = uf.find(x["segment_id"])
        name[g] = min(name.get(g, "\uffff"), "file:" + x["file_id"])
    out = {}
    for x in rows:
        h = int(hashlib.sha256(name[uf.find(x["segment_id"])].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        out[x["segment_id"]] = "test" if h < test else "dev" if h < test + dev else "train"
    return out


def sampling_weights(rows: list[dict], lang_power: float = 0.5, spk_power: float = 0.3) -> dict[str, float]:
    lang_h, spk_h = defaultdict(float), defaultdict(float)
    for x in rows:
        lang_h[x["language"]] += x["duration_s"]
        spk_h[x["speaker_id"]] += x["duration_s"]
    w = {x["segment_id"]: lang_h[x["language"]] ** -lang_power * spk_h[x["speaker_id"]] ** -spk_power for x in rows}
    m = np.mean(list(w.values())) if w else 1.0
    return {k: round(v / m, 4) for k, v in w.items()}


def write_shards(rows: list[dict], root: Path, out: Path, per_shard: int = 500) -> int:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i in range(0, len(rows), per_shard):
        with tarfile.open(out / f"shard-{i // per_shard:05d}.tar", "w") as tar:
            for x in rows[i : i + per_shard]:
                for name, data in ((f"{x['segment_id']}.wav", (root / x["audio_filepath"]).read_bytes()),
                                   (f"{x['segment_id']}.json", json.dumps(
                                       {k: x[k] for k in ("text", "text_norm", "language", "speaker_id", "duration_s",
                                                          "split", "sample_weight")}, ensure_ascii=False).encode())):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    info.mtime = 0                       # byte-identical shards on every rebuild
                    tar.addfile(info, io.BytesIO(data))
        n += 1
    return n


BUCKETS = (1.0, 4.0, 8.0, 12.0, 20.01)        # seconds: NeMo-style static duration buckets


def write_nemo_tarred(rows: list[dict], root: Path, out: Path, per_shard: int = 1000) -> dict:
    """NeMo tarred ASR data, one set per (language, duration bucket): audio_<k>.tar shards + tarred_audio_manifest.json.

    Batches drawn from one bucket hold clips of similar length, so less padding per batch. Lhotse reads the same
    layout through its `nemo_tarred` input. The training split only: dev and test stay as plain manifests.
    Tars are byte-identical on rebuild (fixed order, mtime 0).
    """
    import shutil
    if out.exists():
        shutil.rmtree(out)
    counts = {}
    groups: dict[tuple[str, int], list[dict]] = {}
    for x in sorted(rows, key=lambda x: x["segment_id"]):
        b = next((i for i in range(len(BUCKETS) - 1) if BUCKETS[i] <= x["duration_s"] < BUCKETS[i + 1]), None)
        if b is not None:
            groups.setdefault((x["language"], b), []).append(x)
    for (lang, b), items in sorted(groups.items()):
        d = out / lang / f"bucket{b + 1}_{BUCKETS[b]:g}-{BUCKETS[b + 1]:.0f}s"
        d.mkdir(parents=True, exist_ok=True)
        man = []
        for k in range(0, len(items), per_shard):
            with tarfile.open(d / f"audio_{k // per_shard}.tar", "w") as tar:
                for x in items[k: k + per_shard]:
                    name = f"{x['segment_id']}.wav"
                    data = (root / x["audio_filepath"]).read_bytes()
                    info = tarfile.TarInfo(name); info.size = len(data); info.mtime = 0
                    tar.addfile(info, io.BytesIO(data))
                    man.append({"audio_filepath": name, "duration": x["duration_s"], "text": x["text_norm"],
                                "lang": lang, "shard_id": k // per_shard})
        with open(d / "tarred_audio_manifest.json", "w", encoding="utf-8") as f:
            for m in man:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        counts[f"{lang}/{d.name}"] = len(man)
    return counts
