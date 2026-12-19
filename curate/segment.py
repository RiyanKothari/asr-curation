"""Stage 1: long recordings in, single-channel single-speaker utterances out.

- stereo_split: each channel is one party of the call, so the channel IS the speaker label. Where the other
  channel is speaking at a similar level at the same time, the stretch is marked as overlap (crosstalk).
- mono_diarize: voice activity (Silero) finds speech; ECAPA speaker embeddings over 1.5 s windows are clustered
  to say who speaks when; windows that sit between two speakers are marked as possible overlap.
- clip: already an utterance; only leading and trailing silence is trimmed.

Utterances are cut at pauses, kept between min_seg_s and max_seg_s, and never cross a speaker change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
import torch

from .audio import TARGET_SR, load, snr_db, to_16k
from .common import Run, read_jsonl, write_jsonl

_vad = None
_spk = None


def vad_model():
    global _vad
    if _vad is None:
        from silero_vad import load_silero_vad
        _vad = load_silero_vad()
    return _vad


def speaker_model():
    global _spk
    if _spk is None:
        from speechbrain.inference.speaker import EncoderClassifier
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        _spk = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="models/spkrec-ecapa",
                                              run_opts={"device": dev})
    return _spk


def speech_regions(x: np.ndarray, sc: dict) -> list[tuple[float, float]]:
    from silero_vad import get_speech_timestamps
    ts = get_speech_timestamps(torch.from_numpy(x), vad_model(), threshold=sc["vad_threshold"], sampling_rate=TARGET_SR,
                               min_speech_duration_ms=int(sc["min_speech_s"] * 1000),
                               min_silence_duration_ms=int(sc["min_silence_s"] * 1000), return_seconds=True)
    return [(float(t["start"]), float(t["end"])) for t in ts]


@dataclass
class Turn:
    start: float
    end: float
    speaker: str
    overlap_s: float = 0.0
    notes: list[str] = field(default_factory=list)


def split_long(x: np.ndarray, start: float, end: float, max_s: float) -> list[tuple[float, float]]:
    """Cut a stretch longer than max_s at its quietest 100 ms points, so cuts land between words."""
    out = []
    while end - start > max_s:
        lo, hi = start + max_s * 0.5, start + max_s
        a, b = int(lo * TARGET_SR), int(hi * TARGET_SR)
        w = int(0.1 * TARGET_SR)
        seg = x[a:b]
        e = np.convolve(seg**2, np.ones(w) / w, mode="valid") if seg.size > w else np.array([0.0])
        cut = lo + int(np.argmin(e) + w // 2) / TARGET_SR
        out.append((start, cut))
        start = cut
    out.append((start, end))
    return out


def build_utterances(x: np.ndarray, regions: list[Turn], sc: dict, join_gap: float = 0.6) -> list[Turn]:
    """Join a speaker's regions separated by short pauses, cap length, drop fragments too short to train on."""
    utts: list[Turn] = []
    for t in regions:
        last = utts[-1] if utts else None
        if last and last.speaker == t.speaker and t.start - last.end <= join_gap and t.end - last.start <= sc["max_seg_s"]:
            last.end = t.end
            last.overlap_s += t.overlap_s
            continue
        utts.append(Turn(t.start, t.end, t.speaker, t.overlap_s))
    out = []
    for u in utts:
        for s, e in split_long(x, u.start, u.end, sc["max_seg_s"]):
            share = u.overlap_s * (e - s) / max(u.end - u.start, 1e-6)
            out.append(Turn(s, e, u.speaker, share))
    return [u for u in out if u.end - u.start >= sc["min_seg_s"]]


def frame_activity(regions: list[tuple[float, float]], n: int, hop: float) -> np.ndarray:
    act = np.zeros(n, bool)
    for s, e in regions:
        act[int(s / hop) : int(np.ceil(e / hop))] = True
    return act


def stereo_turns(chans: dict[int, np.ndarray], fid: str, sc: dict) -> dict[int, list[Turn]]:
    hop = 0.02
    n = max(x.size for x in chans.values()) // int(hop * TARGET_SR) + 1
    regs = {c: speech_regions(x, sc) for c, x in chans.items()}
    act = {c: frame_activity(r, n, hop) for c, r in regs.items()}
    lvl = {}
    for c, x in chans.items():
        k = int(hop * TARGET_SR)
        m = x[: (x.size // k) * k].reshape(-1, k)
        e = 10 * np.log10(np.mean(m**2, axis=1) + 1e-12)
        lvl[c] = np.pad(e, (0, n - e.size), constant_values=-120)
    out = {}
    for c in chans:
        others = [o for o in chans if o != c]
        turns = []
        for s, e in regs[c]:
            a, b = int(s / hop), int(np.ceil(e / hop))
            ov = np.zeros(b - a, bool)
            for o in others:
                # the other party is talking too, and loud enough to be heard on this channel's clip
                ov |= act[o][a:b] & (lvl[o][a:b] > lvl[c][a:b] - sc["crosstalk_ratio_db"])
            turns.append(Turn(s, e, f"{fid}_ch{c}", float(ov.sum() * hop)))
        out[c] = turns
    return out


def _binarized(A: np.ndarray, p: int) -> np.ndarray:
    """Keep each window's p most similar neighbours (1) and drop the rest (0), symmetrised."""
    B = np.zeros_like(A)
    np.put_along_axis(B, np.argsort(-A, axis=1)[:, :p], 1.0, axis=1)
    return (B + B.T) / 2


def _laplacian_eig(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.linalg.eigh(np.diag(B.sum(1)) - B)


def nme_sc(E: np.ndarray, max_spk: int = 8, est_n: int = 1000, seed: int = 0, min_spk: int = 1) -> np.ndarray:
    """How many voices, and which window is whose, from the similarity structure of the whole recording rather than a
    distance threshold: spectral clustering with the normalised maximum eigengap (Park et al., 2019, NME-SC).
    For each neighbourhood size p, the graph keeping each window's p nearest windows is built; the eigengap of its
    Laplacian says how many groups it falls into, and p is chosen where the largest gap is clearest relative to p.
    The count is estimated on at most `est_n` windows (a 30-minute call has 2,400); the partition uses them all.
    `min_spk`: a conversation has at least two parties, so an estimate of fewer is raised to it (without the floor,
    3 of 48 test calls had their two voices merged into one; searching for the gap from two up instead found 7 voices
    in one development call; docs/V2.md section 18)."""
    from sklearn.cluster import KMeans
    n = len(E)
    if n < 6:
        return np.zeros(n, int)
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(n, est_n, replace=False)) if n > est_n else np.arange(n)
    A = np.clip(E[sub] @ E[sub].T, 0, None)
    m = len(sub)
    best = None
    for p in sorted({int(v) for v in np.linspace(2, max(3, m // 4), 20)}):
        lam, _ = _laplacian_eig(_binarized(A, p))
        gaps = np.diff(lam[: max_spk + 1])
        g = gaps.max() / (lam[-1] + 1e-10)
        if best is None or p / max(g, 1e-10) < best[0]:
            best = (p / max(g, 1e-10), p, int(gaps.argmax()) + 1)
    _, p, k = best
    k = max(k, min_spk)
    if k == 1:
        return np.zeros(n, int)
    A = np.clip(E @ E.T, 0, None)
    _, vec = _laplacian_eig(_binarized(A, max(2, round(p * n / m))))
    return KMeans(k, n_init=10, random_state=seed).fit_predict(vec[:, :k])


def mono_turns(x: np.ndarray, fid: str, sc: dict) -> list[Turn]:
    from sklearn.cluster import AgglomerativeClustering
    regs = speech_regions(x, sc)
    if not regs:
        return []
    win, step = 1.5, 0.75
    wins = []
    for s, e in regs:
        t = s
        while t < e:
            wins.append((t, min(t + win, e)))
            t += step
    wins = [w for w in wins if w[1] - w[0] >= 0.5]
    if len(wins) < 2:
        return [Turn(s, e, f"{fid}_spk0") for s, e in regs]
    model = speaker_model()
    embs = []
    for i in range(0, len(wins), 64):
        batch = wins[i : i + 64]
        L = int(win * TARGET_SR)
        arr = np.zeros((len(batch), L), np.float32)
        lens = []
        for j, (s, e) in enumerate(batch):
            seg = x[int(s * TARGET_SR) : int(e * TARGET_SR)][:L]
            arr[j, : seg.size] = seg
            lens.append(seg.size / L)
        with torch.no_grad():
            em = model.encode_batch(torch.from_numpy(arr), torch.tensor(lens)).squeeze(1).cpu().numpy()
        embs.append(em)
    E = np.concatenate(embs)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    if sc.get("spk_cluster") == "nme_sc":
        labels = nme_sc(E, sc.get("spk_max", 8), min_spk=sc.get("spk_min", 1))
    else:
        labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                         distance_threshold=sc["spk_threshold"]).fit_predict(E)
    # tiny clusters (< 3% of windows) are usually noise or overlap: fold them into the nearest big one
    ids, counts = np.unique(labels, return_counts=True)
    big = ids[counts >= max(3, 0.03 * len(labels))] if (counts >= max(3, 0.03 * len(labels))).any() else ids[[counts.argmax()]]
    cent = {k: E[labels == k].mean(0) for k in big}
    cent = {k: v / np.linalg.norm(v) for k, v in cent.items()}
    # second pass on cluster centres: a voice split by window-level noise into several clusters is joined back.
    # Measured on two-speaker calls with known turns (tools/seg_bench.py): centres of one person sit 0.2-0.45 apart,
    # of two people mostly above 0.45.
    size = {k: int(np.sum(labels == k)) for k in cent}
    while sc.get("spk_merge") and len(cent) > 1:
        ks = list(cent)
        C = np.stack([cent[k] for k in ks])
        D = 1 - C @ C.T
        np.fill_diagonal(D, 9)
        i, j = np.unravel_index(D.argmin(), D.shape)
        if D[i, j] >= sc["spk_merge"]:
            break
        a, b = ks[i], ks[j]
        v = cent[a] * size[a] + cent[b] * size[b]
        cent[a], size[a] = v / np.linalg.norm(v), size[a] + size[b]
        del cent[b]
    keys = list(cent)
    C = np.stack([cent[k] for k in keys])
    sims = E @ C.T
    lab = np.array([keys[i] for i in sims.argmax(1)])
    srt = np.sort(sims, axis=1)
    ambiguous = (srt[:, -1] - srt[:, -2] < 0.05) if len(keys) > 1 else np.zeros(len(E), bool)
    remap = {k: i for i, k in enumerate(sorted(keys, key=lambda k: -np.sum(lab == k)))}
    # each window votes for its centre 0.75 s; turns are runs of one speaker inside a speech region
    turns: list[Turn] = []
    for (s, e), l, amb in zip(wins, lab, ambiguous):
        spk = f"{fid}_spk{remap[l]}"
        a = s if not turns or turns[-1].end < s else turns[-1].end
        b = min(e, s + step) if e - s > step else e
        if b <= a:
            continue
        if turns and turns[-1].speaker == spk and a - turns[-1].end < 0.05:
            turns[-1].end = b
            turns[-1].overlap_s += (b - a) if amb else 0
        else:
            turns.append(Turn(a, b, spk, (b - a) if amb else 0))
    return turns


def cut(x: np.ndarray, t: Turn, pad: float) -> tuple[np.ndarray, float, float]:
    a = max(0, int((t.start - pad) * TARGET_SR))
    b = min(x.size, int((t.end + pad) * TARGET_SR))
    return x[a:b], a / TARGET_SR, b / TARGET_SR


def run(r: Run) -> list[dict]:
    sc = r.cfg["segment"]
    seg_dir = r.path("segments")
    seg_dir.mkdir(exist_ok=True)
    rows = []
    probes = list(read_jsonl(r.path("00_probe.jsonl")))
    for i, p in enumerate(probes, 1):
        if p["route"] == "empty":
            continue
        a, sr, _ = load(p["path"])
        chans = {c: to_16k(a[:, c], sr) for c in p["live_channels"]}
        if p["route"] == "stereo_split":
            per = stereo_turns(chans, p["file_id"], sc)
            plan = [(c, build_utterances(chans[c], per[c], sc)) for c in per]
        else:
            c = p["live_channels"][0]
            x = chans[c]
            if p["route"] == "mono_diarize":
                plan = [(c, build_utterances(x, mono_turns(x, p["file_id"], sc), sc))]
            else:
                regs = speech_regions(x, sc)
                plan = [(c, [Turn(regs[0][0], regs[-1][1], f"{p['file_id']}_spk0")] if regs else [])]
        n0 = len(rows)
        for c, utts in plan:
            x = chans[c]
            for k, u in enumerate(utts):
                seg, t0, t1 = cut(x, u, sc["pad_s"])
                sid = f"{p['file_id']}_c{c}_{k:04d}"
                out = seg_dir / f"{sid}.wav"
                sf.write(out, seg, TARGET_SR, subtype="PCM_16")
                dur = seg.size / TARGET_SR
                rows.append({
                    "segment_id": sid, "file_id": p["file_id"], "audio_path": str(out.relative_to(r.work)),
                    "source_path": p["path"], "source_sha256": p["sha256"], "route": p["route"], "channel": c,
                    "speaker_id": u.speaker, "start_s": round(t0, 3), "end_s": round(t1, 3),
                    "duration_s": round(dur, 3), "sample_rate": TARGET_SR, "orig_sample_rate": p["sample_rate"],
                    "effective_bandwidth_hz": p["effective_bandwidth_hz"],
                    # stereo: measured crosstalk from the other party's channel. mono: we cannot see overlap directly;
                    # what we measure is how unsure the speaker clustering was (windows between two voices)
                    "overlap_frac": round(min(1.0, u.overlap_s / max(u.end - u.start, 1e-6)), 3) if p["route"] == "stereo_split" else 0.0,
                    "speaker_ambiguity": round(min(1.0, u.overlap_s / max(u.end - u.start, 1e-6)), 3) if p["route"] == "mono_diarize" else 0.0,
                    "snr_db": snr_db(seg), "rms_dbfs": round(float(20 * np.log10(np.sqrt(np.mean(seg**2)) + 1e-12)), 1),
                    "clipped_frac": round(float(np.mean(np.abs(seg) >= 0.999)), 5),
                    "source_flags": p["flags"],
                } | r.stamp)
        print(f"segment {i}/{len(probes)} {p['file_id']} {p['route']}: {len(rows) - n0} utterances", flush=True)
    write_jsonl(r.path("01_segments.jsonl"), rows)
    return rows
