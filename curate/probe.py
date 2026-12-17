"""Stage 0: measure every file before touching it, and pick how it will be segmented.

Routes:
  stereo_split   two channels that carry different signals: each channel is one speaker (exact, free diarization)
  stereo_dup     two channels that are copies: treat as mono
  mono_diarize   one channel holding a long conversation: voice activity + speaker clustering
  clip           a short file that is already an utterance: trim silence only
A dead channel (digital silence) is dropped with a flag instead of producing empty segments.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .audio import channel_stats, load, sha256
from .common import Run, write_jsonl


def probe_file(path: Path, cfg: dict) -> dict:
    a, sr, subtype = load(path)
    dur = a.shape[0] / sr
    stats = [channel_stats(a[:, c], sr, c) for c in range(a.shape[1])]
    live = [s.channel for s in stats if not s.dead]
    flags: list[str] = []
    corr = None
    if a.shape[1] == 2 and len(live) == 2:
        n = min(a.shape[0], sr * 120)
        l, r = a[:n, 0], a[:n, 1]
        corr = float(np.corrcoef(l, r)[0, 1]) if l.std() > 0 and r.std() > 0 else 0.0
    for s in stats:
        if s.dead:
            flags.append(f"dead_channel_{s.channel}")
        if s.clipped_frac > 1e-4:
            flags.append(f"clipping_ch{s.channel}")
        if s.rms_dbfs < -35 and not s.dead:
            flags.append(f"very_quiet_ch{s.channel}")
    bw = max((s.bandwidth_hz for s in stats if not s.dead), default=0)
    if 0 < bw < cfg["probe"]["narrowband_hz"]:
        flags.append("telephone_band")                       # whatever the header says
    elif bw and bw < sr / 2 - cfg["probe"]["upsampled_margin_hz"]:
        flags.append(f"band_limited_{bw / 1000:g}khz_in_{sr // 1000}k_file")   # resampled up, or a lossy codec cut it

    if not live:
        route = "empty"
    elif len(live) == 2 and corr is not None and corr < 0.5:
        route = "stereo_split"
    elif dur > cfg["segment"]["long_file_s"]:
        route = "mono_diarize"
    else:
        route = "clip"
    if len(live) == 2 and route != "stereo_split":
        flags.append("stereo_duplicate")

    return {
        "file_id": path.stem,
        "path": str(path),
        "sha256": sha256(path),
        "sample_rate": sr,
        "subtype": subtype,
        "channels": a.shape[1],
        "live_channels": live,
        "duration_s": round(dur, 3),
        "effective_bandwidth_hz": bw,
        "channel_correlation": None if corr is None else round(corr, 3),
        "route": route,
        "flags": flags,
        "channel_stats": [asdict(s) for s in stats],
    }


def run(r: Run) -> list[dict]:
    files = [f for f in sorted(r.input_dir.glob("*.wav")) if r.owns(f.name)]
    rows = []
    for i, f in enumerate(files, 1):
        rows.append(probe_file(f, r.cfg) | r.stamp)
        print(f"probe {i}/{len(files)} {f.name} -> {rows[-1]['route']} {rows[-1]['flags']}", flush=True)
    write_jsonl(r.path("00_probe.jsonl"), rows)
    return rows
