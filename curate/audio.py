"""Reading any WAV the corpus throws at us, and measuring what is really in it.

The sample mixes 16/44.1/48 kHz, 16- and 24-bit, mono and stereo. A file's header is not the truth about it: most
"48 kHz" files here carry almost nothing above 4 kHz, i.e. telephone audio stored at a high rate. So every file is
measured, not trusted.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


@dataclass
class ChannelStats:
    channel: int
    rms_dbfs: float
    peak: float
    clipped_frac: float          # share of samples at or near full scale
    dead: bool                   # digital silence or near it for the whole file
    bandwidth_hz: float          # frequency under which 99% of the speech-band energy sits
    speech_frac: float = 0.0     # filled by segmentation


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load(path: str | Path) -> tuple[np.ndarray, int, str]:
    """(samples [n, channels] float32 in -1..1, sample rate, subtype like PCM_16)."""
    info = sf.info(str(path))
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return a, sr, info.subtype


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR:
        return x.astype(np.float32)
    g = np.gcd(sr, TARGET_SR)
    return resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)


def bandwidth(x: np.ndarray, sr: int, floor_db: float = -65, max_frames: int = 400) -> float:
    """Effective bandwidth: the highest 250 Hz band whose long-term level is within floor_db of the speech peak.

    A recording made at 16 kHz and saved at 48 kHz has nothing above ~8 kHz; a phone call nothing above ~3.4-4 kHz.
    (A "99% of energy" rule does not work: even full-band speech keeps 99% of its energy under 4 kHz.)
    Frames are taken evenly across the whole file and silent ones skipped, so a quiet opening does not hide the rest.
    """
    n = 2048
    starts = np.linspace(0, max(0, x.size - n), num=min(max_frames, max(1, x.size // n))).astype(int)
    spec, used = np.zeros(n // 2 + 1), 0
    win = np.hanning(n)
    for s in starts:
        fr = x[s : s + n]
        if fr.size < n or np.sqrt(np.mean(fr**2)) < 1e-3:
            continue
        spec += np.abs(np.fft.rfft(fr * win)) ** 2
        used += 1
    if not used:
        return 0.0
    f = np.fft.rfftfreq(n, 1 / sr)
    db = 10 * np.log10(spec / used + 1e-20)
    db -= db[(f > 200) & (f < 1500)].max()
    top = 0.0
    for lo in np.arange(250, sr / 2, 250):
        band = (f >= lo) & (f < lo + 250)
        if band.any() and db[band].mean() > floor_db:
            top = float(lo + 250)
    return min(top, sr / 2)


def channel_stats(x: np.ndarray, sr: int, ch: int) -> ChannelStats:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return ChannelStats(
        channel=ch,
        rms_dbfs=round(20 * np.log10(rms + 1e-12), 1),
        peak=round(peak, 3),
        clipped_frac=round(float(np.mean(np.abs(x) >= 0.999)), 5),
        dead=rms < 10 ** (-70 / 20),
        bandwidth_hz=round(bandwidth(x, sr)),
    )


def snr_db(x: np.ndarray, sr: int = TARGET_SR, frame_s: float = 0.02) -> float:
    """Rough SNR: loud frames (speech) against quiet frames (noise floor) of the same clip."""
    n = int(frame_s * sr)
    if x.size < n * 10:
        return float("nan")
    e = np.array([np.mean(x[i : i + n] ** 2) for i in range(0, x.size - n, n)]) + 1e-12
    e.sort()
    noise = e[: max(1, len(e) // 10)].mean()
    speech = e[-max(1, len(e) // 2):].mean()
    return round(float(10 * np.log10(speech / noise)), 1)
