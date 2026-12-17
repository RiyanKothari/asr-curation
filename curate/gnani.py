"""Gnani Prisma (speech-to-text) and Timbre (text-to-speech) clients, with a disk cache.

Adapted from Diapason (github.com/RiyanKothari/diapason). The cache is keyed by the exact audio bytes and language,
so a rerun never pays twice and always returns the same text: the run is reproducible even though the API is not
under our control.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import wave
from pathlib import Path

import httpx
import numpy as np

BASE = "https://api.vachana.ai"
RETRY_STATUS = {429, 500, 502, 503, 504, 530}


class GnaniError(RuntimeError):
    pass


def load_env(path: Path) -> None:
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v)


def wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def read_wav_bytes(b: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(b), "rb") as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    return (x.reshape(-1, ch).mean(1) if ch > 1 else x), sr


def _post(client: httpx.Client, url: str, attempts: int = 8, **kw) -> httpx.Response:
    i = 0
    while True:
        try:
            resp = client.post(url, **kw)
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout, httpx.RemoteProtocolError):
            if i == attempts - 1:
                raise
            time.sleep(min(30, 1.0 * 2**i)); i += 1
            continue
        if resp.status_code == 429 and "1 active request" in resp.text:   # one request per key: a queue, poll it
            time.sleep(0.15)
            continue
        if resp.status_code not in RETRY_STATUS or i == attempts - 1:
            return resp
        time.sleep(min(30, 1.0 * 2**i)); i += 1   # 1, 2, 4, 8, 16, 30, 30 s: rides out ~2 min of gateway errors


def _check(resp: httpx.Response) -> None:
    if resp.status_code != 200:
        raise GnaniError(f"HTTP {resp.status_code} {resp.text[:200]}")


class Prisma:
    def __init__(self, cache_dir: Path, timeout: float = 60):
        self.key = os.environ.get("GNANI_API_KEY") or ""
        if not self.key:
            raise GnaniError("GNANI_API_KEY is not set")
        self.http = httpx.Client(timeout=timeout)
        self.cache = Path(cache_dir); self.cache.mkdir(parents=True, exist_ok=True)
        self.calls = self.hits = 0
        self.seconds = 0.0

    def transcribe(self, x: np.ndarray, sr: int, lang: str) -> dict:
        body = wav_bytes(x, sr)
        key = hashlib.sha256(body + lang.encode()).hexdigest()[:24]
        p = self.cache / f"{key}.json"
        if p.exists():
            self.hits += 1
            return json.loads(p.read_text(encoding="utf-8"))
        resp = _post(self.http, f"{BASE}/stt/v3", headers={"X-API-Key-ID": self.key},
                     files={"audio_file": ("audio.wav", body, "audio/wav")},
                     data={"language_code": lang, "format": "verbatim"})
        _check(resp)
        out = resp.json()
        self.calls += 1
        self.seconds += x.size / sr
        p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out


class Timbre:
    def __init__(self, cache_dir: Path, timeout: float = 60):
        self.key = os.environ.get("GNANI_API_KEY") or ""
        self.http = httpx.Client(timeout=timeout)
        self.cache = Path(cache_dir); self.cache.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, lang: str, voice: str = "Shivani", model: str = "timbre-v3.0", sr: int = 16000):
        body = {"text": text, "voice": voice, "model": model, "language": lang, "speed": 1.0,
                "audio_config": {"container": "wav", "encoding": "linear_pcm", "sample_rate": sr, "num_channels": 1,
                                 "sample_width": 2}}
        key = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
        p = self.cache / f"{key}.wav"
        if not p.exists():
            resp = _post(self.http, f"{BASE}/api/v1/tts/inference",
                         headers={"X-API-Key-ID": self.key, "Content-Type": "application/json"}, json=body)
            _check(resp)
            p.write_bytes(resp.content)
        return read_wav_bytes(p.read_bytes())
