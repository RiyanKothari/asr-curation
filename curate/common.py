"""Run config, JSONL helpers and the stamp that makes every output traceable to the exact config and code."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Iterable, Iterator

import yaml

ROOT = Path(__file__).resolve().parent.parent


class Run:
    """One run of the pipeline. With shard="i/N" it owns only the files whose name hashes to i of N, in its own work
    folder: N machines run N shards with no coordination, and a final merge concatenates their manifests."""

    def __init__(self, config: str | Path = ROOT / "config.yaml", shard: str | None = None):
        self.config_path = Path(config)
        raw = self.config_path.read_bytes()
        self.cfg = yaml.safe_load(raw)
        self.config_hash = hashlib.sha256(raw).hexdigest()[:12]
        self.input_dir = (self.config_path.parent / self.cfg["input_dir"]).resolve()
        self.work = (self.config_path.parent / self.cfg["work_dir"]).resolve()
        self.shard = tuple(int(v) for v in shard.split("/")) if shard else (0, 1)
        if shard:
            self.work = self.work / f"shard-{self.shard[0]}-of-{self.shard[1]}"
        self.work.mkdir(parents=True, exist_ok=True)
        self.shared = None            # set by ingest: a batch runs in its own folder but uses the main run's caches

    def owns(self, name: str) -> bool:
        i, n = self.shard
        return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) % n == i

    def path(self, name: str) -> Path:
        if self.shared is not None and name.startswith("cache"):
            return self.shared / name
        return self.work / name

    @property
    def stamp(self) -> dict:
        return {"pipeline_version": self.cfg["version"], "config_hash": self.config_hash, "code_rev": code_rev()}


def code_rev() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "curate"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return (rev or "nogit") + ("+dirty" if dirty else "")
    except OSError:
        return "nogit"


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    n = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)                 # atomic: a crashed stage never leaves half a file behind
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
