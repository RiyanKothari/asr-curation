"""curate serve: a local page to drop in outside audio (and its transcripts) and watch it become training data.

Bound to 127.0.0.1 only: the corpus is confidential, so nothing here is reachable from another machine.
One ingest runs at a time (the GPU holds one copy of each model).

    GET  /                      the upload page
    PUT  /upload?up=ID&name=F   one file of an upload, raw body
    POST /ingest?up=ID          run `curate ingest` on that upload in the background -> {job}
    GET  /job?id=J              progress log, then the batch summary
    GET  /dataset/...           the dataset folder (review.html, dashboard.html, audio)
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .common import Run, read_jsonl

WEB = Path(__file__).parent / "web"
MAX_FILE = 2 << 30                      # 2 GiB per file
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()                 # one ingest at a time


def batch_summary(r: Run, batch: str) -> dict:
    man = r.path("dataset/manifest.jsonl")
    rows = [x for x in read_jsonl(man) if x.get("ingest_batch") == batch] if man.exists() else []
    sup = [x for x in rows if x.get("supplied_text")]
    ok = [x for x in sup if x.get("supplied_text_ok")]
    hours = Counter()
    for x in rows:
        hours[x["tier"]] += x["duration_s"] / 3600
    return {
        "segments": len(rows), "tiers": dict(Counter(x["tier"] for x in rows)),
        "hours": {k: round(v, 3) for k, v in hours.items()},
        "languages": dict(Counter(x["language"] for x in rows)),
        "reasons": dict(Counter(x["tier_reason"] for x in rows).most_common(8)),
        "supplied": {"segments": len(sup), "verified": len(ok),
                     "suspect": dict(Counter(i for x in sup if not x.get("supplied_text_ok") for i in x.get("supplied_issues") or [])),
                     "prisma_cer_vs_verified": round(sum(x["prisma_cer_vs_supplied"] * len(x["supplied_text"]) for x in ok)
                                                     / max(1, sum(len(x["supplied_text"]) for x in ok)), 4) if ok else None},
        "examples": [{k: x.get(k) for k in ("segment_id", "audio_filepath", "language", "tier", "tier_reason", "text",
                                            "prisma_text", "supplied_text", "supplied_issues", "duration_s")}
                     for x in sorted(rows, key=lambda x: x["segment_id"])[:60]],
    }


def make_handler(r: Run):
    up_root = r.path("uploads")

    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(r.work), **kw)

        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def _q(self):
            u = urlparse(self.path)
            return u.path, {k: v[0] for k, v in parse_qs(u.query).items()}

        def do_GET(self):
            path, q = self._q()
            if path in ("/", "/index.html"):
                b = (WEB / "ingest.html").read_bytes()
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
            if path == "/job":
                j = JOBS.get(q.get("id", ""))
                return self._json(j if j else {"error": "no such job"}, 200 if j else 404)
            import posixpath
            if posixpath.normpath(unquote(path)).startswith("/dataset/"):
                return super().do_GET()                    # static, from the dataset folder only
            self.send_error(404)

        def do_PUT(self):
            path, q = self._q()
            up, name = q.get("up", ""), unquote(q.get("name", ""))
            if path != "/upload" or not re.fullmatch(r"[a-f0-9]{12}", up) or not name:
                return self.send_error(400)
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_FILE:
                return self.send_error(413)
            parts = [p for p in Path(name.replace("\\", "/")).parts if p not in ("..", "/", "") and ":" not in p]
            if not parts:
                return self.send_error(400)
            dst = (up_root / up).joinpath(*parts)
            if not str(dst.resolve()).startswith(str((up_root / up).resolve())):
                return self.send_error(400)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, "wb") as f:
                left = n
                while left:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk); left -= len(chunk)
            self._json({"ok": True, "bytes": n})

        def do_POST(self):
            path, q = self._q()
            up = q.get("up", "")
            if path != "/ingest" or not re.fullmatch(r"[a-f0-9]{12}", up) or not (up_root / up).exists():
                return self.send_error(400)
            if LOCK.locked():
                return self._json({"error": "another upload is being processed; try again when it finishes"}, 409)
            jid = uuid.uuid4().hex[:10]
            JOBS[jid] = {"id": jid, "status": "running", "log": [], "report": None, "summary": None}
            lang = q.get("language") or None
            threading.Thread(target=work, args=(r, jid, up_root / up, lang), daemon=True).start()
            self._json({"job": jid})

    return H


def work(r: Run, jid: str, folder: Path, lang: str | None) -> None:
    from .ingest import ingest
    j = JOBS[jid]
    with LOCK:
        try:
            rep = ingest(r, [str(folder)], language=lang, log=lambda s: j["log"].append(str(s)))
            j["report"] = rep
            j["summary"] = batch_summary(r, rep["batch"])
            j["status"] = "done"
        except Exception as e:                  # shown on the page, never swallowed
            j["log"].append(f"failed: {type(e).__name__}: {e}")
            j["status"] = "failed"


def serve(config: str = "config.yaml", port: int = 8793) -> None:
    r = Run(config)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(r))
    print(f"curate serve: http://127.0.0.1:{port}/  (local only; work folder {r.work})", flush=True)
    httpd.serve_forever()
