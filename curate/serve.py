"""curate serve: a local page to drop in outside audio (and its transcripts) and watch it become training data.

Bound to 127.0.0.1 only: the corpus is confidential, so nothing here is reachable from another machine.
One ingest runs at a time (the GPU holds one copy of each model).

    GET  /                      the console (curate/web/console): overview, segments, review, ingest, trust, outputs
    GET  /api/...               JSON views of the run (curate/api.py); POST /api/decide, /api/apply for review
    GET  /api/audio?id=&v=      a segment's audio: v=original (as recorded) or dataset (what ships, redacted)
    PUT  /upload?up=ID&name=F   one file of an upload, raw body
    POST /ingest?up=ID          run `curate ingest` on that upload in the background -> {job}
    GET  /job?id=J              progress log, then the batch summary
    GET  /dataset/...           the dataset folder (review.html, dashboard.html, audio)
    GET  /api/handoff           what can be handed to a model; POST /api/handoff/{preview,build,train}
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
CONSOLE = WEB / "console"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".woff2": "font/woff2", ".svg": "image/svg+xml", ".txt": "text/plain; charset=utf-8"}
MAX_FILE = 2 << 30                      # 2 GiB per file
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()                 # one ingest at a time
PASSWORD = ""                           # set (CURATE_PASSWORD) only to share the console through a tunnel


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

        def _foreign(self) -> bool:
            """True for a request another site could have sent: a wrong Host (DNS rebinding) or a foreign Origin.
            Shared through a tunnel (CURATE_PASSWORD set), any Host is allowed but the Origin must be the console's own."""
            host = (self.headers.get("Host") or "").split(":")[0]
            origin = self.headers.get("Origin")
            if PASSWORD:
                return bool(origin) and origin not in (f"https://{self.headers.get('Host')}", f"http://{self.headers.get('Host')}")
            if host not in ("127.0.0.1", "localhost"):
                return True
            if origin and not re.fullmatch(r"http://(127\.0\.0\.1|localhost)(:\d+)?", origin):
                return True
            return False

        def _gate(self) -> bool:
            """True if the request was refused (and answered). Shared, every request needs the password (HTTP Basic:
            the browser asks once, then sends it with every page, fetch and audio request)."""
            if PASSWORD:
                import base64
                import hmac
                got = self.headers.get("Authorization") or ""
                try:
                    pw = base64.b64decode(got[6:]).decode().split(":", 1)[1] if got.startswith("Basic ") else ""
                except Exception:
                    pw = ""
                if not hmac.compare_digest(pw.encode(), PASSWORD.encode()):
                    self.send_response(401)
                    self.send_header("WWW-Authenticate", 'Basic realm="curate console", charset="UTF-8"')
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return True
            if self._foreign():
                self.send_error(403)
                return True
            return False

        def _q(self):
            u = urlparse(self.path)
            return u.path, {k: v[0] for k, v in parse_qs(u.query).items()}

        def _bytes(self, b: bytes, ctype: str, code: int = 200, extra: dict | None = None):
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b)

        def _file(self, p: Path, ctype: str):
            """A file with HTTP range support, so the audio player can seek."""
            size = p.stat().st_size
            rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if rng and (rng.group(1) or rng.group(2)):
                a = int(rng.group(1)) if rng.group(1) else size - int(rng.group(2))
                b = int(rng.group(2)) if rng.group(1) and rng.group(2) else size - 1
                a, b = max(0, a), min(b, size - 1)
                if a > b:
                    return self._bytes(b"", ctype, 416, {"Content-Range": f"bytes */{size}"})
                with open(p, "rb") as f:
                    f.seek(a); data = f.read(b - a + 1)
                return self._bytes(data, ctype, 206, {"Content-Range": f"bytes {a}-{b}/{size}", "Accept-Ranges": "bytes"})
            return self._bytes(p.read_bytes(), ctype, 200, {"Accept-Ranges": "bytes"})

        def _api_get(self, path, q):
            from . import api
            sid = q.get("id", "")
            if path == "/api/overview":
                return self._json(api.overview(r))
            if path == "/api/segments":
                return self._json(api.segments(r))
            if path == "/api/segment":
                x = api.segment(r, sid)
                return self._json(x if x else {"error": "no such segment"}, 200 if x else 404)
            if path == "/api/align":
                running = any(j.get("status") == "running" for j in JOBS.values())
                return self._json(api.align(r, sid, LOCK, running))
            if path == "/api/audio":
                p = api.audio_file(r, sid, q.get("v", "dataset"))
                return self._file(p, "audio/wav") if p else self.send_error(404)
            if path == "/api/trust":
                return self._json(api.trust(r))
            if path == "/api/training":
                return self._json(api.training(r))
            if path == "/api/training/examples":
                return self._json(api.training_examples(r, q.get("lang", ""), q.get("eval", "heldout"), q.get("kind", "better"),
                                                        min(int(q.get("n", 12) or 12), 50), q.get("bundle") or None))
            if path == "/api/training/audio":
                p = api.training_audio(r, q.get("lang", ""), sid, q.get("bundle") or None)
                return self._file(p, "audio/wav") if p else self.send_error(404)
            if path == "/api/handoff":
                from . import handoff
                return self._json(handoff.options(r))
            if path == "/api/handoff/bundle":
                from . import handoff
                try:
                    return self._json(handoff.describe(r, q.get("name", "")))
                except FileNotFoundError:
                    return self._json({"error": "no such bundle"}, 404)
            if path == "/api/privacy":
                return self._json(api.privacy(r))
            if path == "/api/exports":
                return self._json(api.exports(r))
            if path == "/api/batches":
                return self._json(api.batches(r))
            if path == "/api/decisions":
                return self._json(api.decisions(r))
            if path in ("/api/audiosets", "/api/audioset", "/api/setaudio", "/api/questions", "/api/audit"):
                from . import audiosets
                if path == "/api/audiosets":
                    return self._json(audiosets.index(r))
                if path == "/api/audioset":
                    return self._json(audiosets.clips(r, q.get("set", ""), q.get("verdict") or None, q.get("lang") or None,
                                                      int(q.get("offset", 0) or 0), min(int(q.get("limit", 100) or 100), 500)))
                if path == "/api/questions":
                    return self._json(audiosets.questions(r))
                if path == "/api/audit":
                    p = r.path("dataset") / "audit.json"
                    return self._json(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {})
                a = audiosets.clip_audio(r, q.get("set", ""), sid)
                if isinstance(a, tuple):
                    a = api.audio_file(r, a[1], "original")
                return self._file(a, "audio/wav" if a and a.suffix == ".wav" else "audio/mpeg" if a and a.suffix == ".mp3"
                                  else "application/octet-stream") if a else self.send_error(404)
            self.send_error(404)

        def do_GET(self):
            if self._gate():
                return
            path, q = self._q()
            if path.startswith("/api/"):
                try:
                    return self._api_get(path, q)
                except Exception as e:              # an answer, not a dropped connection
                    return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            if path in ("/", "/index.html", "/console"):
                self.send_response(302); self.send_header("Location", "/console/"); self.send_header("Content-Length", "0")
                return self.end_headers()
            if path.startswith("/console/"):
                rel = [x for x in unquote(path[len("/console/"):]).split("/") if x not in ("", ".", "..")]
                p = CONSOLE.joinpath(*rel) if rel else CONSOLE / "index.html"
                if p.is_file() and str(p.resolve()).startswith(str(CONSOLE.resolve())):
                    return self._bytes(p.read_bytes(), TYPES.get(p.suffix, "application/octet-stream"),
                                       extra={"Cache-Control": "no-cache"})
                return self.send_error(404)
            if path == "/upload-page":
                return self._bytes((WEB / "ingest.html").read_bytes(), TYPES[".html"])
            if path == "/job":
                j = JOBS.get(q.get("id", ""))
                return self._json(j if j else {"error": "no such job"}, 200 if j else 404)
            import posixpath
            if posixpath.normpath(unquote(path)).startswith("/dataset/"):
                return super().do_GET()                    # static, from the dataset folder only
            self.send_error(404)

        def do_PUT(self):
            if self._gate():
                return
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

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 1 << 20:
                return {}
            try:
                return json.loads(self.rfile.read(n))
            except ValueError:
                return {}

        def do_HEAD(self):
            if self._gate():
                return
            super().do_HEAD()

        def do_POST(self):
            # JSON only: a cross-site form or no-cors fetch cannot send it without a CORS preflight, which this refuses
            if self._gate():
                return
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self.send_error(403)
            path, q = self._q()
            if path == "/api/decide":
                from . import api
                b = self._body()
                if not isinstance(b.get("id"), str) or api.segment(r, b["id"]) is None:
                    return self._json({"error": "no such segment"}, 404)
                text, lang = b.get("text"), b.get("language")
                try:
                    return self._json(api.decide(r, b["id"], b.get("decision"), text if isinstance(text, str) else None,
                                                 lang if isinstance(lang, str) else None))
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
            if path == "/api/apply":
                from . import api
                if not LOCK.acquire(blocking=False):
                    return self._json({"error": "An ingest is running; apply the decisions when it finishes."}, 409)
                try:
                    return self._json(api.apply_decisions(r))
                finally:
                    LOCK.release()
            if path in ("/api/handoff/preview", "/api/handoff/build", "/api/handoff/train"):
                return self._handoff(path, self._body())
            if path == "/api/translate":                      # English for one clip's versions, on this machine only
                from . import api, translate
                b = self._body()
                x = api.segment(r, b.get("id")) if isinstance(b.get("id"), str) else None
                if x is None:
                    return self._json({"error": "no such segment"}, 404)
                extra = b.get("extra")
                try:
                    return self._json(translate.for_segment(r, x, extra if isinstance(extra, str) and extra.strip() else None))
                except translate.NotInstalled as e:
                    return self._json({"error": str(e)}, 503)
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

        def _handoff(self, path: str, b: dict):
            from . import handoff
            spec = b.get("spec") if isinstance(b.get("spec"), dict) else {}
            try:
                if path == "/api/handoff/preview":
                    return self._json(handoff.preview(r, spec))
                if path == "/api/handoff/build":
                    params = b.get("params") if isinstance(b.get("params"), dict) else {}
                    return self._json(handoff.build(r, spec, str(b.get("target", "")), str(b.get("name", "")), params))
                name = str(b.get("name", ""))
                handoff.describe(r, name)                                  # exists, or FileNotFoundError
                if LOCK.locked():
                    return self._json({"error": "The GPU is busy with another job; try again when it finishes."}, 409)
                jid = uuid.uuid4().hex[:10]
                JOBS[jid] = {"id": jid, "status": "running", "log": [], "report": None, "summary": None}
                threading.Thread(target=train_job, args=(r, jid, name), daemon=True).start()
                return self._json({"job": jid})
            except FileExistsError as e:
                return self._json({"error": str(e)}, 409)
            except FileNotFoundError:
                return self._json({"error": "no such bundle"}, 404)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)

    return H


def train_job(r: Run, jid: str, name: str) -> None:
    from .handoff import train_here
    j = JOBS[jid]
    with LOCK:
        try:
            j["report"] = train_here(r, name, log=lambda s: j["log"].append(str(s)))
            j["status"] = "done"
        except Exception as e:                  # shown on the page, never swallowed
            j["log"].append(f"failed: {type(e).__name__}: {e}")
            j["status"] = "failed"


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
    """Listens on 127.0.0.1 only. To share it, set CURATE_PASSWORD (in .env) and run a tunnel to this port
    (cloudflared tunnel --url http://127.0.0.1:PORT): every request then needs the password."""
    import os
    global PASSWORD
    from .common import ROOT
    from .gnani import load_env
    load_env(ROOT / ".env")
    PASSWORD = os.environ.get("CURATE_PASSWORD", "")
    if PASSWORD and len(PASSWORD) < 12:
        raise SystemExit("CURATE_PASSWORD must be at least 12 characters")
    r = Run(config)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(r))
    print(f"curate serve: http://127.0.0.1:{port}/  ({'shared: password required' if PASSWORD else 'local only'}; "
          f"work folder {r.work})", flush=True)
    httpd.serve_forever()
