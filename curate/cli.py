"""curate run [--from STAGE] [--to STAGE]: each stage reads the previous stage's JSONL, so any stage can be rerun alone."""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import typer

from .common import Run

STAGES = ["probe", "segment", "lid", "asr", "labels", "score", "bench", "quality", "selftest", "redact", "export", "audit", "report"]
app = typer.Typer(add_completion=False)


@app.command()
def run(config: str = "config.yaml", start: str = typer.Option("probe", "--from"), stop: str = typer.Option("report", "--to"),
        shard: str = typer.Option(None, help="i/N: process only this machine's share of the files")):
    import json
    import platform

    import torch
    r = Run(config, shard)
    tp_path = r.path("throughput.json")
    tp = json.loads(tp_path.read_text()) if tp_path.exists() else {}
    tp["_machine"] = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                      "cpu": platform.processor(), "python": platform.python_version()}
    for name in STAGES[STAGES.index(start) : STAGES.index(stop) + 1]:
        t = time.time()
        rows = importlib.import_module(f"curate.{name}").run(r)
        dt = time.time() - t
        if name != "report":                      # the report reads this file, so it must not overwrite its own input
            audio_s = sum(x.get("duration_s", 0) or 0 for x in rows if isinstance(x, dict))
            tp[name] = {"seconds": round(dt, 1), "rows": len(rows), "audio_hours": round(audio_s / 3600, 3),
                        "x_realtime": round(audio_s / dt, 1) if dt else None}
            tp_path.write_text(json.dumps(tp, indent=2))
        typer.echo(f"== {name}: {len(rows)} rows in {dt:.0f}s")


@app.command("apply-review")
def apply_review(decisions: str, config: str = "config.yaml"):
    """Fold a reviewer's decisions.json (from review.html or the console) into the dataset; keep them for calibration."""
    import json
    from .review import apply
    res = apply(Run(config), json.loads(open(decisions, encoding="utf-8").read()))
    typer.echo(f"applied {res['applied']} human decisions; {res['labels_kept']} human labels kept for calibration "
               f"(used by the next selftest)")


@app.command()
def loop(config: str = "config.yaml", decisions: str = typer.Option(None, help="decisions.json; default: the console's"),
         train: str = typer.Option(None, help="also fine-tune MMS for this language and keep the round's result")):
    """One review round: apply decisions, recalibrate on them, promote what is now confidently good, re-rank the queue."""
    import json
    from .loop import round_
    r = Run(config)
    p = decisions or str(r.path("console_decisions.json"))
    d = json.loads(open(p, encoding="utf-8").read()) if __import__("os").path.exists(p) else {}
    round_(r, d, train, log=typer.echo)
    if not decisions and d:
        open(p, "w", encoding="utf-8").write("{}")         # the console's pending decisions are now applied


@app.command()
def merge(n: int = typer.Option(..., "--shards", help="N: how many shards ran"), config: str = "config.yaml",
          upto: str = typer.Option("asr", help="last per-file stage the shards ran")):
    """Gather N shards' per-file stages into the main work folder, so the global stages (score onward) see everything.

    Per-file stages (probe..asr) need nothing from other files, so they shard by file name; scoring baselines, the
    self-test, splits and export need the whole set, so they run once, after this merge.
    """
    import json
    from .common import read_jsonl, write_jsonl
    files = {"probe": "00_probe.jsonl", "segment": "01_segments.jsonl", "lid": "02_lid.jsonl", "asr": "03_asr.jsonl"}
    r = Run(config)
    names = [files[s] for s in STAGES[: STAGES.index(upto) + 1] if s in files]
    tp_all = {}
    for name in names:
        rows = []
        for i in range(n):
            sub = f"shard-{i}-of-{n}"
            p = r.work / sub / name
            if not p.exists():
                raise typer.BadParameter(f"{sub}/{name} is missing: that shard has not finished {name}")
            for x in read_jsonl(p):
                if "audio_path" in x:
                    x["audio_path"] = f"{sub}/{x['audio_path']}"   # audio stays where the shard wrote it
                x["shard"] = sub
                rows.append(x)
        rows.sort(key=lambda x: x.get("segment_id") or x.get("file_id"))
        write_jsonl(r.path(name), rows)
        typer.echo(f"merged {name}: {len(rows)} rows from {n} shards")
    for i in range(n):                                      # machine time adds up; wall time is the slowest shard
        tp = r.work / f"shard-{i}-of-{n}" / "throughput.json"
        for k, v in (json.loads(tp.read_text()) if tp.exists() else {}).items():
            if k.startswith("_"):
                tp_all[k] = v
                continue
            a = tp_all.setdefault(k, {"seconds": 0.0, "rows": 0, "audio_hours": 0.0, "wall_seconds": 0.0})
            a["seconds"] += v["seconds"]; a["rows"] += v["rows"]; a["audio_hours"] += v["audio_hours"]
            a["wall_seconds"] = max(a["wall_seconds"], v["seconds"])
    for k, a in tp_all.items():
        if not k.startswith("_"):
            a["x_realtime"] = round(a["audio_hours"] * 3600 / a["seconds"], 1) if a["seconds"] else None
            a["shards"] = n
    r.path("throughput.json").write_text(json.dumps(tp_all, indent=2))


@app.command()
def ingest(paths: list[str] = typer.Argument(..., help="audio/video files, folders or zips, with any transcripts"),
           config: str = "config.yaml", language: str = typer.Option(None, help="language of the transcripts, if known"),
           stop: str = typer.Option("report", "--to", help="last global stage to rerun after the new files")):
    """Add outside audio (any format, video too) and its transcripts to the dataset, then rerun the global stages."""
    from .ingest import ingest as go
    rep = go(Run(config), paths, language=language, stop=stop, log=typer.echo)
    added = [f for f in rep["files"] if f.get("status") == "added"]
    typer.echo(f"ingest {rep['batch']}: {len(added)} added, "
               f"{sum(f.get('status') == 'duplicate' for f in rep['files'])} duplicates skipped, "
               f"{sum(f.get('status') == 'unreadable' for f in rep['files'])} unreadable, {rep['transcripts']} transcripts")


@app.command()
def train(lang: list[str] = typer.Option(None, help="languages (default: every language with 150+ accepted segments)"),
          config: str = "config.yaml", k: int = typer.Option(8, help="top layers to run during training"),
          mode: str = typer.Option("adapters", help="adapters: adapters + output layer; top4: also the whole top 4 layers; layers: the whole top K"),
          epochs: float = 4.0, lr: float = 1e-3, seed: int = 0,
          conditions: str = typer.Option("curated,random,all", help="which training selections to compare"),
          noise: float = typer.Option(0.0, help="corrupt this share of training labels and compare filtered vs not")):
    """Train MMS on the curated data and on uncurated selections of it; compare them on held-out and gold audio."""
    from . import train as t
    res = t.run(Run(config), langs=lang or None, k=k, mode=mode, epochs=epochs, lr=lr, seed=seed,
                conditions=tuple(conditions.split(",")), noise=noise)
    for x in res:
        typer.echo(f"{x['lang']}: " + json.dumps(x["cer"]))


@app.command("train-evidence")
def train_evidence(lang: list[str] = typer.Option(None, help="languages (default: every trained language)"),
                   config: str = "config.yaml"):
    """Clip-by-clip evidence for trained languages: untrained vs trained output on held-out and gold audio."""
    from . import train as t
    t.evidence(Run(config), langs=lang or None)


@app.command("translate-model")
def translate_model():
    """Download the Indic-to-English model the review screen uses for its English view (IndicTrans2, 0.9 GB, once).
    It is gated: accept its terms at huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M with your HF_TOKEN's account."""
    from . import translate
    print(translate.download())


@app.command()
def site(out: str = typer.Option("site", help="folder to write (replaced if it is a previous site)"), config: str = "config.yaml",
         with_data: bool = typer.Option(False, "--with-data", help="include transcripts and audio: host only behind access control")):
    """The console as a static, read-only snapshot for a web host."""
    from .site import build
    info = build(Run(config), Path(out), with_data=with_data, log=typer.echo)
    typer.echo(json.dumps(info))


@app.command("third-ear")
def third_ear(config: str = "config.yaml", evaluate_only: bool = typer.Option(False, help="skip transcribing; re-score")):
    """IndicConformer as a third, independent transcriber, and the pre-registered test of what it may decide."""
    from . import third_ear as te
    r = Run(config)
    if not evaluate_only:
        te.run(r)
    typer.echo(json.dumps(te.evaluate(r), indent=2, ensure_ascii=False))


@app.command()
def serve(config: str = "config.yaml", port: int = 8793):
    """The local console (127.0.0.1 only): browse and review the dataset, see the evidence, add outside data."""
    from .serve import serve as go
    go(config, port)


@app.command()
def stages():
    typer.echo(" -> ".join(STAGES))


if __name__ == "__main__":
    app()
