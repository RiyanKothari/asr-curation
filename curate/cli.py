"""curate run [--from STAGE] [--to STAGE]: each stage reads the previous stage's JSONL, so any stage can be rerun alone."""

from __future__ import annotations

import importlib
import time

import typer

from .common import Run

STAGES = ["probe", "segment", "lid", "asr", "score", "bench", "selftest", "export", "report"]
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
    """Fold a reviewer's decisions.json (from review.html) into the manifest and training files."""
    import json
    from .common import read_jsonl, write_jsonl
    r = Run(config)
    d = json.loads(open(decisions, encoding="utf-8").read())
    out = r.path("dataset")
    rows = list(read_jsonl(out / "manifest.jsonl"))
    n = 0
    for x in rows:
        k = d.get(x["segment_id"])
        if k and k["decision"] in ("accept", "reject"):
            x.update(tier=k["decision"], tier_reason="human_review", needs_review=False,
                     text=k["text"] if k["decision"] == "accept" else x["text"], human_edited=k.get("edited", False))
            n += 1
    write_jsonl(out / "manifest.jsonl", rows)
    by = {}
    for x in rows:
        if x["tier"] == "accept":
            by.setdefault(x["language"], []).append({"audio_filepath": x["audio_filepath"], "duration": x["duration_s"],
                                                     "text": x["text"], "lang": x["language"]})
    for lang, items in by.items():
        write_jsonl(out / f"train_{lang}.jsonl", items)
    typer.echo(f"applied {n} human decisions")


@app.command()
def stages():
    typer.echo(" -> ".join(STAGES))


if __name__ == "__main__":
    app()
