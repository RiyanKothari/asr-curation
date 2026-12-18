"""Grade `curate ingest` on the known-answer upload from make_upload_demo.py.

    python tools/score_upload_demo.py RUN_DIR TRUTH_JSON

For each demo file: was a copy skipped, was the language right, and did the label audit reach the right verdict
(correct transcripts verified, wrong ones flagged)? Prints a table and writes RUN_DIR/upload_demo_score.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main(run_dir: str, truth_path: str) -> dict:
    run = Path(run_dir)
    truth = json.loads(Path(truth_path).read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in open(run / "04_scored.jsonl", encoding="utf-8") if '"ext_' in l]
    batches = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run / "ingest").glob("*/ingest.json"))]
    added = {}
    for b in batches:
        for f in b["files"]:
            added.setdefault(Path(f["source"]).name, []).append(f)
    out, tally = [], Counter()
    for t in truth:
        name = t["file"]
        ent = (added.get(name) or [{}])[-1]
        if t["case"] == "duplicate":
            ok = ent.get("status") == "duplicate"
            out.append({"file": name, "case": "duplicate", "expected": "skipped", "got": ent.get("status"), "ok": ok})
            tally["duplicate", ok] += 1
            continue
        segs = [x for x in rows if x["file_id"] == ent.get("file_id")]
        if not segs:
            out.append({"file": name, "case": t["case"], "expected": "segments", "got": "none", "ok": False})
            tally[t["case"], False] += 1
            continue
        want_ok = t["case"].startswith("correct")
        verdicts = [x.get("supplied_text_ok") for x in segs]
        ok = all(v is want_ok for v in verdicts)
        lang_ok = all(x["language"] == t["lang"] for x in segs)
        out.append({"file": name, "case": t["case"], "expected": "verified" if want_ok else "flagged",
                    "got": ["verified" if v else "flagged" if v is False else "no label" for v in verdicts],
                    "issues": sorted({i for x in segs for i in (x.get("supplied_issues") or [])}),
                    "language_ok": lang_ok, "ok": ok})
        tally[t["case"], ok] += 1
        tally["language", lang_ok] += 1
    summary = {k: {"right": tally[k, True], "of": tally[k, True] + tally[k, False]}
               for k in sorted({k for k, _ in tally})}
    for o in out:
        print(f"{'OK ' if o['ok'] else 'MISS'} {o['file']:24s} {o['case']:22s} expected {o['expected']:9s} got {o['got']} {o.get('issues', '')}")
    print(json.dumps(summary, indent=1))
    (run / "upload_demo_score.json").write_text(json.dumps({"summary": summary, "files": out}, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    return summary


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
