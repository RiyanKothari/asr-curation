"""A reviewer who knows the answers: decide every review segment of the known-answer uploads from their truth files.

    python tools/scripted_review.py RUN_DIR TRUTH.json [TRUTH.json ...] > decisions.json

No person was available to sit at the console, so this plays one for the test sets whose spoken text is known
(tools/make_upload_demo.py, tools/make_pii_demo.py). For each segment in the review queue that comes from one of those
files, it accepts with the true transcript: what a careful reviewer listening to the clip would type. It writes the
decisions in the console's format, for `curate loop --decisions`.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(run_dir: str, *truths: str) -> None:
    # truth per (demo folder, file name): set A and set B reuse file names, so the folder is part of the key
    spoken = {}
    for t in truths:
        folder = Path(t).name[: -len("_truth.json")]
        for e in json.loads(Path(t).read_text(encoding="utf-8")):
            if e.get("spoken"):
                spoken[(folder, e["file"])] = e["spoken"]
    # which upload each file_id came from: the ingest record of every batch
    origin = {}
    for rep in (Path(run_dir) / "ingest").glob("*/ingest.json"):
        for f in json.loads(rep.read_text(encoding="utf-8")).get("files", []):
            if f.get("file_id"):
                src = Path(f["source"].replace("\\", "/"))
                origin[f["file_id"]] = (src.parent.name, src.name)
    rows = [json.loads(l) for l in open(Path(run_dir) / "dataset" / "manifest.jsonl", encoding="utf-8")]
    out = {}
    for x in rows:
        if x["tier"] != "review" or not x["segment_id"].endswith("_0000"):   # the demo files are one utterance each
            continue
        truth = spoken.get(origin.get(x["file_id"]))
        if truth:
            out[x["segment_id"]] = {"decision": "accept", "text": truth}
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print(f"{len(out)} decisions", file=sys.stderr)


if __name__ == "__main__":
    main(*sys.argv[1:])
