"""Prove the redaction: the number must be gone from the text, and Prisma must no longer hear it in the audio.

    python tools/check_redaction.py RUN_DIR TRUTH_JSON

For each known-answer file: is the label masked, was the audio cut, and what does Prisma transcribe from the
*redacted* clip? A digit word of the dictated number that Prisma still hears counts as a leak. Amount sentences must
come through untouched. Writes RUN_DIR/redaction_check.json.
"""

import json
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from curate.gnani import Prisma, load_env  # noqa: E402
from curate.lid import PRISMA  # noqa: E402
from curate.redact import MASK, _token, _words, digit_words  # noqa: E402


def main(run_dir: str, truth_path: str) -> None:
    run = Path(run_dir)
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    prisma = Prisma(run / "cache" / "prisma")
    truth = json.loads(Path(truth_path).read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in open(run / "04_scored.jsonl", encoding="utf-8") if '"ext_pii_' in l]
    out = []
    for t in truth:
        stem = Path(t["file"]).stem
        segs = [x for x in rows if x["file_id"].startswith(f"ext_{stem}_")]
        for x in segs:
            label = x["supplied_text"] if x.get("supplied_text_ok") else x.get("prisma_text") or ""
            masked = MASK in label
            entry = {"file": t["file"], "kind": t["kind"], "segment": x["segment_id"], "label": label,
                     "text_masked": masked, "audio_cut": bool(x.get("pii_audio_redacted")), "tier": x["tier"]}
            if x.get("audio_redacted_path"):
                a, _ = sf.read(run / x["audio_redacted_path"], dtype="float32")
                heard = (prisma.transcribe(a, 16000, PRISMA[t["lang"]]).get("transcript") or "").strip()
                # the sentences hold no other number, so any number word still heard is the identifier leaking
                dw = digit_words(t["lang"])
                leaked = [w for w in _words(heard) if _token(w, t["lang"], dw) is not None]
                entry |= {"prisma_on_redacted_audio": heard, "digits_still_heard": leaked}
            entry["ok"] = (masked and entry["audio_cut"] and not entry.get("digits_still_heard")) if t["kind"] == "id" \
                else (not masked and not entry["audio_cut"])
            out.append(entry)
            print(("OK  " if entry["ok"] else "MISS") + f" {t['file']:22s} {t['kind']:6s} masked={masked} cut={entry['audio_cut']}"
                  f" leaked={entry.get('digits_still_heard')} | {label} || {entry.get('prisma_on_redacted_audio', '')}")
    (run / "redaction_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{sum(e['ok'] for e in out)}/{len(out)} correct")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
