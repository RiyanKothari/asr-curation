"""Stage 7: the dataset itself.

dataset/
  audio/<lang>/<segment_id>.wav   16 kHz mono PCM16, one speaker each
  manifest.jsonl / .parquet       every segment, every signal, the tier and why (nothing is silently dropped)
  train_<lang>.jsonl              accepted only, in the NeMo/ESPnet manifest shape: audio_filepath, duration, text, lang
  review_queue.csv                segments for a person, most valuable first
  dataset_card.md                 what is in it, how it was made, how good it is (from the self-test)
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from .common import Run, read_jsonl, write_jsonl
from .training import assign_splits, find_duplicates, sampling_weights, text_norm, write_shards

FIELDS = [  # the metadata kept per segment (question 7), in reading order
    "segment_id", "audio_filepath", "duration_s", "sample_rate", "text", "language", "language_conf", "lid_source",
    "lid_audio", "lid_audio_conf", "lid_top3", "speaker_id", "channel", "file_id", "start_s", "end_s", "route",
    "source_path", "source_sha256", "orig_sample_rate", "effective_bandwidth_hz", "snr_db", "rms_dbfs", "clipped_frac",
    "overlap_frac", "speaker_ambiguity", "source_flags", "prisma_text", "prisma_model", "mms_text", "fit_prisma",
    "unexplained_speech_s", "agree_cer", "cps", "quality", "p_good", "tier", "tier_reason", "issues", "needs_review",
    "review_priority", "benchmark_match", "pipeline_version", "config_hash", "code_rev",
]


def run(r: Run) -> list[dict]:
    out_dir = r.path("dataset")
    rows = list(read_jsonl(r.path("04_scored.jsonl")))
    final = []
    for x in rows:
        lang = x["language"]
        dst = out_dir / "audio" / lang / f"{x['segment_id']}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(r.work / x["audio_path"], dst)
        row = x | {"audio_filepath": str(dst.relative_to(out_dir)).replace("\\", "/"), "text": x["prisma_text"],
                   "agree_cer": x["signals"]["agree_cer"], "cps": x["signals"]["cps"], "needs_review": x["tier"] == "review"}
        final.append({k: row.get(k) for k in FIELDS} | {"text_norm": text_norm(x["prisma_text"])})

    # training-grade extras: benchmark sentences and duplicates out, leak-free splits, sampling weights
    dups = find_duplicates(final, out_dir)
    for x in final:
        x["duplicate_of"] = dups.get(x["segment_id"])
        x["tier_before_bench"] = x["tier"]
        if x.get("benchmark_match"):
            x.update(tier="reject", tier_reason="benchmark_sentence_held_out", needs_review=False)
        elif x["duplicate_of"] and x["tier"] == "accept":
            x.update(tier="reject", tier_reason="duplicate_audio", needs_review=False)
    usable = [x for x in final if x["tier"] == "accept"]
    splits = assign_splits(usable)
    weights = sampling_weights(usable)
    for x in final:
        x["split"] = splits.get(x["segment_id"])
        x["sample_weight"] = weights.get(x["segment_id"])
    write_jsonl(out_dir / "manifest.jsonl", final)
    shards = write_shards([x for x in final if x["tier"] == "accept"], out_dir, out_dir / "shards")
    print(f"export: {len(dups)} duplicates, splits {Counter(splits.values())}, {shards} shard(s)")
    pd.DataFrame(final).assign(lid_top3=lambda d: d.lid_top3.map(json.dumps), issues=lambda d: d.issues.map(json.dumps),
                               source_flags=lambda d: d.source_flags.map(json.dumps),
                               benchmark_match=lambda d: d.benchmark_match.map(json.dumps)).to_parquet(out_dir / "manifest.parquet")
    by = defaultdict(list)
    for x in final:
        if x["tier"] == "accept":
            by[(x["split"], x["language"])].append({"audio_filepath": x["audio_filepath"], "duration": x["duration_s"],
                                                    "text": x["text_norm"], "lang": x["language"],
                                                    "weight": x["sample_weight"]})
    for (split, lang), items in by.items():
        write_jsonl(out_dir / f"{split}_{lang}.jsonl", items)     # NeMo/ESPnet manifest shape
    queue = sorted([x for x in final if x["tier"] == "review"], key=lambda x: -(x["review_priority"] or 0))
    with open(out_dir / "review_queue.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["priority", "segment_id", "language", "duration_s", "reason", "issues", "prisma_text", "mms_text", "audio_filepath"])
        for x in queue:
            w.writerow([x["review_priority"], x["segment_id"], x["language"], x["duration_s"], x["tier_reason"],
                        ";".join(x["issues"]), x["prisma_text"], x["mms_text"], x["audio_filepath"]])
    (out_dir / "review_queue.json").write_text(json.dumps(queue, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(Path(__file__).parent / "web" / "review.html", out_dir / "review.html")
    write_card(r, final, out_dir)
    return final


def write_card(r: Run, rows: list[dict], out_dir) -> None:
    st = {}
    p = r.path("05_selftest.json")
    if p.exists():
        st = json.loads(p.read_text(encoding="utf-8"))
    probes = list(read_jsonl(r.path("00_probe.jsonl")))
    hours = lambda xs: sum(x["duration_s"] for x in xs) / 3600
    tiers = {t: [x for x in rows if x["tier"] == t] for t in ("accept", "review", "reject")}
    langs = sorted({x["language"] for x in rows})
    lines = [
        "# Dataset card", "",
        f"Pipeline {r.cfg['version']}, config `{r.config_hash}`, code `{rows[0]['code_rev'] if rows else '?'}`.", "",
        "## Input", "",
        f"- {len(probes)} files, {sum(p['duration_s'] for p in probes) / 3600:.2f} h; routes: "
        + ", ".join(f"{k} {v}" for k, v in Counter(p["route"] for p in probes).items()),
        f"- Flags found: " + ", ".join(f"{k} x{v}" for k, v in Counter(f.split('_ch')[0].split('_in_')[0] for p in probes for f in p["flags"]).most_common()),
        "", "## Output", "",
        "| tier | segments | hours |", "|---|---|---|",
        *[f"| {t} | {len(v)} | {hours(v):.2f} |" for t, v in tiers.items()],
        "", "| language | accepted h | review h | rejected h |", "|---|---|---|---|",
        *[f"| {l} | {hours([x for x in tiers['accept'] if x['language'] == l]):.2f} | "
          f"{hours([x for x in tiers['review'] if x['language'] == l]):.2f} | "
          f"{hours([x for x in tiers['reject'] if x['language'] == l]):.2f} |" for l in langs],
        "", "Why segments were held back:", "",
        *[f"- {k}: {v}" for k, v in Counter(x["tier_reason"] for x in rows if x["tier"] != "accept").most_common(12)],
    ]
    if st:
        c, k = st["canaries"], st["known_answer"]
        lines += ["", "## How good is it (self-test)", "",
                  f"- Planted bad transcripts caught: **{c['caught']}/{c['planted']}**",
                  *[f"  - {kind}: {v['caught']}/{v['planted']}" for kind, v in c["by_kind"].items()],
                  f"- Known-answer audio ({k['items']} clips, Timbre voices through simulated phone lines): language ID "
                  f"right {k['lid_accuracy']}, true CER of accepted transcripts {k['true_cer_of_accepted']} "
                  f"(all: {k['true_cer_of_all']}), precision of accept {k['precision_accept']}, recall of good {k['recall_good']}"]
        if st.get("calibration"):
            lines += [f"- Calibration (cross-validated): Brier {st['calibration']['brier']} on {st['calibration']['n']} examples"]
    (out_dir / "dataset_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
