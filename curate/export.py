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
from .codemix import canonical, code_mix
from .training import assign_splits, find_duplicates, sampling_weights, text_norm, write_nemo_tarred, write_shards

FIELDS = [  # the metadata kept per segment (question 7), in reading order
    "segment_id", "audio_filepath", "duration_s", "sample_rate", "text", "language", "language_conf", "lid_source",
    "lid_audio", "lid_audio_conf", "lid_top3", "lid_witnesses", "lid_fusion", "lid_turn", "lid_turn_conf", "lid_held", "lid_prior", "lid_prior_conf", "speaker_id", "channel", "file_id", "start_s", "end_s", "route",
    "source_path", "source_sha256", "orig_sample_rate", "effective_bandwidth_hz", "snr_db", "rms_dbfs", "clipped_frac",
    "overlap_frac", "speaker_ambiguity", "source_flags", "prisma_text", "prisma_model", "mms_text", "fit_prisma",
    "unexplained_speech_s", "weakest_word", "word_check", "lid_prisma", "lid_agree", "prisma_auto_text",
    "prisma_auto_model", "text_source", "prisma_fixed_text", "fit_fixed", "fit_auto", "versions_cer", "version_winner",
    "agree_cer", "cps", "quality", "p_good", "tier", "tier_reason", "issues", "needs_review",
    "review_priority", "benchmark_match", "pipeline_version", "config_hash", "code_rev",
    # outside transcripts (curate ingest): what was supplied, whether the audio supports it, and what it says of Prisma
    "label_source", "tier_machine", "supplied_text", "supplied_text_ok", "supplied_issues", "supplied_fit",
    "prisma_cer_vs_supplied", "supplied_language", "supplied_source", "ingest_batch", "language_check", "lid_before_supplied",
    "pii_runs", "pii_spans_s", "pii_audio_redacted", "human_edited", "mos_sig", "mos_bak", "mos_ovr", "tts_grade",
    "language_machine",            # set only when a reviewer corrected the language: what the machine had said
]


def run(r: Run) -> list[dict]:
    out_dir = r.path("dataset")
    rows = list(read_jsonl(r.path("04_scored.jsonl")))
    from .review import decisions as human_decisions
    said = {k: v["language"] for k, v in human_decisions(r).items() if v.get("language")}   # a reviewer's language wins
    final = []
    for x in rows:
        if said.get(x["segment_id"], x["language"]) != x["language"]:
            x = x | {"language": said[x["segment_id"]], "language_machine": x["language"], "lid_source": "human"}
        lang = x["language"]
        dst = out_dir / "audio" / lang / f"{x['segment_id']}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(r.work / (x.get("audio_redacted_path") or x["audio_path"]), dst)   # personal numbers cut out
        label = x["supplied_text"] if x.get("supplied_text_ok") else x["prisma_text"]   # already masked by redact
        row = x | {"audio_filepath": str(dst.relative_to(out_dir)).replace("\\", "/"), "text": label,
                   "label_source": "supplied" if x.get("supplied_text_ok") else "prisma",
                   "agree_cer": x["signals"]["agree_cer"], "cps": x["signals"]["cps"], "needs_review": x["tier"] == "review"}
        final.append({k: row.get(k) for k in FIELDS} | {"text_norm": text_norm(canonical(label, lang)),
                                                         "code_mix": code_mix(label, lang)})

    # calibrated confidence: review segments the self-test says are good, at a measured precision, are accepted.
    # Not the ones held for a number, a privacy cut, or a supplied transcript: those need a person whatever the score.
    st = r.path("05_selftest.json")
    promo = ((json.loads(st.read_text(encoding="utf-8")).get("calibration") or {}).get("promote")
             if st.exists() else None)
    if promo and r.cfg.get("selftest", {}).get("promote", True):
        # the estimate is calibrated on whether a transcript is good, not on numbers, privacy, or which language the
        # turn is in: any of these, as the headline reason or as any other issue, waits for a person
        keep_for_people = {"mixed_script", "number_contested", "number_not_heard", "unverified_number", "versions_disagree_on_number",
                           "supplied_transcript_suspect", "word_not_heard", "pii_not_locatable_in_audio",
                           "language_switch", "against_speaker_language"}
        for x in final:
            if x["tier"] == "review" and (x.get("p_good") or 0) >= promo["threshold"] \
                    and not keep_for_people & ({x["tier_reason"]} | set(x.get("issues") or [])):
                x.update(tier="accept", tier_reason="confident_after_calibration", needs_review=False)

    # people's decisions win over the machine's, on every run (curate/review.py keeps them)
    from .review import decisions
    from .redact import find_runs, _words, mask_text
    human = decisions(r)
    for x in final:
        k = human.get(x["segment_id"])
        if not k:
            continue
        if k["decision"] == "reject":
            x.update(tier="reject", tier_reason="human_review", needs_review=False)
            continue
        text = (k.get("text") or x["text"]).strip()
        if find_runs(_words(text), x["language"]):
            if not x.get("pii_audio_redacted"):
                # the reviewer typed a personal number the audio still holds: the clip cannot ship as it is
                x.update(tier="reject", tier_reason="pii_in_reviewed_text", needs_review=False)
                continue
            text = mask_text(text, x["language"])[0]     # the audio is already cut: the text must not put it back
        x.update(tier="accept", tier_reason="human_review", needs_review=False, human_edited=text != x["text"],
                 text=text, text_norm=text_norm(canonical(text, x["language"])), code_mix=code_mix(text, x["language"]))
    from .score import review_priority
    nums = {x["segment_id"]: x["signals"].get("numbers") for x in rows}
    for x in final:
        x["signals"] = {"numbers": nums.get(x["segment_id"])}
    review_priority(final)                                   # with calibrated confidence, after the moves above
    for x in final:
        del x["signals"]

    # training-grade extras: benchmark sentences and duplicates out, leak-free splits, sampling weights
    dups = find_duplicates(final, out_dir)
    for x in final:
        x["duplicate_of"] = dups.get(x["segment_id"])
        x["tier_before_bench"] = x["tier"]
        if x.get("benchmark_match"):
            x.update(tier="reject", tier_reason="benchmark_sentence_held_out", needs_review=False)
        elif x["duplicate_of"] and x["tier"] == "accept":
            x.update(tier="reject", tier_reason="duplicate_audio", needs_review=False)
    finalize(r, final, out_dir)
    return final


def finalize(r: Run, final: list[dict], out_dir: Path) -> None:
    """Everything derived from the tiers: splits, weights, manifests, shards, review queue, A/B, card.

    Shared by export and apply-review, so a human decision lands in exactly the same files, the same way.
    """
    for pat in ("train_*.jsonl", "dev_*.jsonl", "test_*.jsonl", "tts_*.jsonl", "shards/*.tar"):
        for old in out_dir.glob(pat):              # outputs of the previous finalize: stale files must not survive
            old.unlink()
    usable = [x for x in final if x["tier"] == "accept"]
    splits = assign_splits(usable)
    weights = sampling_weights(usable)
    for x in final:
        x["split"] = splits.get(x["segment_id"])
        x["sample_weight"] = weights.get(x["segment_id"])
        x["tts_grade"] = bool(x.get("tts_grade")) and x["tier"] == "accept"   # after benchmark / duplicate / review moves
    write_jsonl(out_dir / "manifest.jsonl", final)
    shards = write_shards([x for x in final if x["tier"] == "accept"], out_dir, out_dir / "shards")
    print(f"export: {sum(1 for x in final if x.get('duplicate_of'))} duplicates, splits {Counter(splits.values())}, {shards} shard(s)")
    df = pd.DataFrame(final)
    for c in df.columns:                           # nested values (lists, dicts) are stored as JSON text in Parquet
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].map(lambda v: None if v is None else json.dumps(v, ensure_ascii=False))
    df.to_parquet(out_dir / "manifest.parquet")
    by = defaultdict(list)
    for x in final:
        if x["tier"] == "accept":
            by[(x["split"], x["language"])].append({"audio_filepath": x["audio_filepath"], "duration": x["duration_s"],
                                                    "text": x["text_norm"], "lang": x["language"],
                                                    "weight": x["sample_weight"]})
    for (split, lang), items in by.items():
        write_jsonl(out_dir / f"{split}_{lang}.jsonl", items)     # NeMo/ESPnet manifest shape
    tarred = write_nemo_tarred([x for x in final if x["tier"] == "accept" and x["split"] == "train"], out_dir,
                               out_dir / "nemo_tarred")
    tts = defaultdict(list)                        # speech-generation grade: clean, wideband, one clear speaker
    for x in final:
        if x["tts_grade"]:
            tts[x["language"]].append({"audio_filepath": x["audio_filepath"], "duration": x["duration_s"],
                                       "text": x["text"], "speaker": x["speaker_id"], "lang": x["language"],
                                       "mos_ovr": x["mos_ovr"], "mos_sig": x["mos_sig"], "mos_bak": x["mos_bak"]})
    for lang, items in tts.items():
        write_jsonl(out_dir / f"tts_{lang}.jsonl", items)
    print(f"export: nemo tarred {sum(tarred.values())} clips in {len(tarred)} buckets; tts-grade "
          f"{sum(len(v) for v in tts.values())} clips")
    queue = sorted([x for x in final if x["tier"] == "review"], key=lambda x: -(x["review_priority"] or 0))
    with open(out_dir / "review_queue.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["priority", "segment_id", "language", "duration_s", "reason", "issues", "prisma_text", "mms_text", "audio_filepath"])
        for x in queue:
            w.writerow([x["review_priority"], x["segment_id"], x["language"], x["duration_s"], x["tier_reason"],
                        ";".join(x["issues"]), x["prisma_text"], x["mms_text"], x["audio_filepath"]])
    (out_dir / "review_queue.json").write_text(json.dumps(queue, ensure_ascii=False), encoding="utf-8")
    model_ab(final, out_dir)
    shutil.copyfile(Path(__file__).parent / "web" / "review.html", out_dir / "review.html")
    write_card(r, final, out_dir)


def model_ab(rows: list[dict], out_dir) -> dict:
    """Label-free A/B of two Prisma versions: on every segment where they differ, which one does the audio support?

    hard_cases.jsonl lists where they disagree most, with both texts and the acoustic verdict: an evaluation set for
    the next model, found without a single human transcription.
    """
    ab = defaultdict(Counter)
    for x in rows:
        if x.get("version_winner"):
            ab[x["language"]][x["version_winner"]] += 1
            ab["_all"][x["version_winner"]] += 1
    hard = sorted((x for x in rows if (x.get("versions_cer") or 0) >= 0.3), key=lambda x: -x["versions_cer"])
    write_jsonl(out_dir / "hard_cases.jsonl", [
        {k: x.get(k) for k in ("segment_id", "audio_filepath", "language", "duration_s", "prisma_fixed_text", "prisma_auto_text",
                               "fit_fixed", "fit_auto", "versions_cer", "version_winner", "tier")} for x in hard])
    out = {l: dict(c) for l, c in ab.items()}
    (out_dir / "model_ab.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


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
        "- Flags found: " + ", ".join(f"{k} x{v}" for k, v in Counter(f.split('_ch')[0].split('_in_')[0] for p in probes for f in p["flags"]).most_common()),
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
    lines += ["", "## Files", "",
              "- `{split}_{lang}.jsonl`: NeMo/ESPnet-style training manifests (audio_filepath, duration, text, lang, weight), accepted only",
              "- `manifest.jsonl` / `.parquet`: every segment, every tier, every signal (rejected ones keep their reason)",
              "- `shards/*.tar`: WebDataset shards of the accepted audio and text (deterministic: fixed order and mtimes)",
              "- `review_queue.csv/.json` + `review.html`: what a person should check, most valuable first",
              "- `hard_cases.jsonl`, `model_ab.json`: where two Prisma versions disagree, and which one the audio supports",
              "", "## How the labels were made", "",
              "- Segments: per channel for stereo calls; voice activity + speaker clustering for mono; 1–20 s, cut at pauses.",
              "- Language: VoxLingua107 × Prisma's own auto-detection × the speaker's prior, fused.",
              "- Text: Prisma (Gnani) with the language code, or Prisma auto mode when the audio supports it better.",
              "- Accepted only when an independent model (Meta MMS) finds the text in the audio, nothing said is missing, every",
              "  spoken number is heard, and no other check objects. `text` keeps Prisma's verbatim output; `text_norm` is the",
              "  training form (Unicode NFC, Indian-script digits to 0-9, punctuation removed except inside numbers, Latin lower-cased).",
              "", "## Splits and sampling", "",
              "- train/dev/test (≈90/5/5) by whole groups: segments that share a recording, a speaker or a sentence never cross",
              "  splits. Group names are stable, so adding reviewed data does not move existing segments between splits.",
              "- FLEURS dev/test sentences are held out of every split; exact and near-duplicate audio is removed.",
              "- `weight` ∝ language_hours^-0.5 × speaker_hours^-0.3, to stop the largest language and speakers dominating.",
              "", "## Limitations", "",
              "- Ground truth for the quality numbers is planted errors, synthetic speech through simulated phone lines and a few",
              "  read benchmark sentences, not spontaneous call speech: audit a sample of accepted segments before trusting the",
              "  precision figure for real calls.",
              "- Mono recordings: speaker attribution is clustered, not known; ambiguous segments are sent to review, true",
              "  overlapped speech is not detected.",
              "- The source audio's terms of use apply to every file here."]
    (out_dir / "dataset_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
