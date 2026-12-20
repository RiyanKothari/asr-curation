"""Human review decisions, folded into the dataset the same way from the CLI (`apply-review`) and from the console."""

from __future__ import annotations

from .common import Run, read_jsonl, write_jsonl


def decisions(r: Run) -> dict[str, dict]:
    """Every decision ever applied, newest wins: export lays these over the machine's tiers on every run."""
    import json
    p = r.path("human_decisions.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def keep(r: Run, d: dict[str, dict]) -> None:
    import json
    import time
    allp = decisions(r) | {k: v | {"at": v.get("at") or time.strftime("%Y-%m-%dT%H:%M:%S")} for k, v in d.items()  # language too
                           if v.get("decision") in ("accept", "reject")}
    tmp = r.path("human_decisions.json.tmp")
    tmp.write_text(json.dumps(allp, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(r.path("human_decisions.json"))


def check_language(text: str, lang: str) -> None:
    """A corrected language must come with a transcript in that language's script: Hindi in Gurmukhi letters is not
    a Hindi label any model can learn from. ValueError says what to do."""
    from .text import LANG_SCRIPT, script_mix
    if lang not in LANG_SCRIPT:
        raise ValueError(f"unknown language {lang!r}")
    mix = script_mix(text or "")
    want = LANG_SCRIPT[lang]
    if mix and next(iter(mix)) != want:
        raise ValueError(f"The transcript is written in {next(iter(mix)).title()} script, but {lang} is written in "
                         f"{want.title()}. Rewrite it in {want.title()} (the console can convert the letters) before accepting.")


def relabel(x: dict, lang: str | None, out_dir) -> None:
    """Move an exported row to the reviewer's language: its audio folder, its language, and a note of the machine's."""
    from pathlib import Path
    if not lang or lang == x["language"]:
        return
    name = Path(x["audio_filepath"]).name
    src, dst = Path(out_dir) / x["audio_filepath"], Path(out_dir) / "audio" / lang / name
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.replace(dst)
    x.update(language=lang, language_machine=x.get("language_machine") or x["language"], lid_source="human",
             audio_filepath=f"audio/{lang}/{name}")


def apply(r: Run, d: dict[str, dict]) -> dict:
    """d: {segment_id: {"decision": "accept"|"reject", "text": optional corrected text}}."""
    from .export import finalize
    from .text import cer
    from .training import text_norm
    keep(r, d)
    out = r.path("dataset")
    rows = list(read_jsonl(out / "manifest.jsonl"))
    labels, n = [], 0
    for x in rows:
        k = d.get(x["segment_id"])
        if not k or k.get("decision") not in ("accept", "reject"):
            continue
        before = x["text"]
        relabel(x, k.get("language"), out)
        if k["decision"] == "accept":
            text = (k.get("text") or before).strip()
            x.update(tier="accept", tier_reason="human_review", needs_review=False, text=text, text_norm=text_norm(text),
                     human_edited=text != before)
        else:
            x.update(tier="reject", tier_reason="human_review", needs_review=False)
        n += 1
        # a reviewer's verdict on the machine transcript is the best calibration label there is. Compare like with
        # like: the machine's text has any personal number masked, so mask the reviewer's the same way first
        from .redact import mask_text
        typed = mask_text(x["text"], x.get("language"))[0]
        good = k["decision"] == "accept" and cer(typed, before) <= 0.10
        labels.append({"segment_id": x["segment_id"], "decision": k["decision"], "label_good": int(good),
                       "cer_machine_vs_human": round(cer(typed, before), 3) if k["decision"] == "accept" else None})
    finalize(r, rows, out)
    p = r.path("human_labels.jsonl")
    old = {x["segment_id"]: x for x in read_jsonl(p)} if p.exists() else {}
    old.update({x["segment_id"]: x for x in labels})
    write_jsonl(p, list(old.values()))
    return {"applied": n, "labels_kept": len(old)}
