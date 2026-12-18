"""One round of the human-in-the-loop cycle: decisions in, a better-calibrated dataset out, the next queue ready.

    curate loop [--decisions file.json] [--train kn]

1. The reviewer's decisions are applied and kept for good (`human_decisions.json`), so no rerun loses them.
2. The self-test refits the quality model with them as labels. Real call audio judged by a person is the most
   realistic evidence it gets. It then measures, on held-out predictions, the confidence above which transcripts are
   good 95% of the time.
3. Export applies that: review segments above the line are accepted, except those held for numbers, privacy or a
   supplied transcript. People's decisions win over everything. The queue is re-ranked by calibrated uncertainty, so
   the next round of human time goes where the model is least sure.
4. Optionally, MMS is fine-tuned on the new dataset and compared with the last round (`curate train`).

Each round appends a line to `loop_history.jsonl`: decisions so far, hours accepted, queue size, Brier score and the
promotion threshold, before and after, so the effect of human time is measured round by round.
"""

from __future__ import annotations

import importlib
import json
import time

from .common import Run, read_jsonl


def snapshot(r: Run) -> dict:
    man = r.path("dataset/manifest.jsonl")
    rows = list(read_jsonl(man)) if man.exists() else []
    st = r.path("05_selftest.json")
    cal = (json.loads(st.read_text(encoding="utf-8")).get("calibration") or {}) if st.exists() else {}
    ka = (json.loads(st.read_text(encoding="utf-8")).get("known_answer") or {}) if st.exists() else {}
    h = lambda t: round(sum(x["duration_s"] for x in rows if x["tier"] == t) / 3600, 3)
    return {"accept_h": h("accept"), "review_h": h("review"), "reject_h": h("reject"),
            "review_n": sum(1 for x in rows if x["tier"] == "review"),
            "human": sum(1 for x in rows if x["tier_reason"] == "human_review"),
            "promoted": sum(1 for x in rows if x["tier_reason"] == "confident_after_calibration"),
            "brier": cal.get("brier"), "labels": cal.get("n"), "promote": cal.get("promote"),
            "known_answer_precision": ka.get("precision_accept")}


def round_(r: Run, decisions: dict | None = None, train_lang: str | None = None, log=print) -> dict:
    before = snapshot(r)
    t0 = time.time()
    if decisions:
        from .review import apply
        res = apply(r, decisions)
        log(f"loop: applied {res['applied']} decisions; {res['labels_kept']} reviewer labels kept for calibration")
    for name in ("selftest", "redact", "export", "report"):
        t = time.time()
        importlib.import_module(f"curate.{name}").run(r)
        log(f"loop: {name} done in {time.time() - t:.0f}s")
    trained = None
    hist = r.path("loop_history.jsonl")
    n_round = (sum(1 for _ in open(hist, encoding="utf-8")) if hist.exists() else 0) + 1
    if train_lang:
        from .train import run_lang
        res = run_lang(r, train_lang, conditions=("curated", "all"), suffix=f"_loop{n_round}")
        trained = {"lang": train_lang, "cer": res.get("cer"), "file": f"train/{train_lang}/results_loop{n_round}.json"}
        log(f"loop: trained {train_lang}: {trained['cer']}")
    after = snapshot(r)
    entry = {"round": n_round, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0),
             "decisions_this_round": len(decisions or {}), "before": before, "after": after,
             "trained": trained}
    with open(r.path("loop_history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    log(f"loop: accepted {before['accept_h']} h -> {after['accept_h']} h; queue {before['review_n']} -> "
        f"{after['review_n']} segments; Brier {before['brier']} -> {after['brier']}; "
        f"promoted at p >= {(after['promote'] or {}).get('threshold')}: {after['promoted']} segments")
    return entry
