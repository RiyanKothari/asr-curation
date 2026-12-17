"""Benchmark-leak check: is a segment a sentence from a public test set?

FLEURS (Google) is a standard benchmark for Indic ASR. If its dev/test sentences end up in training data, a model's
FLEURS score measures memory, not recognition, and nobody notices. So every transcript is matched against the FLEURS
dev and test sentences of its language; a match is taken out of training (kept in the manifest, flagged).

A match also brings a human-written reference transcript. Those clips become a real-speech gold set: the true error
rate of Prisma, and of what our filter accepts, measured on real people rather than synthetic voices. Caveat stated in
the report: matching uses Prisma's text, so a clip Prisma got badly wrong may fail to match (the gold set leans easy).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from .common import ROOT, Run, read_jsonl, write_jsonl
from .text import cer, normalize

FLEURS = {"kn": "kn_in", "gu": "gu_in", "hi": "hi_in", "bn": "bn_in", "ta": "ta_in", "te": "te_in", "ml": "ml_in",
          "mr": "mr_in", "pa": "pa_in", "or": "or_in", "ur": "ur_pk", "en": "en_us"}


def load_refs(data_dir: Path) -> dict[str, list[tuple[str, str, str]]]:
    """{lang: [(split, raw_text, normalized_text)]}"""
    refs = defaultdict(list)
    csv.field_size_limit(10**7)
    for lang, code in FLEURS.items():
        for split in ("dev", "test"):
            p = data_dir / f"{code}_{split}.tsv"
            if not p.exists():
                continue
            seen = set()
            with open(p, encoding="utf-8") as f:
                for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    if len(row) > 2 and row[2] not in seen:
                        seen.add(row[2])
                        refs[lang].append((split, row[2], normalize(row[2])))
    return refs


def best_match(text: str, cands: list[tuple[str, str, str]], index: dict[str, set[int]]) -> tuple[float, tuple] | None:
    words = normalize(text).split()
    if len(words) < 3:
        return None
    votes = defaultdict(int)
    for w in set(words):
        for i in index.get(w, ()):
            votes[i] += 1
    if not votes:
        return None
    top = sorted(votes, key=lambda i: -votes[i])[:20]
    scored = [(cer(cands[i][1], text), cands[i]) for i in top if votes[i] >= max(2, len(set(words)) // 4)]
    return min(scored, key=lambda s: s[0]) if scored else None


def run(r: Run) -> list[dict]:
    refs = load_refs(ROOT / "data" / "fleurs")
    idx = {}
    for lang, cands in refs.items():
        ix = defaultdict(set)
        for i, (_, _, n) in enumerate(cands):
            for w in set(n.split()):
                ix[w].add(i)
        idx[lang] = ix
    rows = list(read_jsonl(r.path("04_scored.jsonl")))
    hits = 0
    for x in rows:
        x["benchmark_match"] = None
        if x["language"] in refs and x.get("prisma_text"):
            m = best_match(x["prisma_text"], refs[x["language"]], idx[x["language"]])
            if m and m[0] <= 0.5:
                c, (split, raw, _) = m
                x["benchmark_match"] = {"set": f"fleurs_{FLEURS[x['language']]}_{split}", "reference": raw,
                                        "prisma_cer_vs_reference": round(c, 3)}
                hits += 1
    write_jsonl(r.path("04_scored.jsonl"), rows)
    print(f"bench: {hits} of {len(rows)} segments match a FLEURS dev/test sentence "
          f"(languages with references: {sorted(refs)})")
    return [x for x in rows if x["benchmark_match"]]
