"""Short-clip language-ID benchmark from real speech, with the language known.

Two sources, both real people:
  call:   the sample's own calls. Long segments (>= 4 s) whose language is near-certain (the file's majority language,
          the fused decision and Prisma's own detection all agree) are cut into 1.0 / 1.5 / 2.0 / 3.0 s windows. Same
          phones, speakers and noise as the real short turns, with a truth the short turn itself never has.
  fleurs: FLEURS dev read speech in Tamil and Malayalam (the sample has no Malayalam call), passed through the phone
          line simulator (clean, landline, fan room, street, market), then cut the same way.

Every window goes through VoxLingua and Prisma indic-auto, and the lexical witness scores Prisma's words. Features go
to runs/lidbench/windows.jsonl; `--eval` prints accuracy per witness, per source and per window length.

    python tools/lid_bench.py --build          # cut windows, run the witnesses (Prisma calls are cached)
    python tools/lid_bench.py --eval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curate import lexlid, lid  # noqa: E402
from curate.channel._audio import resample  # noqa: E402
from curate.channel.sim import PRESETS, apply_channel  # noqa: E402
from curate.common import ROOT, read_jsonl, write_jsonl  # noqa: E402
from curate.gnani import Prisma, load_env  # noqa: E402

OUT = ROOT / "runs" / "lidbench"
SAMPLE = ROOT / "runs" / "sample"
DURS = (1.0, 1.5, 2.0, 3.0)
LANGS = ["hi", "kn", "gu", "bn", "ta", "te", "ml", "mr", "pa", "en"]
PROFILES = ["clean", "landline", "fan_room", "street", "market"]


def window(x: np.ndarray, d: float, rng: random.Random, sr: int = 16000) -> np.ndarray | None:
    """A d-second stretch inside the speech (frames within 35 dB of the loudest), not mostly pause."""
    n, hop = int(d * sr), sr // 100
    e = np.array([np.mean(x[i:i + hop] ** 2) + 1e-12 for i in range(0, len(x) - hop, hop)])
    act = np.flatnonzero(10 * np.log10(e / e.max()) > -35)
    if len(act) == 0:
        return None
    lo, hi = act[0] * hop, act[-1] * hop + hop
    if hi - lo < n:
        return None
    for _ in range(8):
        o = rng.randrange(lo, hi - n + 1)
        w = x[o:o + n]
        ew = np.array([np.mean(w[i:i + hop] ** 2) + 1e-12 for i in range(0, n - hop, hop)])
        if np.mean(10 * np.log10(ew / e.max()) > -35) >= 0.5:
            return w
    return None


def call_windows(per_lang: int, rng: random.Random) -> list[dict]:
    rows = list(read_jsonl(SAMPLE / "02_lid.jsonl"))
    byf = defaultdict(Counter)
    for r in rows:
        if r["duration_s"] >= 4:
            byf[r["file_id"]][r["language"]] += r["duration_s"]
    maj = {f: c.most_common(1)[0][0] for f, c in byf.items()}
    cand = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["duration_s"] >= 4 and r["file_id"] in maj and r["language"] == maj[r["file_id"]] == r["lid_prisma"]:
            cand[r["language"]][r["speaker_id"]].append(r)
    out = []
    for lang, by_spk in sorted(cand.items()):
        spk = sorted(by_spk); rng.shuffle(spk)
        for v in by_spk.values():
            rng.shuffle(v)
        picked, i = [], 0
        while len(picked) < per_lang and any(by_spk[s] for s in spk):     # round-robin over speakers
            s = spk[i % len(spk)]; i += 1
            if by_spk[s]:
                picked.append(by_spk[s].pop())
        for r in picked:
            x, _ = sf.read(SAMPLE / r["audio_path"], dtype="float32")
            for d in DURS:
                w = window(x, d, rng)
                if w is not None:
                    out.append({"source": "call", "true_lang": lang, "dur": d, "parent": r["segment_id"],
                                "file_id": r["file_id"], "speaker_id": r["speaker_id"], "audio": w})
    return out


def fleurs_windows(per_lang: int, rng: random.Random) -> list[dict]:
    out = []
    for lang in ("ta", "ml"):
        d = ROOT / "data" / "fleurs" / "audio" / f"{lang}_in" / "dev"
        files = sorted(d.glob("*.wav")); rng.shuffle(files)
        for k, p in enumerate(files[:per_lang]):
            x, sr = sf.read(p, dtype="float32")
            prof = PROFILES[k % len(PROFILES)]
            y, ysr, _ = apply_channel(x, sr, PRESETS[prof], seed=int(hashlib.sha256(p.name.encode()).hexdigest()[:8], 16))
            y = resample(y, ysr, 16000)
            for dd in DURS:
                w = window(y, dd, rng)
                if w is not None:
                    out.append({"source": "fleurs", "true_lang": lang, "dur": dd, "parent": p.stem, "profile": prof,
                                "file_id": f"fleurs_{p.stem}", "speaker_id": f"fleurs_{p.stem}", "audio": w})
    return out


def build(per_lang: int, seed: int) -> None:
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    rng = random.Random(seed)
    items = call_windows(per_lang, rng) + fleurs_windows(per_lang, rng)
    wdir = OUT / "windows"; wdir.mkdir(parents=True, exist_ok=True)
    for i, it in enumerate(items):
        it["id"] = f"w{i:05d}"
        sf.write(wdir / f"{it['id']}.wav", it["audio"], 16000, subtype="PCM_16")
    print(f"{len(items)} windows: {Counter((i['source'], i['true_lang']) for i in items)}", flush=True)

    m = lid.model(); codes = lid.label_codes(m); idx = [codes.index(l) for l in LANGS]
    for i, it in enumerate(items):
        with torch.no_grad():
            lp = m.classify_batch(torch.from_numpy(it["audio"]).unsqueeze(0))[0].squeeze(0).cpu().numpy()
        it["vox_logp"] = [round(float(v), 4) for v in lp[idx]]
        if i % 200 == 0:
            print(f"voxlingua {i}/{len(items)}", flush=True)

    prisma = Prisma(OUT / "cache" / "prisma")

    def auto(it):
        try:
            o = prisma.transcribe(it["audio"], 16000, "indic-auto")
            return (o.get("detected_language_code") or "")[:2] or None, (o.get("transcript") or "").strip()
        except Exception as e:
            return None, f"__error__ {str(e)[:80]}"
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(auto, items))
    for it, (code, text) in zip(items, res):
        it["prisma_code"], it["prisma_text"] = code, text
        it["lex"], it["lex_n"] = lexlid.score("" if text.startswith("__error__") else text, LANGS)
    for it in items:
        del it["audio"]
    write_jsonl(OUT / "windows.jsonl", items)
    print(f"wrote {len(items)} -> {OUT / 'windows.jsonl'}; prisma errors {sum(i['prisma_text'].startswith('__error__') for i in items)}")


def mms_stage() -> None:
    """Every window through each Indian-language MMS ear (curate/lid.py `ear`): how sure each is, and what it writes.
    Saved after every language, so an interrupted run resumes."""
    items = list(read_jsonl(OUT / "windows.jsonl"))
    xs = [sf.read(OUT / "windows" / f"{it['id']}.wav", dtype="float32")[0] for it in items]
    from curate.lidfuse import candidates
    for it in items:                        # only the plausible languages are asked, as in the pipeline
        it["ear_asked"] = candidates(it["vox_logp"], it["prisma_code"], LANGS)
    for lang in [l for l in LANGS if l != "en"]:
        idx = [i for i, it in enumerate(items) if lang in it["ear_asked"] and lang not in it.get("mms_conf", {})]
        if not idx:
            continue
        for i, (c, t) in zip(idx, lid.ear([xs[i] for i in idx], lang)):
            it = items[i]
            it.setdefault("mms_conf", {})[lang] = c
            it.setdefault("mms_text", {})[lang] = t
        write_jsonl(OUT / "windows.jsonl", items)
        print(f"mms {lang} done ({len(idx)} windows)", flush=True)


def context_eval(items: list[dict], P_new: np.ndarray, P_old: np.ndarray, lc: dict) -> dict:
    """The turn inside its conversation, both ways round:
      own:      the conversation is in the turn's own language (the common case);
      switched: the turn is in another Indian language than its conversation (a real clip given another speaker's
                context), which is what a speaker prior can get wrong.
    Calls: the speaker's language from their other turns on the sample (never the window's own segment). FLEURS
    Tamil/Malayalam has no conversation, so its context is the conversation language taken as known.
    before: the old rules (prior weight 0.6, switch only at 0.9 audio confidence) on the old fusion.
    after:  calibrated length-aware fusion × the Bayesian conversation prior (curate/lid.py conversation_prior)."""
    from curate.lid import conversation_prior
    rows = list(read_jsonl(SAMPLE / "02_lid.jsonl"))
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker_id"]].append(r)

    def spk_dist(spk, exclude):
        v = np.zeros(len(LANGS))
        for r in by_spk[spk]:
            if r["segment_id"] != exclude and r["duration_s"] >= lc["short_s"]:
                v[LANGS.index(r["language"])] += r["duration_s"]
        return v / v.sum() if v.sum() else None

    def before(p, spk, d):                         # the rule this change replaces, verbatim
        prior = (spk * 0.999 + 0.001 / len(LANGS))
        w = 0.6 if d < lc["short_s"] else 0.18
        post = np.exp(np.log(p + 1e-9) + w * np.log(prior + 1e-9)); post /= post.sum()
        fin, top = int(post.argmax()), int(prior.argmax())
        if fin != top and LANGS[fin] != "en" and p[fin] < 0.9 and prior[top] >= 0.6:
            fin = top
        return fin

    def after(p, spk, d):
        return int((p * conversation_prior(spk, LANGS, lc)).argmax())

    rng = random.Random(0)
    spk_by_lang = defaultdict(set)
    for it in items:
        if it["source"] == "call":
            spk_by_lang[it["true_lang"]].add(it["speaker_id"])
    res = defaultdict(lambda: defaultdict(list))
    for n, it in enumerate(items):
        y = LANGS.index(it["true_lang"])
        for setting in ("own", "switched"):
            if it["source"] == "call":
                if setting == "own":
                    spk = spk_dist(it["speaker_id"], it["parent"])
                else:
                    spk = spk_dist(rng.choice(sorted(s for l, ss in spk_by_lang.items() if l != it["true_lang"] for s in ss)), None)
            else:
                other = {"ta": "ml", "ml": "ta"}[it["true_lang"]]
                spk = np.eye(len(LANGS))[LANGS.index(it["true_lang"] if setting == "own" else other)]
            if spk is None:
                continue
            key = f"{it['source']} {it['dur']:g}s"
            res[key][f"before {setting}"].append(before(P_old[n], spk, it["dur"]) == y)
            a = after(P_new[n], spk, it["dur"])
            res[key][f"after {setting}"].append(a == y)
            held = a != int(P_new[n].argmax())
            for tau in (0.7, 0.8, 0.9):           # sent to review: held by the conversation against a sure turn
                res[key][f"review@{tau} {setting}"].append(held and P_new[n].max() >= tau)
            res[key][f"after right or reviewed {setting}"].append(
                a == y or (held and P_new[n].max() >= lc.get("switch_review", 0.7)))
    out = {}
    for key, d in res.items():
        acc = {k: round(float(np.mean(v)), 3) for k, v in d.items() if not k.startswith("review@")}
        acc["sent_to_review"] = {k: round(float(np.mean(v)), 3) for k, v in d.items() if k.startswith("review@")}
        gain_own = acc["after own"] - acc["before own"]
        loss_sw = acc["before switched"] - acc["after switched"]
        acc["break_even_switch_rate"] = round(gain_own / (gain_own + loss_sw), 3) if gain_own > 0 and loss_sw > 0 else None
        acc["n"] = len(d["after own"])
        out[key] = acc
    return out


def evaluate() -> None:
    import yaml
    from curate import lidfuse
    lc = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["lid"]
    items = list(read_jsonl(OUT / "windows.jsonl"))
    have_mms = all("mms_text" in i for i in items)
    use = ("vox", "prisma_cm")    # the others were measured and earned nothing (see the ablation in lid_weights.json)
    ablate = [("vox", "prisma"), ("vox", "prisma", "words"), ("vox", "prisma", "ear"), ("vox", "prisma", "sounds"),
              ("vox", "prisma", "words", "ear", "sounds")] if have_mms else [("vox", "prisma", "words")]
    lidfuse.fit_and_eval(items, LANGS, use, ablate, verbose=False)
    y = np.array([LANGS.index(i["true_lang"]) for i in items])
    dur = np.array([i["dur"] for i in items])
    P_new = lidfuse.cv_posterior(items, LANGS, use)
    P_old = lidfuse.today(items, LANGS, lc.get("voxlingua_temperature", 1.0), lc.get("prisma_auto_acc", 0.9))
    calib = {}
    for d in sorted(set(dur)):
        m = dur == d
        calib[f"{d:g}s"] = {f"{name} {k}": round(float(v), 3) for name, P in (("before", P_old), ("after", P_new))
                            for k, v in (("accuracy", np.mean(P[m].argmax(1) == y[m])), ("confidence", P[m].max(1).mean()),
                                         ("ece", lidfuse.ece(P[m], y[m])))}
    W = lidfuse.load()
    W["measured"]["calibration"] = calib
    W["measured"]["in_conversation"] = context_eval(items, P_new, P_old, lc)
    W["measured"]["switch_rate"] = {"value": lc["switch_rate"], "how": "on the sample, 2 of 1,504 turns of 4 s or "
                                    "more, where language ID is reliable, are in another Indian language than their speaker's"}
    lidfuse.WEIGHTS.write_text(json.dumps(W, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: W["measured"][k] for k in ("overall", "gain", "calibration", "in_conversation")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--mms", action="store_true")
    ap.add_argument("--per-lang", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.build:
        build(a.per_lang, a.seed)
    if a.mms:
        mms_stage()
    if a.eval:
        evaluate()
