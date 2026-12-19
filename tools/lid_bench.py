"""Short-clip language-ID benchmark from real speech, with the language known.

Two sources, both real people:
  call:   the sample's own calls. Long segments (>= 4 s) whose language is near-certain (the file's majority language,
          the fused decision and Prisma's own detection all agree) are cut into 1.0 / 1.5 / 2.0 / 3.0 s windows. Same
          phones, speakers and noise as the real short turns, with a truth the short turn itself never has.
  fleurs: FLEURS dev read speech in Tamil, Malayalam, Punjabi and Hindi (the sample has no Malayalam or Punjabi call),
          passed through the phone line simulator (clean, landline, fan room, street, market), then cut the same way.
          FLEURS dev and test share speakers, so folds group FLEURS clips by voice (tools/fleurs_speakers.py).

Every window goes through VoxLingua and Prisma indic-auto, and the lexical witness scores Prisma's words. Features go
to runs/lidbench/windows.jsonl; `--eval` prints accuracy per witness, per source and per window length.

    python tools/lid_bench.py --build          # cut windows, run the witnesses (Prisma calls are cached)
    python tools/lid_bench.py --add pa,hi      # more FLEURS languages, appended
    python tools/fleurs_speakers.py            # who is speaking in each FLEURS recording
    python tools/lid_bench.py --mms --eval
Experiments kept for the record (docs/V2.md section 12): --pair-ears, --two-readings, --embed and --pool (the retrained
voice head; measured in the ablation when its files exist).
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


def call_windows(per_lang: int, rng: random.Random, exclude: set | None = None) -> list[dict]:
    rows = list(read_jsonl(SAMPLE / "02_lid.jsonl"))
    byf = defaultdict(Counter)
    for r in rows:
        if r["duration_s"] >= 4:
            byf[r["file_id"]][r["language"]] += r["duration_s"]
    maj = {f: c.most_common(1)[0][0] for f, c in byf.items()}
    cand = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["duration_s"] >= 4 and r["file_id"] in maj and r["language"] == maj[r["file_id"]] == r["lid_prisma"] \
                and r["segment_id"] not in (exclude or set()):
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


def fleurs_windows(per_lang: int, rng: random.Random, langs=("ta", "ml"), split: str = "dev") -> list[dict]:
    out = []
    for lang in langs:
        d = ROOT / "data" / "fleurs" / "audio" / f"{lang}_in" / split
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
    rng = random.Random(seed)
    items = call_windows(per_lang, rng) + fleurs_windows(per_lang, rng)
    witnesses(items, start=0)
    write_jsonl(OUT / "windows.jsonl", items)


def add(langs: list[str], per_lang: int, seed: int) -> None:
    """More FLEURS dev languages appended to the benchmark, the existing windows (and their cached calls) untouched."""
    old = list(read_jsonl(OUT / "windows.jsonl"))
    have = {i["true_lang"] for i in old if i["source"] == "fleurs"}
    new = fleurs_windows(per_lang, random.Random(seed + 1), [l for l in langs if l not in have])
    witnesses(new, start=len(old))
    write_jsonl(OUT / "windows.jsonl", old + new)


def fresh(per_lang: int, seed: int) -> None:
    """Call windows from parent segments the benchmark never used, for a confirmatory test (docs/V2.md section 13).
    Written to runs/lidbench/fresh_windows.jsonl, never mixed into the benchmark."""
    used = {i["parent"] for i in read_jsonl(OUT / "windows.jsonl") if i["source"] == "call"}
    items = call_windows(per_lang, random.Random(seed + 101), exclude=used)
    witnesses(items, start=100000)
    write_jsonl(OUT / "fresh_windows.jsonl", items)


def witnesses(items: list[dict], start: int) -> None:
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    wdir = OUT / "windows"; wdir.mkdir(parents=True, exist_ok=True)
    for i, it in enumerate(items):
        it["id"] = f"w{start + i:05d}"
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
    print(f"{len(items)} windows; prisma errors {sum(i['prisma_text'].startswith('__error__') for i in items)}")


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


def embed(xs: list[np.ndarray], bs: int = 32) -> np.ndarray:
    """VoxLingua's 256-number voice embedding (the layer its language classifier reads), batched by length."""
    m = lid.model()
    E = np.zeros((len(xs), 256), np.float32)
    by_len = defaultdict(list)
    for i, x in enumerate(xs):
        by_len[len(x)].append(i)
    for idx in by_len.values():
        for j in range(0, len(idx), bs):
            b = idx[j:j + bs]
            with torch.no_grad():
                e = m.encode_batch(torch.from_numpy(np.stack([xs[i] for i in b])))
            E[b] = e.squeeze(1).cpu().numpy()
    return E


def embed_stage() -> None:
    items = list(read_jsonl(OUT / "windows.jsonl"))
    E = embed([sf.read(OUT / "windows" / f"{it['id']}.wav", dtype="float32")[0] for it in items])
    np.savez(OUT / "emb.npz", ids=np.array([i["id"] for i in items]), E=E)
    print(f"embedded {len(items)} benchmark windows", flush=True)


def pool_stage(per_lang: int, seed: int) -> None:
    """Training audio for a retrained language head, never a benchmark window:
      call:   the sample's own near-certain long turns (the same rule as the benchmark), cut the same way. Training on a
              conversation is allowed only for windows from other conversations (folds by file, as everywhere).
      fleurs: the FLEURS *test* split (other speakers than the dev split the benchmark uses), through the phone line."""
    rng = random.Random(seed + 7)
    langs = [l for l in LANGS if (ROOT / "data" / "fleurs" / "audio" / f"{l}_in" / "test").exists()]
    items = call_windows(per_lang, rng) + fleurs_windows(10 ** 6, rng, langs, split="test")
    print(f"pool {len(items)}: {Counter((i['source'], i['true_lang']) for i in items)}", flush=True)
    E = embed([i["audio"] for i in items])
    np.savez(OUT / "pool.npz", E=E, lang=np.array([i["true_lang"] for i in items]),
             file_id=np.array([i["file_id"] for i in items]), source=np.array([i["source"] for i in items]),
             dur=np.array([i["dur"] for i in items]))


_SPK: dict | None = None


def group(file_id: str) -> str:
    """What must never be split between training and test: a conversation, or a FLEURS speaker (FLEURS dev and test
    share speakers; tools/fleurs_speakers.py clusters them by voice)."""
    global _SPK
    if not file_id.startswith("fleurs_"):
        return file_id
    if _SPK is None:
        _SPK = json.loads((OUT / "fleurs_speakers.json").read_text(encoding="utf-8"))
    stem = file_id[len("fleurs_"):]
    return "fleurs_" + _SPK[stem] if stem in _SPK else file_id      # already a speaker id


def head_oof(items: list[dict], k: int = 5, C: float = 0.03) -> np.ndarray:
    """Log-probabilities from a language head retrained on the pool, each benchmark window scored by a head that never
    heard its conversation or its speaker."""
    import zlib

    from curate.lidfuse import head_logp, train_head
    B = np.load(OUT / "emb.npz"); bE = dict(zip(B["ids"].tolist(), B["E"]))
    P = np.load(OUT / "pool.npz")
    pf = np.array([zlib.crc32(group(f).encode()) % k for f in P["file_id"]])
    X = np.stack([bE[i["id"]] for i in items])
    fold = np.array([zlib.crc32(group(i["file_id"]).encode()) % k for i in items])
    out = np.zeros((len(items), len(LANGS)))
    for f in range(k):
        te = np.flatnonzero(fold == f)
        out[te] = head_logp(X[te], train_head(P["E"][pf != f], P["lang"][pf != f], C), LANGS)
    return out


def pair_ears(pair: list[str]) -> None:
    """Both ears of a confusable pair on every window (the arbiter is asked whenever the pair is in question, so the
    benchmark must not depend on which ears the candidate rule happened to ask)."""
    items = list(read_jsonl(OUT / "windows.jsonl"))
    for lang in pair:
        idx = [i for i, it in enumerate(items) if lang not in it.get("mms_conf", {})]
        if not idx:
            continue
        xs = [sf.read(OUT / "windows" / f"{items[i]['id']}.wav", dtype="float32")[0] for i in idx]
        for i, (c, t) in zip(idx, lid.ear(xs, lang)):
            items[i].setdefault("mms_conf", {})[lang] = c
            items[i].setdefault("mms_text", {})[lang] = t
        write_jsonl(OUT / "windows.jsonl", items)
        print(f"ear {lang}: {len(idx)} windows", flush=True)


def two_readings(pair: list[str]) -> None:
    """For a confusable pair: Prisma forced into each language, and each transcript aligned to the audio by that
    language's MMS adapter (curate/asr.py `mms_pass`: CTC fit per frame against MMS's own best path, and speech
    the transcript leaves unexplained). Asked for every window of either language and every window the fusion
    puts the pair in its top two. Prisma calls are cached; resumable."""
    from curate import lidfuse
    from curate.asr import mms_pass
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    items = list(read_jsonl(OUT / "windows.jsonl"))
    for i in items:
        i["_g"] = group(i["file_id"])
    P = lidfuse.cv_posterior([i | {"file_id": i["_g"]} for i in items], LANGS, ("vox", "prisma_cm"))
    ab = {LANGS.index(l) for l in pair}
    todo = [n for n, i in enumerate(items) if i["true_lang"] in pair or set(np.argsort(-P[n])[:2]) == ab]
    prisma = Prisma(OUT / "cache" / "prisma")
    for lang in pair:
        need = [n for n in todo if lang not in items[n].get("read", {})]
        xs = {n: sf.read(OUT / "windows" / f"{items[n]['id']}.wav", dtype="float32")[0] for n in need}

        def forced(n, lang=lang, xs=xs):
            try:
                return (prisma.transcribe(xs[n], 16000, lid.PRISMA[lang]).get("transcript") or "").strip()
            except Exception as e:
                return f"__error__ {str(e)[:60]}"
        with ThreadPoolExecutor(4) as ex:
            texts = list(ex.map(forced, need))
        for n, t in zip(need, texts):
            m = mms_pass(xs[n], lid.MMS[lang], "" if t.startswith("__error__") else t)
            items[n].setdefault("read", {})[lang] = {"text": t, "fit": m["fit_prisma"], "unexplained_s": m["unexplained_speech_s"],
                                                      "oov": m["oov_prisma"], "weakest": m["weakest_word"]}
        for i in items:
            i.pop("_g", None)
        write_jsonl(OUT / "windows.jsonl", items)
        print(f"two readings {lang}: {len(need)} windows", flush=True)


def switch_flags(items: list[dict], P: np.ndarray, lc: dict, seed: int = 0) -> list[dict]:
    """Each call window in its own conversation and in another-language speaker's: whether the conversation holds it,
    how sure it was alone, and how much more Prisma's words sound like its own guess than the speaker's language."""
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
    spk_by_lang = defaultdict(set)
    for it in items:
        spk_by_lang[it["true_lang"]].add(it["speaker_id"])
    rng, out = random.Random(seed), []
    for n, it in enumerate(items):
        y = LANGS.index(it["true_lang"])
        for own in (True, False):
            spk = spk_dist(it["speaker_id"], it["parent"]) if own else spk_dist(
                rng.choice(sorted(s for l, ss in spk_by_lang.items() if l != it["true_lang"] for s in ss)), None)
            if spk is None:
                continue
            fin, mine = int((P[n] * conversation_prior(spk, LANGS, lc)).argmax()), int(P[n].argmax())
            out.append({"own": own, "held": fin != mine, "conf": float(P[n][mine]), "right": fin == y,
                        "margin": (it["lex"].get(LANGS[mine], 0) - it["lex"].get(LANGS[fin], 0)) / max(it["lex_n"], 1),
                        "lang": it["true_lang"], "conv": it["file_id"]})
    return out


def save_predictions(items: list[dict], P: np.ndarray, name: str) -> None:
    """Each window's fused decision, for the console's Audio sets page (curate/audiosets.py)."""
    (OUT / f"{Path(name).stem}.predictions.json").write_text(json.dumps(
        {i["id"]: {"language": LANGS[int(p.argmax())], "conf": round(float(p.max()), 4)} for i, p in zip(items, P)}),
        encoding="utf-8")


def confirm_gate() -> None:
    """The pre-registered test (docs/V2.md section 13) on fresh windows, with the committed weights."""
    import yaml
    from curate import lidfuse
    lc = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["lid"]
    W = lidfuse.load()
    items = [i for i in read_jsonl(OUT / "fresh_windows.jsonl") if not i["prisma_text"].startswith("__error__")]
    F = lidfuse.channels(items, LANGS, tuple(W["witnesses"]), W["prisma_confusion"])
    P = lidfuse.posterior(F, np.array([i["dur"] for i in items]), np.array(W["weights"]))
    save_predictions(items, P, "fresh_windows.jsonl")
    R = switch_flags(items, P, lc)
    own = np.array([r["own"] for r in R]); held = np.array([r["held"] for r in R]); conf = np.array([r["conf"] for r in R])
    mg = np.array([r["margin"] for r in R]); right = np.array([r["right"] for r in R]); g = np.array([r["conv"] for r in R])
    lang = np.array([r["lang"] for r in R])

    def metrics(idx, tau, m):
        f = held[idx] & (conf[idx] >= tau) & (mg[idx] >= m)
        return f[own[idx]].mean(), np.mean(right[idx][~own[idx]] | f[~own[idx]])
    rule, gate = (0.7, -np.inf), (0.5, 0.1)
    allx = np.arange(len(R))
    ug = np.unique(g); gi = {u: np.flatnonzero(g == u) for u in ug}; rs = np.random.default_rng(0)
    d = []
    for _ in range(2000):
        idx = np.concatenate([gi[u] for u in rs.choice(ug, len(ug))])
        a, b = metrics(idx, *rule), metrics(idx, *gate)
        d.append((b[0] - a[0], b[1] - a[1]))
    d = np.array(d)
    a, b = metrics(allx, *rule), metrics(allx, *gate)
    rev_ci, sw_ci = np.percentile(d[:, 0], [2.5, 97.5]), np.percentile(d[:, 1], [2.5, 97.5])
    res = {"windows": len(items), "conversations": len(ug), "own_reviewed": [round(a[0], 4), round(b[0], 4)],
           "own_reviewed_change_ci95": rev_ci.round(4).tolist(), "switches_right_or_reviewed": [round(a[1], 4), round(b[1], 4)],
           "switches_change_ci95": sw_ci.round(4).tolist(),
           "gujarati_own_reviewed": [round(metrics(np.flatnonzero(lang == "gu"), *x)[0], 4) for x in (rule, gate)],
           "ship": bool(sw_ci[0] > 0 and rev_ci[1] < 0.01)}
    (OUT / "confirm_gate.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def context_eval(items: list[dict], P_new: np.ndarray, P_old: np.ndarray, lc: dict, by_lang: bool = False) -> dict:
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
                other = {"ta": "ml", "ml": "ta", "pa": "hi", "hi": "pa", "te": "kn", "mr": "hi"}[it["true_lang"]]
                spk = np.eye(len(LANGS))[LANGS.index(it["true_lang"] if setting == "own" else other)]
            if spk is None:
                continue
            key = f"{it['source']} {it['true_lang']} {it['dur']:g}s" if by_lang else f"{it['source']} {it['dur']:g}s"
            res[key][f"before {setting}"].append(before(P_old[n], spk, it["dur"]) == y)
            a = after(P_new[n], spk, it["dur"])
            res[key][f"after {setting}"].append(a == y)
            held = a != int(P_new[n].argmax())
            for tau in (0.5, 0.6, 0.7, 0.8, 0.9):  # sent to review: held by the conversation against a sure turn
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
    for i in items:                   # folds never split a conversation or a FLEURS speaker
        i["file_id"] = group(i["file_id"])
    use = ("vox", "prisma_cm")    # every other witness was measured and earned nothing (ablation in lid_weights.json)
    ablate = [("vox", "prisma"), ("vox", "prisma", "words")]
    emb_ids = set(np.load(OUT / "emb.npz")["ids"].tolist()) if (OUT / "emb.npz").exists() else set()
    if (OUT / "pool.npz").exists() and all(i["id"] in emb_ids for i in items):   # retired head: ablation only
        for i, h in zip(items, head_oof(items)):
            i["head_logp"] = h.tolist()
        ablate += [("vox", "prisma_cm", "head")]
    if have_mms:
        ablate += [("vox", "prisma", "ear"), ("vox", "prisma", "sounds"), ("vox", "prisma", "words", "ear", "sounds")]
    lidfuse.fit_and_eval(items, LANGS, use, ablate, verbose=False)
    y = np.array([LANGS.index(i["true_lang"]) for i in items])
    dur = np.array([i["dur"] for i in items])
    P_new = lidfuse.cv_posterior(items, LANGS, use)
    save_predictions(items, P_new, "windows.jsonl")
    P_old = lidfuse.today(items, LANGS, lc.get("voxlingua_temperature", 1.0), lc.get("prisma_auto_acc", 0.9))
    calib = {}
    for d in sorted(set(dur)):
        m = dur == d
        calib[f"{d:g}s"] = {f"{name} {k}": round(float(v), 3) for name, P in (("before", P_old), ("after", P_new))
                            for k, v in (("accuracy", np.mean(P[m].argmax(1) == y[m])), ("confidence", P[m].max(1).mean()),
                                         ("ece", lidfuse.ece(P[m], y[m])))}
    conf_min = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8")).get("score", {}).get("language_conf_min", 0.6)
    lone = {}
    for d in sorted(set(dur)):                 # a turn with no conversation: what goes wrong without a person seeing it
        m = dur == d
        wrong = P_new[m].argmax(1) != y[m]
        quiet = wrong & (P_new[m].max(1) >= conf_min)
        pa = m & (y == LANGS.index("pa"))
        lone[f"{d:g}s"] = {"wrong": round(float(wrong.mean()), 3), "wrong_unflagged": round(float(quiet.mean()), 3),
                           "flagged": round(float(np.mean(P_new[m].max(1) < conf_min)), 3),
                           "punjabi_as_hindi": round(float(np.mean(P_new[pa].argmax(1) == 0)), 3) if pa.any() else None,
                           "punjabi_as_hindi_unflagged": round(float(np.mean((P_new[pa].argmax(1) == 0) & (P_new[pa].max(1) >= conf_min))), 3) if pa.any() else None}
    W = lidfuse.load()
    W["measured"]["lone_turns"] = lone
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
    ap.add_argument("--add", default="", help="comma-separated FLEURS dev languages to append, e.g. pa,hi")
    ap.add_argument("--pair-ears", default="", help="e.g. pa,hi: both ears on every window")
    ap.add_argument("--two-readings", default="", help="e.g. pa,hi: Prisma forced into each, aligned by MMS")
    ap.add_argument("--fresh", type=int, default=0, help="N new parents per call language, for a confirmatory test")
    ap.add_argument("--confirm-gate", action="store_true")
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--per-lang", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.build:
        build(a.per_lang, a.seed)
    if a.add:
        add(a.add.split(","), a.per_lang, a.seed)
    if a.mms:
        mms_stage()
    if a.fresh:
        fresh(a.fresh, a.seed)
    if a.confirm_gate:
        confirm_gate()
    if a.pair_ears:
        pair_ears(a.pair_ears.split(","))
    if a.two_readings:
        two_readings(a.two_readings.split(","))
    if a.embed:
        embed_stage()
    if a.pool:
        pool_stage(300, a.seed)
    if a.eval:
        evaluate()
