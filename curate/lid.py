"""Stage 2: the language of every segment, decided before transcription.

Why first: Prisma given the wrong language code does not fail. Kannada audio sent as hi-IN came back as fluent-looking
Devanagari nonsense, with no error (measured on this sample). So a wrong language here silently poisons the label.

How (three independent kinds of evidence, fused):
1. Audio LID (VoxLingua107 ECAPA) on each segment, restricted to the languages we can transcribe.
2. Gnani's own language detection: Prisma's `indic-auto` mode returns `detected_language_code`. On the known-answer
   clips it was right 92% of the time against VoxLingua's 69% (Gujarati and Punjabi are where VoxLingua fails).
   It is treated as a noisy classifier of known reliability (`prisma_auto_acc`) and multiplied in.
3. A speaker prior and a recording prior: the duration-weighted language of that speaker's and that file's longer
   segments. Short turns ("haan", "ok") carry little evidence of their own, so the prior weighs more for them.
4. Stage 4 checks again from the text side (script of the transcript); disagreement goes to review.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import soundfile as sf
import torch

from .common import Run, read_jsonl, write_jsonl

PRISMA = {"hi": "hi-IN", "kn": "kn-IN", "gu": "gu-IN", "bn": "bn-IN", "ta": "ta-IN", "te": "te-IN", "ml": "ml-IN",
          "mr": "mr-IN", "pa": "pa-IN", "or": "or-IN", "en": "en-IN", "ur": "ur-IN", "as": "as-IN"}
MMS = {"hi": "hin", "kn": "kan", "gu": "guj", "bn": "ben", "ta": "tam", "te": "tel", "ml": "mal", "mr": "mar",
       "pa": "pan", "or": "ory", "en": "eng", "ur": "urd-script_arabic", "as": "asm"}

_model = None


def model():
    global _model
    if _model is None:
        from speechbrain.inference.classifiers import EncoderClassifier
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        _model = EncoderClassifier.from_hparams("speechbrain/lang-id-voxlingua107-ecapa", savedir="models/lang-id",
                                                run_opts={"device": dev})
    return _model


def label_codes(m) -> list[str]:
    enc = m.hparams.label_encoder
    return [enc.ind2lab[i].split(":")[0].strip() for i in range(len(enc.ind2lab))]


def audio_lid(rows: list[dict], r: Run, langs: list[str], max_s: float = 20) -> np.ndarray:
    """[n_segments, n_langs] probabilities within the allowed set."""
    m = model()
    codes = label_codes(m)
    idx = [codes.index(l) for l in langs]
    out = np.zeros((len(rows), len(langs)))
    for i, row in enumerate(rows):
        x, _ = sf.read(r.work / row["audio_path"], dtype="float32")
        x = x[: int(max_s * 16000)]
        with torch.no_grad():
            logp = m.classify_batch(torch.from_numpy(x).unsqueeze(0))[0].squeeze(0).cpu().numpy()   # log-probs, 107
        z = logp[idx]
        p = np.exp(z - z.max())
        out[i] = p / p.sum()
        if i % 50 == 0:
            print(f"lid {i}/{len(rows)}", flush=True)
    return out


def with_priors(rows: list[dict], P: np.ndarray, langs: list[str], lc: dict) -> list[dict]:
    dur = np.array([r["duration_s"] for r in rows])
    weight = np.where(dur >= lc["short_s"], dur, 0.0)
    by_spk, by_file = defaultdict(lambda: np.zeros(len(langs))), defaultdict(lambda: np.zeros(len(langs)))
    for r, p, w in zip(rows, P, weight):
        by_spk[r["speaker_id"]] += w * p
        by_file[r["file_id"]] += w * p
    out = []
    for r, p in zip(rows, P):
        prior = by_spk[r["speaker_id"]] if by_spk[r["speaker_id"]].sum() > 0 else by_file[r["file_id"]]
        prior = prior / prior.sum() if prior.sum() > 0 else np.ones(len(langs)) / len(langs)
        w = lc["prior_weight"] if r["duration_s"] < lc["short_s"] else lc["prior_weight"] * 0.3
        logpost = np.log(p + 1e-9) + w * np.log(prior + 1e-9)
        post = np.exp(logpost - logpost.max())
        post /= post.sum()
        own, fin, top = int(p.argmax()), int(post.argmax()), int(prior.argmax())
        conf, source = float(post[fin]), "audio" if own == fin else "speaker_prior"
        # Calls switch between a regional language and English, rarely between two regional languages. So a segment
        # leaves its speaker's language only on confident audio evidence, or for English.
        if fin != top and langs[fin] != "en" and p[fin] < lc["switch_conf"] and prior[top] >= lc["prior_min"]:
            fin, conf, source = top, float(prior[top]), "speaker_prior"
        out.append(r | {
            "lid_audio": langs[own], "lid_audio_conf": round(float(p[own]), 3),
            "lid_prior": langs[top], "lid_prior_conf": round(float(prior[top]), 3),
            "language": langs[fin], "language_conf": round(conf, 3),
            "lid_source": source,
            "lid_top3": {langs[j]: round(float(post[j]), 3) for j in np.argsort(-post)[:3]},
            "prisma_lang": PRISMA[langs[fin]], "mms_lang": MMS[langs[fin]],
        })
    return out


def prisma_auto(rows: list[dict], r: Run, prisma) -> list[dict]:
    """Prisma in indic-auto mode, one call per segment: the language it hears, plus its transcript (a newer model)."""
    out = []
    for i, row in enumerate(rows):
        x, _ = sf.read(r.work / row["audio_path"], dtype="float32")
        try:
            o = prisma.transcribe(x, 16000, "indic-auto")
            out.append({"code": (o.get("detected_language_code") or "")[:2] or None,
                        "text": (o.get("transcript") or "").strip(), "model": o.get("model")})
        except Exception as e:                    # recorded, never fatal: audio LID and priors still decide
            out.append({"code": None, "text": "", "model": None, "error": str(e)[:150]})
        if i % 200 == 0:
            print(f"prisma auto-LID {i}/{len(rows)}", flush=True)
    return out


def temper(P: np.ndarray, T: float) -> np.ndarray:
    """Temperature scaling. VoxLingua is overconfident on this audio (mean top probability 0.86 at 69% accuracy on the
    known-answer clips); T is fitted by its own log-loss, not by the fused score, so its confidence means what it says."""
    if T == 1.0:
        return P
    Z = np.log(P + 1e-12) / T
    Z = np.exp(Z - Z.max(1, keepdims=True))
    return Z / Z.sum(1, keepdims=True)


def fuse(P: np.ndarray, auto: list[dict], langs: list[str], acc: float) -> np.ndarray:
    """Naive-Bayes fusion: VoxLingua's posterior times the likelihood of Prisma's call given each true language."""
    Q = np.ones_like(P)
    for i, a in enumerate(auto):
        if a["code"] in langs:
            Q[i] = (1 - acc) / (len(langs) - 1)
            Q[i, langs.index(a["code"])] = acc
    F = P * Q
    return F / F.sum(1, keepdims=True)


def resolve(rows: list[dict], r: Run, prisma=None) -> list[dict]:
    """The whole language decision for a list of segments; used by this stage and by the self-test alike."""
    lc = r.cfg["lid"]
    langs = lc["languages"]
    P = temper(audio_lid(rows, r, langs), lc.get("voxlingua_temperature", 1.0))
    auto = prisma_auto(rows, r, prisma) if prisma is not None and lc.get("prisma_auto", True) else \
        [{"code": None, "text": "", "model": None}] * len(rows)
    out = with_priors(rows, fuse(P, auto, langs, lc.get("prisma_auto_acc", 0.9)), langs, lc)
    for o, p, a in zip(out, P, auto):
        j = int(p.argmax())
        o.update(lid_audio=langs[j], lid_audio_conf=round(float(p[j]), 3), lid_prisma=a["code"],
                 prisma_auto_text=a["text"], prisma_auto_model=a["model"],
                 lid_agree=a["code"] == langs[j] if a["code"] else None)
        if a.get("error"):
            o["prisma_auto_error"] = a["error"]
    return out


def run(r: Run) -> list[dict]:
    from .common import ROOT
    from .gnani import Prisma, load_env
    load_env(ROOT / ".env"); load_env(ROOT.parent / "Agnani" / ".env")
    rows = list(read_jsonl(r.path("01_segments.jsonl")))
    out = resolve(rows, r, Prisma(r.path("cache/prisma")))
    write_jsonl(r.path("02_lid.jsonl"), out)
    agree = [o["lid_agree"] for o in out if o["lid_agree"] is not None]
    print(f"lid: VoxLingua and Prisma auto-detect agree on {sum(agree)}/{len(agree)}; "
          f"final language differs from VoxLingua on {sum(o['language'] != o['lid_audio'] for o in out)}")
    return out
