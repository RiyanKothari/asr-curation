"""Stage 2: the language of every segment, decided before transcription.

Why first: Prisma given the wrong language code does not fail. Kannada audio sent as hi-IN came back as fluent-looking
Devanagari nonsense, with no error (measured on this sample). So a wrong language here silently poisons the label.

How:
1. Audio LID (VoxLingua107 ECAPA) on each segment, restricted to the languages we can transcribe.
2. A speaker prior and a recording prior: the duration-weighted language of that speaker's and that file's longer
   segments. Short turns ("haan", "ok") carry little evidence of their own, so the prior weighs more for them.
3. Stage 4 checks again from the text side (script of the transcript); disagreement goes to review.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import soundfile as sf
import torch

from .common import Run, read_jsonl, write_jsonl

PRISMA = {"hi": "hi-IN", "kn": "kn-IN", "gu": "gu-IN", "bn": "bn-IN", "ta": "ta-IN", "te": "te-IN", "ml": "ml-IN",
          "mr": "mr-IN", "pa": "pa-IN", "or": "or-IN", "en": "en-IN", "ur": "ur-IN"}
MMS = {"hi": "hin", "kn": "kan", "gu": "guj", "bn": "ben", "ta": "tam", "te": "tel", "ml": "mal", "mr": "mar",
       "pa": "pan", "or": "ory", "en": "eng", "ur": "urd-script_arabic"}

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


def run(r: Run) -> list[dict]:
    lc = r.cfg["lid"]
    rows = list(read_jsonl(r.path("01_segments.jsonl")))
    P = audio_lid(rows, r, lc["languages"])
    out = with_priors(rows, P, lc["languages"], lc)
    write_jsonl(r.path("02_lid.jsonl"), out)
    return out
