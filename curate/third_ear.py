"""A third, independent ear: AI4Bharat's IndicConformer 600M (MIT), and the pre-registered test of what it may decide.

The model repository ships Python meant to run with trust_remote_code. That code is not run here: this module loads the
same files (a TorchScript preprocessor, ONNX encoder and CTC decoder, the vocabulary and per-language masks) from a
pinned revision and repeats its greedy CTC decoding, which is a dozen lines.

The rule it is tested for, and the split of the known-answer exam, were committed before the model was downloaded
(docs/V2.md, section 21). `evaluate` implements that rule exactly; nothing in it was chosen after seeing output.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .common import ROOT, Run, read_jsonl, write_jsonl
from .text import cer, numbers

REPO = "ai4bharat/indic-conformer-600m-multilingual"
REVISION = "2a77d305038dfc502fd9464e7d028b90381976cb"
CACHE_VERSION = f"indicconformer-600m/{REVISION[:8]}/ctc/1"
LANGS = {"as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa",
         "sat", "sd", "ta", "te", "ur"}
BLANK = 256

# Pre-registered (docs/V2.md section 21): the only issues a promotion may clear, the thresholds dev may choose
# from, and the minimum share of eligible review minutes the rule must promote to be worth shipping.
TRANSCRIPT_ISSUES = {"borderline_quality", "models_disagree", "fit_disagrees_with_agreement", "some_speech_unaccounted",
                     "weak_acoustic_fit", "word_not_heard", "too_little_text_for_audio"}
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25)
MIN_PROMOTED_SHARE = 0.10
SHIPPED_T = 0.15        # chosen on the dev half, passed the confirm half (runs/sample/third_ear.preregistered_result.json)


def snapshot() -> Path:
    return ROOT / "models" / "hf" / "models--ai4bharat--indic-conformer-600m-multilingual" / "snapshots" / REVISION


class IndicConformer:
    def __init__(self, folder: Path | None = None):
        import onnxruntime as ort
        import torch
        f = Path(folder or snapshot()) / "assets"
        self.pre = torch.jit.load(str(f / "preprocessor.ts"), map_location="cpu").eval()
        so = ort.SessionOptions()
        self.encoder = ort.InferenceSession(str(f / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.ctc = ort.InferenceSession(str(f / "ctc_decoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.vocab = json.loads((f / "vocab.json").read_text(encoding="utf-8"))
        self.masks = json.loads((f / "language_masks.json").read_text(encoding="utf-8"))

    def transcribe(self, x: np.ndarray, lang: str) -> str:
        import torch
        wav = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            sig, n = self.pre(input_signal=wav, length=torch.tensor([wav.shape[-1]]))
        enc, _ = self.encoder.run(["outputs", "encoded_lengths"], {"audio_signal": sig.numpy(), "length": n.numpy()})
        logits = self.ctc.run(["logprobs"], {"encoder_output": enc})[0][0][:, self.masks[lang]]
        ids = logits.argmax(-1)
        keep = [int(i) for j, i in enumerate(ids) if i != BLANK and (j == 0 or i != ids[j - 1])]
        return "".join(self.vocab[lang][i] for i in keep).replace("\u2581", " ").strip()


class Cached:
    """IndicConformer's text is a pure function of (audio, language): cache it so reruns cost nothing."""

    def __init__(self, cache: Path):
        self.dir = Path(cache); self.dir.mkdir(parents=True, exist_ok=True)
        self.model = None

    def __call__(self, x: np.ndarray, lang: str) -> str:
        h = hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes())
        h.update(f"|{lang}|{CACHE_VERSION}".encode())
        p = self.dir / f"{h.hexdigest()[:32]}.txt"
        if p.exists():
            return p.read_text(encoding="utf-8")
        if self.model is None:
            self.model = IndicConformer()
        t = self.model.transcribe(x, lang)
        tmp = p.with_suffix(".tmp"); tmp.write_text(t, encoding="utf-8"); tmp.replace(p)
        return t


def _mono(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == 16000, f"{path}: {sr} Hz"
    return x


def promote(row: dict, tier: str, why: str, issue_names: list[str]) -> tuple[str, str] | None:
    """The shipped rule: a review segment whose every issue is about the transcript, and whose label IndicConformer
    hears within SHIPPED_T CER, is accepted. Returns the new (tier, reason), or None to leave it alone."""
    t = row.get("ic_text")
    if tier != "review" or t is None or row.get("ic_lang") != row.get("language"):
        return None
    if not ({why.split(":")[0]} | {n.split(":")[0] for n in issue_names}) <= TRANSCRIPT_ISSUES:
        return None
    label, lang = row.get("prisma_text") or "", row.get("language")
    # Added after the pre-registered test, and only ever stricter: one changed number is a character or two of CER,
    # so CER alone let two planted number swaps through. Every number must match as well.
    if sorted(numbers(label, lang)) != sorted(numbers(t, lang)):
        return None
    return ("accept", "third_ear_agrees") if cer(label, t) <= SHIPPED_T else None


def texts(r: Run) -> dict[str, dict]:
    p = r.path("06_third_ear.jsonl")
    return {e["segment_id"]: {"ic_text": e["ic_text"], "ic_lang": e["lang"]} for e in read_jsonl(p)} if p.exists() else {}


def available() -> bool:
    return (snapshot() / "assets" / "encoder.onnx").exists()


def run(r: Run) -> list[dict]:
    """Transcribe every segment and every known-answer clip in a language the model has."""
    ear = Cached(r.path("cache/indicconformer"))
    seg = [s for s in read_jsonl(r.path("04_scored.jsonl")) if s["language"] in LANGS]
    out = []
    for i, s in enumerate(seg, 1):
        t = ear(_mono(r.work / s["audio_path"]), s["language"])
        out.append({"segment_id": s["segment_id"], "lang": s["language"], "ic_text": t, "d": round(cer(s["prisma_text"], t), 4)})
        if i % 100 == 0:
            print(f"third ear: segments {i}/{len(seg)}", flush=True)
    write_jsonl(r.path("06_third_ear.jsonl"), out)
    ka = [k for k in read_jsonl(r.path("05_known_answer.jsonl")) if k["lid"] in LANGS]
    kout = []
    for k in ka:
        t = ear(_mono(r.path("known_answer") / f"{k['segment_id']}.wav"), k["lid"])
        kout.append({"segment_id": k["segment_id"], "lang": k["lid"], "ic_text": t, "d": round(cer(k["prisma_text"], t), 4),
                     "ic_true_cer": round(cer(k["truth"], t), 4)})
    from . import asr
    from .lid import MMS
    asr.use_cache(r.path("cache/mms"))                 # MMS's text on the same clips, for the side-by-side
    for k, o in zip(ka, kout):
        m = asr.mms_pass(_mono(r.path("known_answer") / f"{k['segment_id']}.wav"), MMS[k["lid"]], k["prisma_text"])
        o["mms_true_cer"] = round(cer(k["truth"], m.get("mms_text") or ""), 4)
    write_jsonl(r.path("06_third_ear_known_answer.jsonl"), kout)
    print(f"third ear: {len(out)} segments, {len(kout)} known-answer clips")
    return out


def eligible(s: dict) -> bool:
    """A review segment whose every issue is about the transcript against the audio (pre-registered list)."""
    reasons = {str(i).split(":")[0] for i in (s.get("issues") or [])} | \
        {str(s.get("tier_reason_without_third_ear", s.get("tier_reason", ""))).split(":")[0]}
    return pre_tier(s) == "review" and bool(reasons) and reasons <= TRANSCRIPT_ISSUES


def pre_tier(s: dict) -> str:
    """The tier the pipeline gave before the third ear: the baseline the pre-registered test compares against."""
    return s.get("tier_without_third_ear", s["tier"])


def is_dev(segment_id: str) -> bool:
    """The exam's split, fixed before the model was run: even number in the id = dev, odd = confirm."""
    return int("".join(c for c in segment_id if c.isdigit())) % 2 == 0


def bad_share(rows: list[dict]) -> float | None:
    return (sum(1 - x["label_good"] for x in rows) / len(rows)) if rows else None


def choose_threshold(dev: list[dict]) -> float | None:
    """Largest T whose passed dev clips carry no larger a share of wrong labels than the dev clips accepted today."""
    bar = bad_share([x for x in dev if pre_tier(x) == "accept"])
    ok = [t for t in THRESHOLDS if (b := bad_share([x for x in dev if x["d"] <= t])) is not None and b <= bar]
    return max(ok) if ok else None


def evaluate(r: Run) -> dict:
    ka = {k["segment_id"]: k for k in read_jsonl(r.path("05_known_answer.jsonl"))}
    exam = [ka[e["segment_id"]] | e for e in read_jsonl(r.path("06_third_ear_known_answer.jsonl"))]
    dev = [x for x in exam if is_dev(x["segment_id"])]
    conf = [x for x in exam if not is_dev(x["segment_id"])]
    T = choose_threshold(dev)
    res = {"rule": "docs/V2.md section 21", "revision": REVISION, "threshold": T,
           "dev": {"n": len(dev), "wrong": sum(1 - x["label_good"] for x in dev),
                   "accepted_today_wrong_share": bad_share([x for x in dev if pre_tier(x) == "accept"]),
                   "by_threshold": {t: {"passed": len(p := [x for x in dev if x["d"] <= t]), "wrong_share": bad_share(p)}
                                    for t in THRESHOLDS}}}
    seg = {s["segment_id"]: s for s in read_jsonl(r.path("04_scored.jsonl"))}
    te = {e["segment_id"]: e for e in read_jsonl(r.path("06_third_ear.jsonl"))}
    elig = [seg[i] for i in te if eligible(seg[i])]
    if T is not None:
        passed = [x for x in conf if x["d"] <= T]
        bar = bad_share([x for x in conf if pre_tier(x) == "accept"])
        promoted = [s for s in elig if te[s["segment_id"]]["d"] <= T]
        share = sum(s["duration_s"] for s in promoted) / max(1e-9, sum(s["duration_s"] for s in elig))
        a = bad_share(passed) is not None and bad_share(passed) <= bar
        b = share >= MIN_PROMOTED_SHARE
        res["confirm"] = {"n": len(conf), "wrong": sum(1 - x["label_good"] for x in conf), "passed": len(passed),
                          "passed_wrong": sum(1 - x["label_good"] for x in passed), "passed_wrong_share": bad_share(passed),
                          "accepted_today_wrong_share": bar, "a_ok": a}
        res["review_queue"] = {"eligible": len(elig), "eligible_min": round(sum(s["duration_s"] for s in elig) / 60, 1),
                               "promoted": len(promoted), "promoted_min": round(sum(s["duration_s"] for s in promoted) / 60, 1),
                               "promoted_share_of_minutes": round(share, 3), "b_ok": b,
                               "by_lang": {l: sum(1 for s in promoted if s["language"] == l) for l in sorted({s["language"] for s in promoted})}}
        res["shipped"] = bool(a and b)
    else:
        res["shipped"] = False
    # reported either way, not gating
    def mean(v): return round(float(np.mean(v)), 4) if v else None
    res["exam_cer_vs_truth"] = {l: {"indicconformer": mean([x["ic_true_cer"] for x in exam if x["lid"] == l]),
                                    "mms": mean([x["mms_true_cer"] for x in exam if x["lid"] == l]),
                                    "prisma_label": mean([x["true_cer"] for x in exam if x["lid"] == l]), "n": sum(1 for x in exam if x["lid"] == l)}
                                for l in sorted({x["lid"] for x in exam})}
    bm = [(s, te[s["segment_id"]]) for s in seg.values() if s.get("benchmark_match") and s["segment_id"] in te]
    res["fleurs_real_speech"] = {"n": len(bm),
                                 "indicconformer_cer": mean([cer(s["benchmark_match"]["reference"], e["ic_text"]) for s, e in bm]),
                                 "prisma_cer": mean([s["benchmark_match"]["prisma_cer_vs_reference"] for s, e in bm])}
    r.path("third_ear.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
