"""Fine-tune Whisper on this bundle. Written by curate's hand-off; needs torch, transformers, soundfile, numpy.

    python train_whisper.py                               # settings from config.json (default openai/whisper-small)
    python train_whisper.py --model openai/whisper-medium --epochs 5
    python train_whisper.py --check-data                  # read every clip and label, train nothing

Each clip is trained with its own language token, so one model learns every language in the bundle. Validation CER
(greedy decoding) is measured every epoch and the best epoch is saved with save_pretrained; the test split is scored
once at the end.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
# never download and run optimised layer code from the Hub (newer transformers do so by default when `kernels` is
# installed); the stock PyTorch layers train the same model
os.environ.setdefault("USE_HUB_KERNELS", "0")


def norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t).lower()
    return " ".join("".join(" " if unicodedata.category(c)[0] in "PS" else c for c in t).split())


def cer(ref: str, hyp: str) -> tuple[int, int]:
    a, b = norm(ref).replace(" ", ""), norm(hyp).replace(" ", "")
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1], len(a)


def load(split: str, langs, limit: int | None) -> list[dict]:
    p = HERE / "manifests" / f"{split}.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [x | {"path": (p.parent / x["audio_filepath"]).resolve()} for x in rows if not langs or x["lang"] in langs]
    return rows[:limit] if limit else rows


def audio(x: dict) -> np.ndarray:
    a, sr = sf.read(str(x["path"]), dtype="float32", always_2d=True)
    if sr != 16000:
        raise ValueError(f"{x['path']}: {sr} Hz, expected 16000")
    if len(a) > 30 * 16000:
        raise ValueError(f"{x['path']}: longer than Whisper's 30 s window")
    return a.mean(1)


def main():
    cfg = json.loads((HERE / "config.json").read_text()) if (HERE / "config.json").exists() else {}
    names = cfg.get("whisper_languages", {})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=cfg.get("model", "openai/whisper-small"))
    ap.add_argument("--langs", default=",".join(cfg.get("langs", [])))
    ap.add_argument("--epochs", type=float, default=cfg.get("epochs", 5))
    ap.add_argument("--lr", type=float, default=cfg.get("lr", 3e-5))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--freeze-encoder", action="store_true", help="train the decoder only (less memory)")
    ap.add_argument("--check-data", action="store_true", help="read every clip and label, then stop")
    ap.add_argument("--out", default=str(HERE / "model"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    langs = [l for l in a.langs.split(",") if l]
    tr, va, te = (load(s, langs, a.limit) for s in ("train", "validation", "test"))
    missing = sorted({x["lang"] for x in tr + va + te if not names.get(x["lang"])})
    if missing:
        raise SystemExit(f"Whisper has no language token for: {missing}")
    if a.check_data:
        for x in tr + va + te:
            audio(x)
        print(json.dumps({"train": len(tr), "validation": len(va), "test": len(te), "languages": sorted({x['lang'] for x in tr}),
                          "hours": round(sum(x["duration"] for x in tr + va + te) / 3600, 3)}))
        return
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model).to(dev)
    model.config.forced_decoder_ids = None
    if a.freeze_encoder:
        model.model.encoder.requires_grad_(False)
    start = model.config.decoder_start_token_id

    def feats(xs):
        return proc.feature_extractor([audio(x) for x in xs], sampling_rate=16000, return_tensors="pt").input_features.to(dev)

    def targets(xs):
        ids = []
        for x in xs:
            proc.tokenizer.set_prefix_tokens(language=names[x["lang"]], task="transcribe")
            t = proc.tokenizer(x["text"]).input_ids
            ids.append(t[1:] if t and t[0] == start else t)          # the model adds the start token itself
        n = max(map(len, ids))
        return torch.tensor([i + [-100] * (n - len(i)) for i in ids], device=dev)

    def evaluate(rows):
        if not rows:
            return None
        model.eval(); e = c = 0
        with torch.no_grad():
            for lang in sorted({x["lang"] for x in rows}):
                xs_l = [x for x in rows if x["lang"] == lang]
                for i in range(0, len(xs_l), a.batch):
                    xs = xs_l[i:i + a.batch]
                    with torch.autocast("cuda", enabled=dev == "cuda"):
                        out = model.generate(feats(xs), language=names[lang], task="transcribe", max_new_tokens=225)
                    for x, h in zip(xs, proc.batch_decode(out, skip_special_tokens=True)):
                        d, n = cer(x["text"], h); e += d; c += n
        model.train()
        return e / max(c, 1)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    total = a.max_steps or max(1, math.ceil(a.epochs * len(tr) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    before = evaluate(te)
    best, step, epoch, t0 = None, 0, 0, time.time()
    model.train()
    while step < total:
        order = tr[:]; random.Random(a.seed + epoch).shuffle(order)
        for i in range(0, len(order), a.batch):
            xs = order[i:i + a.batch]
            with torch.autocast("cuda", enabled=dev == "cuda"):
                loss = model(input_features=feats(xs), labels=targets(xs)).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            if step % 10 == 0 or step == total:
                print(f"  step {step}/{total} loss {loss.item():.3f} ({time.time() - t0:.0f} s)", flush=True)
            if step >= total:
                break
        epoch += 1
        v = evaluate(va)
        print(f"  epoch {epoch}: validation CER {v if v is None else round(v, 4)}", flush=True)
        if best is None or (v is not None and v < best):
            best = v if v is not None else best
            model.save_pretrained(out); proc.save_pretrained(out)
    model = WhisperForConditionalGeneration.from_pretrained(out).to(dev)
    metrics = {"model": a.model, "langs": langs, "validation_cer": best, "test_cer_before": before, "test_cer_after": evaluate(te)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
