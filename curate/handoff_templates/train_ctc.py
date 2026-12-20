"""Fine-tune a CTC speech model on this bundle. Written by curate's hand-off; needs torch, transformers, soundfile, numpy.

    python train_ctc.py                                   # settings from config.json
    python train_ctc.py --model facebook/wav2vec2-xls-r-300m --epochs 20
    python train_ctc.py --max-steps 3 --limit 16          # a quick check that everything runs

MMS (facebook/mms-*): each language's adapter and output layer are trained from MMS's own adapter for that language,
the way MMS is meant to be fine-tuned; the result is one adapter.<code>.safetensors per language that MMS's
load_adapter reads. Any other CTC model: a character vocabulary is built from the training text and every layer
trains except the convolutional front end; the result is a normal save_pretrained folder.
Validation CER is measured every epoch and the best epoch is kept; the test split is scored once at the end.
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
MMS_CODE = {"hi": "hin", "kn": "kan", "gu": "guj", "bn": "ben", "ta": "tam", "te": "tel", "ml": "mal", "mr": "mar",
            "pa": "pan", "en": "eng", "or": "ory", "ur": "urd", "as": "asm"}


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
    return a.mean(1)


def batches(rows: list[dict], seconds: float, shuffle: bool, seed: int):
    rows = sorted(rows, key=lambda x: x["duration"])           # similar lengths together: less padding
    out, cur, tot = [], [], 0.0
    for x in rows:
        if cur and tot + x["duration"] > seconds:
            out.append(cur); cur, tot = [], 0.0
        cur.append(x); tot += x["duration"]
    if cur:
        out.append(cur)
    if shuffle:
        random.Random(seed).shuffle(out)
    return out


def encode(proc, xs, dev):
    inp = proc.feature_extractor([audio(x) for x in xs], sampling_rate=16000, return_tensors="pt", padding=True,
                                 return_attention_mask=True)
    return inp.input_values.to(dev), inp.get("attention_mask").to(dev) if inp.get("attention_mask") is not None else None


def labels(tok, xs, dev):
    unk = tok.unk_token_id
    ids = [[i for i in tok(norm(x["text"])).input_ids if i != unk] for x in xs]
    n = max(len(i) for i in ids) or 1
    return torch.tensor([i + [-100] * (n - len(i)) for i in ids], device=dev)


def evaluate(model, proc, rows, dev, seconds) -> float | None:
    if not rows:
        return None
    model.eval(); e = c = 0
    with torch.no_grad():
        for xs in batches(rows, seconds, False, 0):
            v, m = encode(proc, xs, dev)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                logits = model(v, attention_mask=m).logits
            for x, h in zip(xs, proc.batch_decode(logits.argmax(-1))):
                a, b = cer(x["text"], h); e += a; c += b
    model.train()
    return e / max(c, 1)


def train(model, proc, tr, va, dev, a, save):
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"  trainable parameters: {sum(p.numel() for p in params) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr)
    per_epoch = len(batches(tr, a.batch_seconds, False, 0))
    total = a.max_steps or max(1, math.ceil(a.epochs * per_epoch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    best, step, epoch, t0 = None, 0, 0, time.time()
    model.train()
    while step < total:
        for xs in batches(tr, a.batch_seconds, True, a.seed + epoch):
            v, m = encode(proc, xs, dev)
            y = labels(proc.tokenizer, xs, dev)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                loss = model(v, attention_mask=m, labels=y).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            if step % 10 == 0 or step == total:
                print(f"  step {step}/{total} loss {loss.item():.3f} ({time.time() - t0:.0f} s)", flush=True)
            if step >= total:
                break
        epoch += 1
        v_cer = evaluate(model, proc, va, dev, a.batch_seconds)
        print(f"  epoch {epoch}: validation CER {v_cer if v_cer is None else round(v_cer, 4)}", flush=True)
        if best is None or (v_cer is not None and v_cer < best):
            best = v_cer if v_cer is not None else best
            save()
    return best


def main():
    cfg = json.loads((HERE / "config.json").read_text()) if (HERE / "config.json").exists() else {}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=cfg.get("model", "facebook/mms-1b-all"))
    ap.add_argument("--langs", default=",".join(cfg.get("langs", [])), help="comma-separated; default: every language in the bundle")
    ap.add_argument("--epochs", type=float, default=cfg.get("epochs", 4))
    ap.add_argument("--lr", type=float, default=cfg.get("lr", 1e-3))
    ap.add_argument("--batch-seconds", type=float, default=cfg.get("batch_seconds", 60), help="audio seconds per batch")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (a quick check)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N segments of each split (a quick check)")
    ap.add_argument("--out", default=str(HERE / "model"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    from transformers import AutoFeatureExtractor, AutoModelForCTC, AutoProcessor, Wav2Vec2CTCTokenizer, Wav2Vec2Processor
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    langs = [l for l in a.langs.split(",") if l]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    metrics = {"model": a.model, "langs": langs, "epochs": a.epochs, "lr": a.lr, "results": {}}
    is_mms = "mms" in a.model.lower()
    if is_mms:
        from safetensors.torch import save_file
        for lang in langs:
            code = MMS_CODE.get(lang, lang)
            tr, va, te = (load(s, [lang], a.limit) for s in ("train", "validation", "test"))
            if not tr:
                continue
            print(f"[{lang}] MMS adapter '{code}': train {len(tr)}, validation {len(va)}, test {len(te)}", flush=True)
            proc = AutoProcessor.from_pretrained(a.model)
            proc.tokenizer.set_target_lang(code)
            model = AutoModelForCTC.from_pretrained(a.model, target_lang=code, ignore_mismatched_sizes=True).to(dev)
            model.freeze_base_model()
            for p in model._get_adapters().values():            # MMS's per-layer adapters and the language's output layer
                p.requires_grad = True
            model.gradient_checkpointing_enable()
            base = evaluate(model, proc, te, dev, a.batch_seconds)
            path = out / f"adapter.{code}.safetensors"
            save = lambda m=model, p=path: save_file({k: v.detach().float().cpu().contiguous() for k, v in m._get_adapters().items()}, str(p))
            best = train(model, proc, tr, va, dev, a, save)
            from safetensors.torch import load_file
            sd = load_file(str(path))
            for k, p in model._get_adapters().items():
                p.data.copy_(sd[k].to(p.dtype))
            metrics["results"][lang] = {"adapter": path.name, "validation_cer": best, "test_cer_before": base,
                                        "test_cer_after": evaluate(model, proc, te, dev, a.batch_seconds)}
            print(f"[{lang}] test CER {base} -> {metrics['results'][lang]['test_cer_after']}", flush=True)
            del model; torch.cuda.empty_cache()
    else:
        tr, va, te = (load(s, langs, a.limit) for s in ("train", "validation", "test"))
        chars = sorted({c for x in tr for c in norm(x["text"]).replace(" ", "|")} - {"|"})
        vocab = {"[PAD]": 0, "[UNK]": 1, "|": 2} | {c: i + 3 for i, c in enumerate(chars)}
        (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        tok = Wav2Vec2CTCTokenizer(str(out / "vocab.json"), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
        proc = Wav2Vec2Processor(feature_extractor=AutoFeatureExtractor.from_pretrained(a.model), tokenizer=tok)
        print(f"[{','.join(langs)}] {a.model}: vocabulary {len(vocab)}, train {len(tr)}, validation {len(va)}, test {len(te)}", flush=True)
        model = AutoModelForCTC.from_pretrained(a.model, vocab_size=len(vocab), pad_token_id=0, ctc_loss_reduction="mean",
                                                ctc_zero_infinity=True, ignore_mismatched_sizes=True, layerdrop=0.0).to(dev)
        model.freeze_feature_encoder()
        def save():
            model.save_pretrained(out); proc.save_pretrained(out)
        best = train(model, proc, tr, va, dev, a, save)
        model = AutoModelForCTC.from_pretrained(out).to(dev)
        metrics["results"]["all"] = {"validation_cer": best, "test_cer": evaluate(model, proc, te, dev, a.batch_seconds)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["results"], indent=2))


if __name__ == "__main__":
    main()
