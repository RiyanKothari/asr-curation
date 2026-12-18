"""Close the loop: train a model on the curated data and measure whether the curation made the model better.

A curation pipeline is only as good as the models its data trains. So this stage trains one, the same way on
different selections of the same corpus, and compares them on audio none of them saw:

    base      MMS-1b-all as downloaded (no training)
    curated   trained on the segments the pipeline accepted
    all       trained on every segment, review and reject tiers included (no curation)
    random    trained on a random selection of every segment, the same total duration as `curated`

`curated` vs `random` is the fair test of the filter (same amount of audio, chosen by the pipeline or by chance);
`curated` vs `all` asks whether dropping data paid for itself. Every condition gets the same number of optimiser
steps and the same seed.

What is trained, and why it fits a 4 GB card: MMS keeps a small adapter in each of its 48 transformer layers plus a
per-language output layer. The layers under the top K never change, so their output is computed once per segment and
cached; training then runs only the top K layers, updating their adapters and the output layer (~0.5 M parameters).
The result is a drop-in MMS adapter file (adapter.<lang>.safetensors) that transformers' `load_adapter` reads.

Labels: training and the held-out check use the dataset's transcripts (Prisma's, chosen by the pipeline). The gold
check uses texts whose truth is known: the self-test's known-answer clips, and any outside transcripts supplied with
`curate ingest`. Held-out CER measures fit to the dataset's labels; gold CER measures fit to the truth.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .asr import mms, set_lang, strip_punct
from .lid import MMS
from .audio import to_16k
from .common import Run, read_jsonl
from .text import cer, normalize

STOP = type("StopForward", (Exception,), {})


def _targets(text: str, tok) -> list[int]:
    vocab = tok.get_vocab()
    norm = " ".join(strip_punct(text).lower().split()).replace(" ", tok.word_delimiter_token)
    return [vocab[c] for c in norm if c in vocab]


def _load16k(path: Path) -> np.ndarray:
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return to_16k(a.mean(1), sr)


def extract(items: list[dict], lang: str, k: int, cache: Path) -> None:
    """Cache the input to layer 48-K for each item (fp16 .npy), stopping the forward pass there."""
    todo = [x for x in items if not (cache / f"{x['id']}.npy").exists()]
    if not todo:
        return
    s = mms(); set_lang(MMS[lang])
    m, proc, dev = s["model"], s["proc"], s["dev"]
    layers = m.wav2vec2.encoder.layers
    grab = {}

    def hook(mod, args, kwargs):
        grab["h"] = args[0] if args else kwargs["hidden_states"]
        raise STOP

    h = layers[len(layers) - k].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for i, x in enumerate(todo, 1):
            inp = proc(_load16k(x["audio"]), sampling_rate=16000, return_tensors="pt").input_values.to(dev, torch.float32)
            with torch.no_grad():
                try:
                    m(inp)
                except STOP:
                    pass
            np.save(cache / f"{x['id']}.npy", grab["h"][0].half().cpu().numpy())
            if i % 200 == 0:
                print(f"  features {i}/{len(todo)}", flush=True)
    finally:
        h.remove()


class Top(torch.nn.Module):
    """The top K encoder layers, the final norm and the output layer, in fp32 on their own."""

    def __init__(self, m, k: int):
        super().__init__()
        enc = m.wav2vec2.encoder
        self.layers = torch.nn.ModuleList(copy.deepcopy(l).float() for l in enc.layers[len(enc.layers) - k:])
        for l in self.layers:
            l._forward_pre_hooks.clear(); l._forward_hooks.clear()
            l._forward_pre_hooks_with_kwargs.clear()
        self.norm = copy.deepcopy(enc.layer_norm).float()
        self.head = copy.deepcopy(m.lm_head).float()

    def forward(self, h):
        for l in self.layers:
            h = l(h, attention_mask=None)
        return self.head(self.norm(h))

    def trainable(self, mode: str):
        for n, p in self.named_parameters():
            p.requires_grad = mode == "layers" or "adapter_layer" in n or n.startswith("head.")
        return [p for p in self.parameters() if p.requires_grad]


def decode(top: Top, items: list[dict], cache: Path, proc, dev) -> list[str]:
    top.eval(); out = []
    with torch.no_grad():
        for x in items:
            h = torch.from_numpy(np.load(cache / f"{x['id']}.npy")).float().unsqueeze(0).to(dev)
            out.append(proc.decode(top(h)[0].argmax(-1)).strip())
    return out


def fit(top: Top, items: list[dict], cache: Path, tok, dev, steps: int, mode: str, lr: float, seed: int, accum: int = 8):
    torch.manual_seed(seed); rng = random.Random(seed)
    params = top.trainable(mode)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    blank = tok.pad_token_id
    data = [(x, _targets(x["text"], tok)) for x in items]
    data = [(x, t) for x, t in data if t]
    top.train(); order = []; losses = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(accum):
            if not order:
                order = list(range(len(data))); rng.shuffle(order)
            x, t = data[order.pop()]
            h = torch.from_numpy(np.load(cache / f"{x['id']}.npy")).float().unsqueeze(0).to(dev)
            if h.shape[1] < len(t):
                continue
            logp = torch.log_softmax(top(h)[0], -1)
            loss = torch.nn.functional.ctc_loss(logp.unsqueeze(1), torch.tensor([t], device=dev), torch.tensor([logp.shape[0]]),
                                                torch.tensor([len(t)]), blank=blank, reduction="sum", zero_infinity=True) / len(t)
            (loss / accum).backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        losses.append(tot / accum)
        if (step + 1) % 50 == 0:
            print(f"    step {step + 1}/{steps} loss {np.mean(losses[-50:]):.3f}", flush=True)
    return losses


def bootstrap_diff(a: list[float], b: list[float], w: list[float], n: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap of the (length-weighted) CER difference a - b: its mean and 95% interval."""
    a, b, w = np.array(a), np.array(b), np.array(w, dtype=float)
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        d.append(np.average(a[i], weights=w[i]) - np.average(b[i], weights=w[i]))
    return {"diff": round(float(np.average(a, weights=w) - np.average(b, weights=w)), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def gold_items(r: Run, lang: str) -> list[dict]:
    """Audio whose true transcript is known: self-test known-answer clips, plus outside transcripts from ingest."""
    items = []
    ka = r.path("05_known_answer.jsonl")
    for x in (read_jsonl(ka) if ka.exists() else []):
        if x.get("true_lang") == lang and (r.path("known_answer") / f"{x['segment_id']}.wav").exists():
            items.append({"id": f"gold_{x['segment_id']}", "audio": r.path("known_answer") / f"{x['segment_id']}.wav",
                          "text": x["truth"], "dur": None, "source": f"known_answer:{x['profile']}"})
    ds = r.path("dataset")
    for x in (read_jsonl(ds / "manifest.jsonl") if (ds / "manifest.jsonl").exists() else []):
        if x.get("language") == lang and x.get("supplied_text") and x.get("supplied_text_ok"):
            items.append({"id": f"gold_{x['segment_id']}", "audio": ds / x["audio_filepath"], "text": x["supplied_text"],
                          "dur": x["duration_s"], "source": "supplied_transcript"})
    return items


def run_lang(r: Run, lang: str, k: int = 8, mode: str = "adapters", epochs: float = 4.0, lr: float = 1e-3,
             seed: int = 0, conditions=("curated", "random", "all"), holdout_min: float = 4.0) -> dict:
    ds = r.path("dataset")
    rows = [x for x in read_jsonl(ds / "manifest.jsonl") if x["language"] == lang]
    gold = gold_items(r, lang)
    gold_text = {normalize(x["text"]) for x in gold}
    def item(x):
        return {"id": x["segment_id"], "audio": ds / x["audio_filepath"], "text": x["text"], "dur": x["duration_s"],
                "tier": x["tier"], "file": x["file_id"]}
    # Held out: one whole conversation, never trained on in any condition. The dataset's own dev/test split cuts by
    # speaker group, and in a sample this small one language can land almost wholly in train (Kannada: 1 dev segment),
    # so the experiment picks its own: the smallest recording with at least `holdout_min` accepted minutes.
    acc_min = {}
    for x in rows:
        if x["tier"] == "accept":
            acc_min[x["file_id"]] = acc_min.get(x["file_id"], 0) + x["duration_s"] / 60
    big = sorted((m, f) for f, m in acc_min.items() if m >= holdout_min)
    if len(big) < 2:
        raise ValueError(f"{lang}: needs two recordings with {holdout_min}+ accepted minutes (one to hold out)")
    held_file = big[0][1]
    heldout = [item(x) for x in rows if x["file_id"] == held_file and x["tier"] == "accept"]
    # a known-answer clip's text was taken from a real segment: that segment must not be trained on, or the gold
    # check would score memory, not hearing
    pool = [item(x) for x in rows if x["file_id"] != held_file and normalize(x["text"]) not in gold_text]
    curated = [x for x in pool if x["tier"] == "accept"]
    rng = random.Random(seed)
    target = sum(x["dur"] for x in curated)
    shuffled = pool[:]; rng.shuffle(shuffled); rand, acc = [], 0.0
    for x in shuffled:
        if acc >= target:
            break
        rand.append(x); acc += x["dur"]
    sets = {"curated": curated, "random": rand, "all": pool}
    out_dir = r.path("train") / lang; cache = out_dir / f"feats_k{k}"; cache.mkdir(parents=True, exist_ok=True)
    print(f"[train {lang}] pool {len(pool)} ({sum(x['dur'] for x in pool) / 60:.1f} min), curated {len(curated)} "
          f"({target / 60:.1f} min), random {len(rand)}, held-out {len(heldout)}, gold {len(gold)}", flush=True)
    extract(pool + heldout + gold, lang, k, cache)

    s = mms(); set_lang(MMS[lang]); proc, tok, dev = s["proc"], s["proc"].tokenizer, s["dev"]
    base_top = Top(s["model"], k).to(dev)
    s["model"].to("cpu"); torch.cuda.empty_cache()             # the full model is no longer needed on the card
    steps = max(50, int(epochs * len(curated) / 8))
    evals = {"heldout": heldout, "gold": gold}
    res = {"lang": lang, "heldout_file": held_file, "k": k, "mode": mode, "epochs_of_curated": epochs, "steps": steps, "lr": lr, "seed": seed,
           "sizes": {c: {"segments": len(v), "minutes": round(sum(x["dur"] for x in v) / 60, 1)} for c, v in sets.items()},
           "eval_sizes": {e: len(v) for e, v in evals.items()}, "cer": {}, "per_item": {}}

    def evaluate(name, top):
        res["cer"][name], res["per_item"][name] = {}, {}
        for e, items in evals.items():
            if not items:
                continue
            hyp = decode(top, items, cache, proc, dev)
            c = [cer(x["text"], h) for x, h in zip(items, hyp)]
            w = [max(1, len(x["text"])) for x in items]
            res["cer"][name][e] = round(float(np.average(c, weights=w)), 4)
            res["per_item"][name][e] = c
        print(f"  {name}: {res['cer'][name]}", flush=True)

    evaluate("base", base_top)
    best = None
    for c in conditions:
        top = copy.deepcopy(base_top)
        print(f"  training '{c}' ({len(sets[c])} segments, {steps} steps)", flush=True)
        res.setdefault("loss", {})[c] = [round(v, 3) for v in fit(top, sets[c], cache, tok, dev, steps, mode, lr, seed)][-20:]
        evaluate(c, top)
        if c == "curated":
            best = top
        del top; torch.cuda.empty_cache()

    res["compare"] = {}
    for e, items in evals.items():
        if not items:
            continue
        w = [max(1, len(x["text"])) for x in items]
        for a, b in (("curated", "base"), ("curated", "random"), ("curated", "all")):
            if a in res["per_item"] and b in res["per_item"]:
                res["compare"][f"{e}:{a}-{b}"] = bootstrap_diff(res["per_item"][a][e], res["per_item"][b][e], w)
    if best is not None:
        save_adapter(s["model"], best, lang, k, out_dir)
    (out_dir / "results.json").write_text(json.dumps({k2: v for k2, v in res.items() if k2 != "per_item"}, indent=2))
    (out_dir / "per_item.json").write_text(json.dumps(res["per_item"]))
    s["model"].to(dev)
    return res


def save_adapter(m, top: Top, lang: str, k: int, out_dir: Path) -> Path:
    """Write the curated model as a standard MMS adapter file: the original adapter with the tuned layers swapped in."""
    from safetensors.torch import save_file
    n = len(m.wav2vec2.encoder.layers)
    sd = {key: v.detach().float().cpu().contiguous() for key, v in m._get_adapters().items()}
    tuned = top.state_dict()
    for key in list(sd):
        if key.startswith("lm_head."):
            sd[key] = tuned["head." + key[len("lm_head."):]].float().cpu().contiguous()
        elif ".adapter_layer." in key:
            i = int(key.split(".layers.")[1].split(".")[0])
            if i >= n - k:
                sd[key] = tuned[f"layers.{i - (n - k)}." + key.split(f".layers.{i}.")[1]].float().cpu().contiguous()
    p = out_dir / f"adapter.{lang}.safetensors"
    save_file(sd, str(p))
    return p


def run(r: Run, langs=None, **kw) -> list[dict]:
    langs = langs or [l for l, _ in __import__("collections").Counter(
        x["language"] for x in read_jsonl(r.path("dataset") / "manifest.jsonl") if x["tier"] == "accept").most_common()
        if _ > 150]
    return [run_lang(r, l, **kw) for l in langs]
