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


def feat_path(cache: Path, x: dict) -> Path:
    """A segment's cached features, keyed by its audio bytes as well as its id: a re-cut segment keeps its id."""
    import hashlib
    h = hashlib.sha256(Path(x["audio"]).read_bytes()).hexdigest()[:12]
    return cache / f"{x['id']}_{h}.npy"


def extract(items: list[dict], lang: str, k: int, cache: Path) -> None:
    """Cache the input to layer 48-K for each item (fp16 .npy), stopping the forward pass there."""
    todo = [x for x in items if not feat_path(cache, x).exists()]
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
            np.save(feat_path(cache, x), grab["h"][0].half().cpu().numpy())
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
        """adapters: MMS's per-layer adapters + the output layer (~0.5 M parameters, the light, standard MMS recipe).
        top4: additionally every weight of the top 4 layers (~80 M): enough capacity for label quality to matter."""
        k = len(self.layers)
        for n, p in self.named_parameters():
            whole = mode == "layers" or (mode == "top4" and n.startswith("layers.") and int(n.split(".")[1]) >= k - 4)
            p.requires_grad = whole or "adapter_layer" in n or n.startswith("head.")
        return [p for p in self.parameters() if p.requires_grad]


def decode(top: Top, items: list[dict], cache: Path, proc, dev) -> list[str]:
    top.eval(); out = []
    with torch.no_grad():
        for x in items:
            h = torch.from_numpy(np.load(feat_path(cache, x))).float().unsqueeze(0).to(dev)
            out.append(proc.decode(top(h)[0].argmax(-1)).strip())
    return out


def fit(top: Top, items: list[dict], cache: Path, tok, dev, steps: int, mode: str, lr: float, seed: int, accum: int = 8,
        log=lambda s: print(s, flush=True)):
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
            h = torch.from_numpy(np.load(feat_path(cache, x))).float().unsqueeze(0).to(dev)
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
            log(f"    step {step + 1}/{steps} loss {np.mean(losses[-50:]):.3f}")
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


def experiment_items(r: Run, lang: str, holdout_min: float = 4.0) -> dict:
    """The items one experiment uses: the held-out conversation, the gold clips, and the training pool."""
    ds = r.path("dataset")
    rows = [x for x in read_jsonl(ds / "manifest.jsonl") if x["language"] == lang]
    gold = gold_items(r, lang)
    gold_text = {normalize(x["text"]) for x in gold}
    def item(x):
        return {"id": x["segment_id"], "audio": ds / x["audio_filepath"], "text": x["text"], "dur": x["duration_s"],
                "tier": x["tier"], "file": x["file_id"], "reason": x.get("tier_reason")}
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
    return {"heldout": heldout, "gold": gold, "pool": pool, "held_file": held_file}


def run_lang(r: Run, lang: str, k: int = 8, mode: str = "adapters", epochs: float = 4.0, lr: float = 1e-3,
             seed: int = 0, conditions=("curated", "random", "all"), holdout_min: float = 4.0,
             noise: float = 0.0, suffix: str = "") -> dict:
    e = experiment_items(r, lang, holdout_min)
    heldout, gold, pool, held_file = e["heldout"], e["gold"], e["pool"], e["held_file"]
    curated = [x for x in pool if x["tier"] == "accept"]
    rng = random.Random(seed)
    target = sum(x["dur"] for x in curated)
    shuffled = pool[:]; rng.shuffle(shuffled); rand, acc = [], 0.0
    for x in shuffled:
        if acc >= target:
            break
        rand.append(x); acc += x["dur"]
    # the accept tier as it was before the third ear promoted anything: does what it added make a better model?
    sets = {"curated": curated, "random": rand, "all": pool,
            "curated_before_ear": [x for x in curated if x["reason"] != "third_ear_agrees"]}
    out_dir = r.path("train") / lang; cache = out_dir / f"feats_k{k}"; cache.mkdir(parents=True, exist_ok=True)
    tag = "" if mode == "adapters" else f"_{mode}"
    if noise:
        # the filter's real job: labels that are actually bad. Corrupt a share of the training labels with the
        # self-test's error kinds, let the pipeline score each corrupted label on its audio, and train three ways
        noisy, planted = plant_noise(r, lang, pool, noise, seed)
        sets = {"noisy_all": noisy, "noisy_no_reject": [x for x in noisy if x["tier"] != "reject"],
                "noisy_accept": [x for x in noisy if x["tier"] == "accept"]}
        conditions = tuple(sets)
        tag += f"_noise{int(noise * 100)}"
    tag += suffix                                    # e.g. "_loop3": a review round's model, kept beside the others
    print(f"[train {lang}] pool {len(pool)} ({sum(x['dur'] for x in pool) / 60:.1f} min), curated {len(curated)} "
          f"({target / 60:.1f} min), random {len(rand)}, held-out {len(heldout)}, gold {len(gold)}", flush=True)
    extract(pool + heldout + gold, lang, k, cache)

    s = mms(); set_lang(MMS[lang]); proc, tok, dev = s["proc"], s["proc"].tokenizer, s["dev"]
    base_top = Top(s["model"], k).to(dev)
    s["model"].to("cpu"); torch.cuda.empty_cache()             # the full model is no longer needed on the card
    steps = max(50, int(epochs * len(curated) / 8))
    evals = {"heldout": heldout, "gold": gold}
    res = {"lang": lang, "noise": noise, "heldout_file": held_file, "k": k, "mode": mode, "epochs_of_curated": epochs, "steps": steps, "lr": lr, "seed": seed,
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

    if noise:
        res["planted"] = planted
        ctag = "" if mode == "adapters" else f"_{mode}"
        clean = out_dir / f"per_item{ctag}.json"                   # the clean run's "all": same items, steps, seed, mode
        if clean.exists():
            res["per_item"]["clean_all"] = json.loads(clean.read_text())["all"]
            res["cer"]["clean_all"] = json.loads((out_dir / f"results{ctag}.json").read_text())["cer"]["all"]
        pairs = (("noisy_accept", "noisy_all"), ("noisy_no_reject", "noisy_all"), ("noisy_all", "clean_all"),
                 ("noisy_no_reject", "clean_all"))
    else:
        pairs = (("curated", "base"), ("curated", "random"), ("curated", "all"), ("all", "base"),
                 ("curated", "curated_before_ear"))
    res["compare"] = {}
    for e, items in evals.items():
        if not items:
            continue
        w = [max(1, len(x["text"])) for x in items]
        for a, b in pairs:
            if a in res["per_item"] and b in res["per_item"] and e in res["per_item"][a] and e in res["per_item"][b]:
                res["compare"][f"{e}:{a}-{b}"] = bootstrap_diff(res["per_item"][a][e], res["per_item"][b][e], w)
    if best is not None and mode == "adapters" and not suffix:
        write_evidence(out_dir, lang, base_top, best, evals, cache, proc, dev, r.work)
    if best is not None and mode == "adapters":
        save_adapter(s["model"], best, lang, k, out_dir)
    elif best is not None:
        torch.save({n: p.detach().cpu() for n, p in best.state_dict().items()}, out_dir / f"top{k}{tag}.{lang}.pt")
    (out_dir / f"results{tag}.json").write_text(json.dumps({k2: v for k2, v in res.items() if k2 != "per_item"}, indent=2))
    (out_dir / f"per_item{tag}.json").write_text(json.dumps(res["per_item"]))
    s["model"].to(dev)
    return res


NOISE_KINDS = ["truncate", "drop_middle", "swap_words", "hallucinated_tail", "repetition_loop", "change_number",
               "misaligned_label"]          # the self-test's kinds, minus wrong_language (it needs an API call)


def plant_noise(r: Run, lang: str, pool: list[dict], rate: float, seed: int) -> tuple[list[dict], dict]:
    """Corrupt `rate` of the pool's labels; score every corrupted label on its own audio, exactly as the pipeline would."""
    from .asr import mms_pass, use_cache
    from .score import score_row
    from .selftest import corrupt
    use_cache(r.path("cache/mms"))
    scored = {x["segment_id"]: x for x in read_jsonl(r.path("04_scored.jsonl")) if x["language"] == lang}
    base = json.loads(r.path("04_agree_base.json").read_text()) if r.path("04_agree_base.json").exists() else {}
    rng = random.Random(seed + 1)
    texts = [x["text"] for x in pool]
    picks = set(x["id"] for x in rng.sample(pool, int(rate * len(pool))))
    out, stats, i = [], {"corrupted": 0, "caught_reject": 0, "caught_review": 0, "kinds": {}}, 0
    for x in pool:
        if x["id"] not in picks:
            out.append(x); continue
        row = scored[x["id"]]
        kind = NOISE_KINDS[i % len(NOISE_KINDS)]; i += 1
        bad = corrupt(kind, row, [t for t in texts if t != row["prisma_text"]], rng, None)
        if not bad or bad == row["prisma_text"]:
            out.append(x); continue
        a, _ = sf.read(r.work / row["audio_path"], dtype="float32")
        keep = {k: v for k, v in row.items() if k not in ("signals", "issues", "issue_severity", "quality", "tier",
                                                          "tier_reason", "review_priority", "word_check_fixed", "word_check_auto")}
        sc = score_row(keep | {"prisma_text": bad} | mms_pass(a, row["mms_lang"], bad), r.cfg, base)
        out.append(x | {"text": bad, "tier": sc["tier"], "planted": kind})
        stats["corrupted"] += 1
        stats["caught_reject"] += sc["tier"] == "reject"; stats["caught_review"] += sc["tier"] == "review"
        k = stats["kinds"].setdefault(kind, {"n": 0, "accepted": 0}); k["n"] += 1; k["accepted"] += sc["tier"] == "accept"
    print(f"  planted {stats['corrupted']} bad labels: {stats['caught_reject']} rejected, {stats['caught_review']} "
          f"to review, {stats['corrupted'] - stats['caught_reject'] - stats['caught_review']} accepted", flush=True)
    return out, stats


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


def edit_ops(ref: str, hyp: str) -> dict:
    """Character substitutions, deletions (missed) and insertions (extra) turning ref into hyp, spaces ignored."""
    a, b = normalize(ref).replace(" ", ""), normalize(hyp).replace(" ", "")
    prev = [(j, 0, 0, j) for j in range(len(b) + 1)]          # (cost, subs, dels, ins)
    for i, x in enumerate(a, 1):
        cur = [(i, 0, i, 0)]
        for j, y in enumerate(b, 1):
            d, s_, ins = prev[j], prev[j - 1], cur[j - 1]
            cur.append(min((d[0] + 1, d[1], d[2] + 1, d[3]), (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                           (s_[0] + (x != y), s_[1] + (x != y), s_[2], s_[3])))
        prev = cur
    _, sub, dele, ins = prev[-1]
    return {"sub": sub, "del": dele, "ins": ins, "chars": len(a)}


def write_evidence(out_dir: Path, lang: str, base: Top, tuned: Top, evals: dict, cache: Path, proc, dev, root: Path) -> dict:
    """Clip by clip: what the untrained model and the model trained on curated data wrote, against the label.

    Kept in the (git-ignored) run folder only: it holds transcripts of confidential audio."""
    items, summary = [], {}
    for e, xs in evals.items():
        if not xs:
            continue
        hb, ht = decode(base, xs, cache, proc, dev), decode(tuned, xs, cache, proc, dev)
        s = {"n": len(xs), "better": 0, "same": 0, "worse": 0, "ops_base": {"sub": 0, "del": 0, "ins": 0, "chars": 0},
             "ops_trained": {"sub": 0, "del": 0, "ins": 0, "chars": 0}}
        for x, b, t in zip(xs, hb, ht):
            cb, ct = cer(x["text"], b), cer(x["text"], t)
            ob, ot = edit_ops(x["text"], b), edit_ops(x["text"], t)
            for k in ("sub", "del", "ins", "chars"):
                s["ops_base"][k] += ob[k]; s["ops_trained"][k] += ot[k]
            s["better" if ct < cb - 1e-9 else "worse" if ct > cb + 1e-9 else "same"] += 1
            try:
                audio = Path(x["audio"]).resolve().relative_to(Path(root).resolve()).as_posix()
            except ValueError:
                audio = None
            items.append({"id": x["id"], "eval": e, "audio": audio, "label": x["text"], "base": b, "trained": t,
                          "cer_base": round(cb, 4), "cer_trained": round(ct, 4)})
        summary[e] = s
    out = {"lang": lang, "summary": summary, "items": items}
    (out_dir / "evidence.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def load_adapter_into(top: Top, path: Path, n_layers: int) -> Top:
    """The inverse of save_adapter: put a saved MMS adapter file's tuned weights into a Top."""
    from safetensors.torch import load_file
    k, sd, own = len(top.layers), load_file(str(path)), top.state_dict()
    for key, v in sd.items():
        if key.startswith("lm_head."):
            own["head." + key[len("lm_head."):]] = v
        elif ".adapter_layer." in key:
            i = int(key.split(".layers.")[1].split(".")[0])
            if i >= n_layers - k:
                own[f"layers.{i - (n_layers - k)}." + key.split(f".layers.{i}.")[1]] = v
    top.load_state_dict(own)
    return top


def evidence(r: Run, langs=None, k: int = 8) -> list[dict]:
    """Per-clip evidence for languages already trained: decode with the saved curated adapter, no retraining."""
    out = []
    for p in sorted(r.path("train").glob("*/adapter.*.safetensors")):
        lang = p.parent.name
        res_p = p.parent / "results.json"
        if (langs and lang not in langs) or not res_p.exists():
            continue
        e = experiment_items(r, lang)
        if e["held_file"] != json.loads(res_p.read_text())["heldout_file"]:
            print(f"  {lang}: held-out conversation changed since training; retrain first", flush=True)
            continue
        cache = p.parent / f"feats_k{k}"
        evals = {"heldout": e["heldout"], "gold": e["gold"]}
        extract(e["heldout"] + e["gold"], lang, k, cache)
        s = mms(); set_lang(MMS[lang]); dev = s["dev"]
        base = Top(s["model"], k).to(dev)
        tuned = load_adapter_into(copy.deepcopy(base), p, len(s["model"].wav2vec2.encoder.layers))
        ev = write_evidence(p.parent, lang, base, tuned, evals, cache, s["proc"], dev, r.work)
        print(f"  {lang}: " + json.dumps({e2: {k2: v[k2] for k2 in ('better', 'same', 'worse')} for e2, v in ev['summary'].items()}), flush=True)
        out.append(ev)
        del base, tuned; torch.cuda.empty_cache()
    return out
