"""Stage 3: two independent transcripts per segment, plus an acoustic fit score.

- Prisma (Gnani's production model), called in the language stage 2 chose. Returns text only: no confidence and no
  timestamps (checked on this sample), so confidence has to be built here.
- MMS-1b-all (Meta), a CTC model trained on different data with per-language adapters. It gives:
    mms_text           its own transcript, for agreement with Prisma
    fit_prisma         how well Prisma's text explains the audio under MMS's acoustic model: the CTC log-likelihood of
                       Prisma's characters, per audio frame, relative to MMS's own best path. Near 0 = Prisma's words
                       are what the audio sounds like; very negative = they are not (wrong words, wrong language, made up)
    oov_prisma         share of Prisma's characters that are not in the language's alphabet (wrong script)

Why two models: if Gnani pseudo-labels with Prisma and trains the next Prisma on it, Prisma's own mistakes come back
as "ground truth". Agreement with a model that learned from different data is what breaks that loop.
"""

from __future__ import annotations

import numpy as np
import soundfile as sf
import torch

from .common import ROOT, Run, read_jsonl, write_jsonl
from .gnani import Prisma, load_env

_mms = {}


def strip_punct(s: str) -> str:
    import unicodedata
    return "".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in s)


def _lift(mod, args, kwargs):
    mod.float()
    return tuple(t.float() if torch.is_tensor(t) else t for t in args), kwargs


def mms():
    if not _mms:
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        mid = "facebook/mms-1b-all"
        proc = AutoProcessor.from_pretrained(mid)
        m = Wav2Vec2ForCTC.from_pretrained(mid, torch_dtype=torch.float16 if dev.startswith("cuda") else torch.float32)
        if dev.startswith("cuda"):
            # Measured on this sample and this GPU (GTX 1650, 4 GB):
            #  - in fp16 the first conv layers overflow: NaN logits;
            #  - fp16 matmuls run 4x slower than fp32 on this chip (0.33 vs 1.29 TFLOPS);
            #  - all-fp32 weights (3.9 GB) do not fit.
            # So weights are STORED in fp16 and each transformer layer is lifted to fp32 only while it runs:
            # 2.3 GB peak, no NaNs, ~10x real time. On a data-centre GPU, plain fp16/bf16 is the right setting.
            m.float()
            layers = m.wav2vec2.encoder.layers
            for layer in layers:
                layer.half()
                layer.register_forward_pre_hook(_lift, with_kwargs=True)
                layer.register_forward_hook(lambda mod, args, out: (mod.half(), out)[1])
        m = m.to(dev).eval()
        _mms.update(proc=proc, model=m, dev=dev, lang=None)
    return _mms


def set_lang(lang: str) -> None:
    s = mms()
    if s["lang"] != lang:
        s["proc"].tokenizer.set_target_lang(lang)
        s["model"].load_adapter(lang)
        s["lang"] = lang


MMS_CACHE_VERSION = "mms-1b-all/3"   # bump when mms_pass's outputs change meaning
_cache = {"dir": None}


def use_cache(path) -> None:
    """MMS results are a pure function of (audio, language, text): cache them so reruns cost seconds, not GPU-hours."""
    from pathlib import Path
    _cache["dir"] = Path(path); _cache["dir"].mkdir(parents=True, exist_ok=True)


def _key(x: np.ndarray, lang: str, ref: str) -> str:
    import hashlib
    h = hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    h.update(f"|{lang}|{ref}|{MMS_CACHE_VERSION}".encode())
    return h.hexdigest()[:32]


def mms_pass(x: np.ndarray, lang: str, ref: str) -> dict:
    if _cache["dir"] is not None:
        import json
        p = _cache["dir"] / f"{_key(x, lang, ref)}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        out = _mms_pass(x, lang, ref)
        tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8"); tmp.replace(p)
        return out
    return _mms_pass(x, lang, ref)


def _mms_pass(x: np.ndarray, lang: str, ref: str) -> dict:
    s = mms()
    set_lang(lang)
    proc, m, dev = s["proc"], s["model"], s["dev"]
    inp = proc(x, sampling_rate=16000, return_tensors="pt").input_values.to(dev, torch.float32)
    with torch.no_grad():
        logits = m(inp).logits[0].float()
    logp = torch.log_softmax(logits, -1)
    T = logp.shape[0]
    ids = logp.argmax(-1)
    text = proc.decode(ids)
    best = float(logp.max(-1).values.sum())
    tok = proc.tokenizer
    vocab = tok.get_vocab()
    norm = " ".join(strip_punct(ref).lower().split()).replace(" ", tok.word_delimiter_token)
    chars = [c for c in norm if c.strip() or c == tok.word_delimiter_token]
    known = [vocab[c] for c in chars if c in vocab]
    oov = 1 - len(known) / max(len(chars), 1)
    blank = tok.pad_token_id
    speech = (ids != blank).cpu().numpy()                     # frames where MMS hears a character being said
    unexplained = float(speech.sum()) * FRAME_S if ref.strip() else 0.0
    if known and len(known) <= T:
        tgt = torch.tensor(known, device=logp.device)
        loss = torch.nn.functional.ctc_loss(logp.unsqueeze(1), tgt.unsqueeze(0), torch.tensor([T]), torch.tensor([len(known)]),
                                            blank=blank, reduction="sum", zero_infinity=True)
        fit = (-float(loss) - best) / T
        frames, path, regret = ctc_align(logp, known, blank)
        unexplained = unexplained_speech(speech, frames)
        delim = vocab.get(tok.word_delimiter_token, -1)
        words = [w for w in strip_punct(ref).lower().split()]
        ws = word_scores(path, regret, known, delim)
        # words made only of characters MMS cannot spell get no score (None): they are unverifiable, not wrong
        word_check = [[w, sc] for w, sc in zip(words, ws)] if len(ws) == len(words) else None
    else:
        fit = float("-inf") if ref.strip() else float("nan")
        word_check = None
    scored = [sc for _, sc in (word_check or []) if sc is not None]
    return {"mms_text": text.strip(), "fit_prisma": round(fit, 4) if np.isfinite(fit) else None,
            "oov_prisma": round(oov, 3), "unexplained_speech_s": round(unexplained, 2), "frames": T,
            "weakest_word": round(min(scored), 3) if scored else None, "word_check": word_check,
            "mms_conf": round(best / T, 4)}   # mean best-path log-prob per frame: how sure this language's model is


FRAME_S = 0.02          # wav2vec2 / MMS frame rate: one output per 20 ms


def ctc_align(logp: torch.Tensor, tokens: list[int], blank: int) -> np.ndarray:
    """Viterbi forced alignment: the frame where each token of the transcript is spoken."""
    lp = logp.cpu().numpy()
    T, S = lp.shape[0], 2 * len(tokens) + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = tokens
    # a skip from s-2 to s is allowed when s is a token different from the token two back
    skip = np.zeros(S, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    emit = lp[:, ext]                                         # [T, S]
    NEG = -1e30
    dp = np.full(S, NEG)
    dp[0], dp[1] = emit[0, 0], emit[0, 1]
    b = np.zeros((T, S), dtype=np.int8)
    step, jump = np.full(S, NEG), np.full(S, NEG)
    for t in range(1, T):
        step[1:] = dp[:-1]
        jump[2:] = np.where(skip[2:], dp[:-2], NEG)
        cand = np.stack([dp, step, jump])
        arg = cand.argmax(0)
        b[t] = arg
        dp = cand[arg, np.arange(S)] + emit[t]
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(b[t, s])
    token_frames = np.full(len(tokens), -1)
    for t in range(T):
        if path[t] % 2 == 1 and token_frames[path[t] // 2] < 0:
            token_frames[path[t] // 2] = t
    # per-frame regret on the forced path: how much worse the transcript's character is than what MMS hears best there
    regret = lp[np.arange(T), ext[path]] - lp.max(1)
    return token_frames, path, regret


def word_scores(path: np.ndarray, regret: np.ndarray, tokens: list[int], delim: int) -> list[float]:
    """One score per word: mean regret over the frames where the alignment says that word's characters are spoken.

    The whole-clip fit averages over hundreds of frames, so a single inserted or substituted word (an amount, a
    name) vanishes in it. Scored word by word, a word the audio does not contain stands out: ~0 when heard, far
    below when not.
    """
    word_of = np.full(len(tokens), -1)
    w = 0
    for i, t in enumerate(tokens):
        if t == delim:
            w += 1
        else:
            word_of[i] = w
    n = w + 1
    tot, cnt = np.zeros(n), np.zeros(n)
    on_token = path % 2 == 1
    widx = word_of[path[on_token] // 2]
    keep = widx >= 0
    np.add.at(tot, widx[keep], regret[on_token][keep])
    np.add.at(cnt, widx[keep], 1)
    return [round(float(a / c), 3) if c else None for a, c in zip(tot, cnt)]


def unexplained_speech(speech: np.ndarray, token_frames: np.ndarray, reach: int = 10) -> float:
    """Seconds of speech (per MMS) further than 0.2 s from any character of the transcript: words left out."""
    tf = token_frames[token_frames >= 0]
    if tf.size == 0:
        return float(speech.sum()) * FRAME_S
    idx = np.flatnonzero(speech)
    if idx.size == 0:
        return 0.0
    pos = np.searchsorted(tf, idx)
    left = np.abs(idx - tf[np.clip(pos - 1, 0, tf.size - 1)])
    right = np.abs(tf[np.clip(pos, 0, tf.size - 1)] - idx)
    return float((np.minimum(left, right) > reach).sum()) * FRAME_S


def acoustic_score(m: dict) -> float:
    """One comparable number for a candidate transcript of a given clip: whole-clip fit, minus speech left out."""
    if m.get("fit_prisma") is None:
        return -99.0
    return m["fit_prisma"] - 0.3 * (m.get("unexplained_speech_s") or 0.0)


def best_of_two(x: np.ndarray, row: dict, fixed_text: str, fixed_model: str | None, margin: float = 0.03) -> dict:
    """Two Gnani model versions transcribe each segment: Prisma with the language code (v2.5) and Prisma's auto mode
    (v3.0, already run for language ID). MMS scores both against the audio; the better-supported one becomes the label.

    The same comparison, aggregated, is a label-free A/B test of the two model versions on real call audio.
    """
    m = mms_pass(x, row["mms_lang"], fixed_text)
    out = {"prisma_text": fixed_text, "prisma_model": fixed_model, "text_source": "fixed_code",
           "prisma_fixed_text": fixed_text, "fit_fixed": m.get("fit_prisma"), **m}
    auto = (row.get("prisma_auto_text") or "").strip()
    if not auto or row.get("lid_prisma") != row.get("language"):
        return out | {"version_winner": None}
    if strip_punct(auto).lower().split() == strip_punct(fixed_text).lower().split():
        return out | {"fit_auto": m.get("fit_prisma"), "versions_cer": 0.0, "version_winner": "same"}
    from .text import cer
    ma = mms_pass(x, row["mms_lang"], auto)
    a, f = acoustic_score(ma), acoustic_score(m)
    winner = "auto" if a > f + margin else "fixed_code" if f > a + margin else "tie"
    out |= {"fit_auto": ma.get("fit_prisma"), "versions_cer": round(cer(fixed_text, auto), 3), "version_winner": winner,
            "word_check_fixed": m.get("word_check"), "word_check_auto": ma.get("word_check")}
    if winner == "auto" or not fixed_text.strip():
        out |= {**ma, "prisma_text": auto, "prisma_model": row.get("prisma_auto_model"), "text_source": "auto"}
    return out


def run(r: Run) -> list[dict]:
    load_env(ROOT / ".env")
    load_env(ROOT.parent / "Agnani" / ".env")          # the key already lives with Diapason; never copied into this repo
    prisma = Prisma(r.path("cache/prisma"))
    use_cache(r.path("cache/mms"))
    rows = list(read_jsonl(r.path("02_lid.jsonl")))
    rows.sort(key=lambda x: x["mms_lang"])            # group by language: one adapter swap per language
    # resume: a crash or a stopped machine loses at most the last 100 segments, never the run
    part = r.path("03_asr.partial.jsonl")
    done = {x["segment_id"]: x for x in read_jsonl(part)} if part.exists() else {}
    out = [done[x["segment_id"]] for x in rows if x["segment_id"] in done]
    rows = [x for x in rows if x["segment_id"] not in done]
    if done:
        print(f"asr: resuming, {len(done)} segments already done", flush=True)
    from concurrent.futures import ThreadPoolExecutor

    def call_prisma(row):
        x, _ = sf.read(r.work / row["audio_path"], dtype="float32")
        try:
            pr = prisma.transcribe(x, 16000, row["prisma_lang"])
            return (pr.get("transcript") or "").strip(), None, pr.get("model")
        except Exception as e:                        # an API failure is recorded, never silently turned into ""
            return "", str(e)[:200], None

    # Prisma is network-bound (one request at a time per key), MMS is GPU-bound: run them side by side
    pool = ThreadPoolExecutor(max_workers=1)
    futures = [pool.submit(call_prisma, row) for row in rows]
    for i, (row, fut) in enumerate(zip(rows, futures), 1):
        x, _ = sf.read(r.work / row["audio_path"], dtype="float32")
        ptxt, perr, pmodel = fut.result()
        try:
            res = best_of_two(x, row, ptxt, pmodel)
        except Exception as e:                        # one segment's model failure is recorded on it, not fatal
            res = {"prisma_text": ptxt, "prisma_model": pmodel, "mms_text": "", "fit_prisma": None, "oov_prisma": None,
                   "unexplained_speech_s": None, "mms_error": f"{type(e).__name__}: {str(e)[:150]}"}
        out.append(row | {"prisma_error": perr} | res)
        if i % 100 == 0:
            write_jsonl(part, out)
        if i % 25 == 0:
            print(f"asr {len(out)}/{len(out) + len(rows) - i}  prisma calls {prisma.calls} cached {prisma.hits}", flush=True)
    out.sort(key=lambda x: x["segment_id"])
    write_jsonl(r.path("03_asr.jsonl"), out)
    part.unlink(missing_ok=True)
    print(f"prisma: {prisma.calls} calls, {prisma.seconds / 60:.1f} min of audio sent, {prisma.hits} from cache")
    return out
