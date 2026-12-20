"""English for every transcript version, so a reviewer who does not read the clip's language can still judge it.

IndicTrans2 (AI4Bharat, MIT licence), the distilled 200M Indic-to-English model at a pinned revision. Its model code
ships with the weights (trust_remote_code) and was read before use. It runs on this machine only: the transcripts are
confidential and never leave it. Every translation is cached by its text, so a clip is translated once.

The model was trained on Indic text written in Devanagari, with language tags in front; AI4Bharat's toolkit
(IndicTransToolkit) does that preparation. The same steps are done here without it: normalise, split punctuation off
words, move the letters to Devanagari, tag. English digits stay digits.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import unicodedata

from .common import Run
from .text import LANG_SCRIPT, SCRIPT_LANGS, script_mix

MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"
REVISION = "d66a2122ad6d28184f3dc3797b652bd80ae3f65f"
FLORES = {"hi": "hin_Deva", "mr": "mar_Deva", "bn": "ben_Beng", "as": "asm_Beng", "pa": "pan_Guru", "gu": "guj_Gujr",
          "or": "ory_Orya", "ta": "tam_Taml", "te": "tel_Telu", "kn": "kan_Knda", "ml": "mal_Mlym", "ur": "urd_Arab"}
BLOCK = {"devanagari": 0x0900, "bengali": 0x0980, "gurmukhi": 0x0A00, "gujarati": 0x0A80, "oriya": 0x0B00,
         "tamil": 0x0B80, "telugu": 0x0C00, "kannada": 0x0C80, "malayalam": 0x0D00}
FIELDS = ("text", "prisma_fixed_text", "prisma_auto_text", "mms_text", "ic_text", "supplied_text")
MAX_CHARS = 600
FILES = ["*.json", "*.py", "model.SRC", "model.TGT", "model.safetensors", "LICENSE"]   # not the duplicate .bin weights

_lock = threading.Lock()
_model = None


class NotInstalled(RuntimeError):
    pass


def language_of(text: str, hint: str | None) -> str | None:
    """The language to read a text as: from its letters, the clip's language breaking a tie (Devanagari: Hindi or
    Marathi). A version can be in another script than the label (that is often why the clip is in review)."""
    mix = script_mix(text)
    if not mix:
        return None
    script = next(iter(mix))
    cands = [c for c in SCRIPT_LANGS.get(script, []) if c in FLORES]
    if not cands:
        return None
    return hint if hint in cands else cands[0]


def to_devanagari(text: str, script: str) -> str:
    """Letter for letter into Devanagari: the nine Brahmic blocks share one layout."""
    base = BLOCK.get(script)
    if base is None or script == "devanagari":
        return text
    out, chars, i = [], list(text), 0
    while i < len(chars):
        o = ord(chars[i]) - base
        if not 0 <= o < 0x80:
            out.append(chars[i])
        elif script == "gurmukhi" and o == 0x70:                       # tippi is an anusvara
            out.append("\u0902")
        elif script == "gurmukhi" and o == 0x71:                       # addak doubles the next consonant
            if i + 1 < len(chars) and 0x15 <= ord(chars[i + 1]) - base <= 0x39:
                out.append(chr(0x0900 + ord(chars[i + 1]) - base) + "\u094d")
        else:
            c = chr(0x0900 + o)
            out.append(c if unicodedata.name(c, "") else chars[i])
        i += 1
    return unicodedata.normalize("NFC", "".join(out))


_PUNCT = re.compile(r"([.,!?;:\"()\[\]\u0964\u0965\u06d4\u060c\u061f])")
_DIGITS = {0x0966 + k + (b - 0x0900): str(k) for b in BLOCK.values() for k in range(10)}


def prepare(text: str, lang: str) -> str:
    t = unicodedata.normalize("NFC", text).translate(_DIGITS)
    t = t.replace("\u200c", "").replace("\u200d", "")
    t = _PUNCT.sub(r" \1 ", t)
    t = " ".join(t.split())
    script = LANG_SCRIPT.get(lang)
    if script in BLOCK:
        t = to_devanagari(t, script).replace(" \u094d ", "\u094d")
    return f"{FLORES[lang]} eng_Latn {t}"


def detokenize(s: str) -> str:
    s = re.sub(r"\s+([.,!?;:%)\]])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    s = re.sub(r'"\s+(.*?)\s+"', r'"\1"', s)
    s = re.sub(r"\s+(n't|'(?:s|ve|re|ll|d|m|t)\b)", r"\1", s)              # Moses-style "I 've", "don 't"
    return " ".join(s.split())


def installed() -> bool:
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REVISION, local_files_only=True, allow_patterns=FILES)
        return True
    except Exception:
        return False


def download() -> str:
    """Fetch the pinned revision once (the model is gated: accept its terms on Hugging Face first)."""
    import os
    from huggingface_hub import snapshot_download
    from .common import ROOT
    env = ROOT / ".env"
    token = os.environ.get("HF_TOKEN")
    if not token and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"') or None
    return snapshot_download(MODEL, revision=REVISION, token=token, allow_patterns=FILES)


def _files():
    from pathlib import Path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True, allow_patterns=FILES))


class _Tokenizer:
    """IndicTrans2's tokenizer, as its tokenization_indictrans.py defines it, without the transformers base class it
    was written against (transformers 5 changed it): two language tags, then the source sentencepiece pieces mapped
    through dict.SRC.json, then </s>, padded on the left; output ids mapped through dict.TGT.json back to text."""

    def __init__(self, d):
        import sentencepiece as spm
        self.src = json.loads((d / "dict.SRC.json").read_text(encoding="utf-8"))
        self.tgt_rev = {v: k for k, v in json.loads((d / "dict.TGT.json").read_text(encoding="utf-8")).items()}
        self.spm = spm.SentencePieceProcessor(model_file=str(d / "model.SRC"))
        self.unk, self.pad, self.eos = self.src["<unk>"], self.src["<pad>"], self.src["</s>"]
        self.special = {"<s>", "</s>", "<pad>", "<unk>"}

    def __call__(self, texts: list[str], dev):
        import torch
        rows = []
        for t in texts:
            src, tgt, body = t.split(" ", 2)
            rows.append([self.src.get(src, self.unk), self.src.get(tgt, self.unk)]
                        + [self.src.get(p, self.unk) for p in self.spm.EncodeAsPieces(body)][:254] + [self.eos])
        n = max(len(x) for x in rows)
        ids = torch.tensor([[self.pad] * (n - len(x)) + x for x in rows], device=dev)
        mask = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in rows], device=dev)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, ids) -> str:
        toks = [self.tgt_rev.get(int(i), "<unk>") for i in ids]
        return "".join(t for t in toks if t not in self.special).replace("\u2581", " ").strip()


def _onnx_stand_in() -> None:
    """The model's code (written for transformers 4) imports transformers.onnx, which transformers 5 removed, only to
    declare an ONNX-export config that translation never uses. Give it empty classes to subclass; nothing calls them."""
    import importlib.util
    import sys
    import types
    if importlib.util.find_spec("transformers.onnx") is not None:
        return
    onnx, utils = types.ModuleType("transformers.onnx"), types.ModuleType("transformers.onnx.utils")

    class OnnxConfig:
        default_fixed_batch, default_fixed_sequence = 2, 8

    class OnnxSeq2SeqConfigWithPast(OnnxConfig):
        pass

    def compute_effective_axis_dimension(*a, **k):
        raise NotImplementedError("ONNX export is not available here")

    onnx.OnnxConfig, onnx.OnnxSeq2SeqConfigWithPast, onnx.utils = OnnxConfig, OnnxSeq2SeqConfigWithPast, utils
    utils.compute_effective_axis_dimension = compute_effective_axis_dimension
    sys.modules["transformers.onnx"], sys.modules["transformers.onnx.utils"] = onnx, utils


def _load():
    global _model
    if _model is None:
        if not installed():
            raise NotInstalled("The translation model is not on this machine yet. Run once: python -m curate.cli translate-model")
        import os
        os.environ.setdefault("USE_HUB_KERNELS", "0")
        _onnx_stand_in()
        import torch
        tok = _Tokenizer(_files())
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls = get_class_from_dynamic_module("modeling_indictrans.IndicTransForConditionalGeneration", MODEL,
                                            revision=REVISION, local_files_only=True)

        def tie_weights(self, *a, **k):       # transformers 5 passes arguments the model's own tie_weights lacks
            if self.config.share_decoder_input_output_embed:
                self.lm_head.weight = self.model.decoder.embed_tokens.weight
        cls.tie_weights = tie_weights
        model = cls.from_pretrained(MODEL, revision=REVISION, local_files_only=True, use_safetensors=True)
        dev = "cpu"
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1.5e9:
            dev = "cuda"
            model = model.half()
        _model = (tok, model.to(dev).eval(), dev)
    return _model


def _beam(model, ids, mask, k: int = 5, start: int = 2, eos: int = 2, pad: int = 1):
    """Beam search over the model's own forward pass and its own (tuple) cache, which transformers 5's generate() no
    longer drives. One sentence at a time: the encoder runs once, the k beams share it. Scores are length-normalised."""
    import torch
    enc = model.get_encoder()(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
    enc, m = enc.expand(k, -1, -1), mask.expand(k, -1)
    seqs = torch.full((k, 1), start, dtype=torch.long, device=ids.device)
    scores = torch.full((k,), float("-inf"), device=ids.device)
    scores[0] = 0.0
    past, done = None, []
    for _ in range(min(256, 2 * ids.shape[1] + 16)):
        out = model(encoder_outputs=(enc,), attention_mask=m, decoder_input_ids=seqs[:, -1:], past_key_values=past,
                    use_cache=True, return_dict=True)
        logp = out.logits[:, -1].float().log_softmax(-1)
        logp[:, pad] = float("-inf")
        V = logp.shape[-1]
        top = (scores[:, None] + logp).view(-1).topk(2 * k)
        keep, src, new = [], [], []
        for sc, ix in zip(top.values.tolist(), top.indices.tolist()):
            b, t = divmod(ix, V)
            if sc == float("-inf"):
                break
            if t == eos:
                done.append((sc / seqs.shape[1], seqs[b, 1:].tolist()))
            else:
                keep.append(sc); src.append(b); new.append(t)
            if len(keep) == k:
                break
        if len(done) >= k or not keep:
            break
        while len(keep) < k:                                   # pad the beam with dead hypotheses
            keep.append(float("-inf")); src.append(src[0]); new.append(new[0])
        sel = torch.tensor(src, device=ids.device)
        seqs = torch.cat([seqs[sel], torch.tensor(new, device=ids.device)[:, None]], 1)
        scores = torch.tensor(keep, device=ids.device)
        past = tuple(tuple(x.index_select(0, sel) for x in layer) for layer in out.past_key_values)
    if not done:
        done = [(scores[i].item() / seqs.shape[1], seqs[i, 1:].tolist()) for i in range(k)]
    return max(done)[1]


def _key(text: str, lang: str) -> str:
    return hashlib.sha1(f"{MODEL}@{REVISION}|{lang}|{text}".encode()).hexdigest()[:24]


def english(r: Run, texts: list[str], hint: str | None = None) -> list[str | None]:
    """English for each text (None where there is nothing to translate), from the cache when it has it."""
    cache = r.path("cache/translate")
    out: list[str | None] = [None] * len(texts)
    todo: dict[tuple[str, str], list[int]] = {}
    for i, t in enumerate(texts):
        t = (t or "").strip()[:MAX_CHARS]
        lang = language_of(t, hint) if t else None
        if not lang:
            continue
        p = cache / f"{_key(t, lang)}.json"
        if p.exists():
            out[i] = json.loads(p.read_text(encoding="utf-8"))["en"]
        else:
            todo.setdefault((t, lang), []).append(i)
    if todo:
        import torch
        with _lock:
            tok, model, dev = _load()
            items = list(todo)
            for b in range(0, len(items), 8):
                chunk = items[b:b + 8]
                got = []
                for t, lang in chunk:
                    batch = tok([prepare(t, lang)], dev)
                    with torch.inference_mode():
                        got.append(tok.decode(_beam(model, batch["input_ids"], batch["attention_mask"])))
                cache.mkdir(parents=True, exist_ok=True)
                for (t, lang), en in zip(chunk, got):
                    en = detokenize(en)
                    (cache / f"{_key(t, lang)}.json").write_text(json.dumps({"lang": lang, "text": t, "en": en},
                                                                             ensure_ascii=False), encoding="utf-8")
                    for i in todo[(t, lang)]:
                        out[i] = en
    return out


def for_segment(r: Run, x: dict, extra: str | None = None) -> dict:
    """English for every version of one clip, plus the editor's text if the reviewer changed it."""
    fields = [f for f in FIELDS if x.get(f)]
    lc = x.get("language_check") or {}
    texts = [x[f] for f in fields] + ([lc.get("text_supplied_language") or lc.get("text_detected_language")] if lc else [])
    if extra:
        texts.append(extra)
    got = english(r, texts, x.get("language"))
    res = {"model": f"IndicTrans2 ({MODEL.split('/')[1]})", "by_field": dict(zip(fields, got))}
    if lc:
        res["by_field"]["language_check"] = got[len(fields)]
    if extra:
        res["extra"] = got[-1]
    return res
