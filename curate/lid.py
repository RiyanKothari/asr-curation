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


def conversation_prior(spk: np.ndarray, langs: list[str], lc: dict) -> np.ndarray:
    """What the rest of the conversation says before this turn is heard: the speaker's language, except that a turn
    switches to another Indian language at the measured rate (`switch_rate`: 2 of 1,504 long turns on the sample,
    where the language is reliable) and to English at `switch_rate_en`."""
    s, s_en = lc.get("switch_rate", 0.002), lc.get("switch_rate_en", 0.05)
    reg = np.array([l != "en" for l in langs], float)
    en = 1.0 - reg
    return (1 - s - s_en) * spk + s * reg / reg.sum() + (s_en * en if en.any() else 0)


def with_priors(rows: list[dict], P: np.ndarray, langs: list[str], lc: dict) -> list[dict]:
    """Bayes: P(language | this turn, the conversation) ∝ P(language | this turn) × conversation_prior. The turn's own
    posterior must be calibrated for its length (curate/lidfuse.py), or a confident-sounding one-second guess
    outvotes a whole conversation (it did: Gujarati callers' short turns went to Hindi on Prisma's word). The
    speaker's language is taken from their *other* turns of `short_s` or more, never from the turn being decided;
    with none, the recording's other turns; with none, no prior."""
    dur = np.array([r["duration_s"] for r in rows])
    weight = np.where(dur >= lc["short_s"], dur, 0.0)
    by_spk, by_file = defaultdict(lambda: np.zeros(len(langs))), defaultdict(lambda: np.zeros(len(langs)))
    for r, p, w in zip(rows, P, weight):
        by_spk[r["speaker_id"]] += w * p
        by_file[r["file_id"]] += w * p
    out = []
    for r, p, w in zip(rows, P, weight):
        own = w * p
        spk = by_spk[r["speaker_id"]] - own
        if spk.sum() <= 1e-9:
            spk = by_file[r["file_id"]] - own
        if spk.sum() > 1e-9:
            spk = spk / spk.sum()
            prior = conversation_prior(spk, langs, lc)
        else:
            prior = np.ones(len(langs)) / len(langs)
        post = p * prior
        post /= post.sum()
        mine, fin, top = int(p.argmax()), int(post.argmax()), int(prior.argmax())
        out.append(r | {
            "lid_audio": langs[mine], "lid_audio_conf": round(float(p[mine]), 3),
            "lid_turn": langs[mine], "lid_turn_conf": round(float(p[mine]), 3),     # the turn alone, before context
            "lid_prior": langs[top], "lid_prior_conf": round(float(prior[top]), 3),
            "language": langs[fin], "language_conf": round(float(post[fin]), 3),
            "lid_source": "audio" if mine == fin else "speaker_prior",
            # held to the conversation's language against a turn this sure of itself: a person checks (score.py)
            "lid_held": bool(mine != fin and p[mine] >= lc.get("switch_review", 0.7)),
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


def lidfuse_ready(langs: list[str]) -> bool:
    from . import lexlid, lidfuse
    w = lidfuse.load()
    if not w or not set(langs) <= set(w["langs"]):
        return False
    reads_text = bool({"words", "sounds"} & set(w["witnesses"]))      # the sound models need FLEURS text on disk
    return not reads_text or {l for l in langs if l != "en"} <= set(lexlid.models())


def ear(xs: list[np.ndarray], lang: str, batch: int = 16) -> list[tuple[float, str]]:
    """MMS with one language's adapter over many clips, batched (on a 4 GB card each forward pass lifts every layer
    to fp32 and back, so one pass per short clip costs more than the audio). Per clip: how sure that language's ear
    is (mean best-frame log-probability over frames where it hears speech) and its greedy text (no language model)."""
    from . import asr
    asr.set_lang(MMS[lang])
    s = asr.mms()
    proc, m = s["proc"], s["model"]
    out: list = [None] * len(xs)
    order = sorted(range(len(xs)), key=lambda i: len(xs[i]))
    for b0 in range(0, len(order), batch):
        idx = order[b0:b0 + batch]
        enc = proc([xs[i] for i in idx], sampling_rate=16000, return_tensors="pt", padding=True,
                   return_attention_mask=True)
        with torch.no_grad():
            logits = m(enc.input_values.to(s["dev"], torch.float32),
                       attention_mask=enc.attention_mask.to(s["dev"])).logits.float()
        lens = m._get_feat_extract_output_lengths(enc.attention_mask.sum(1)).tolist()
        logp = torch.log_softmax(logits, -1)
        for j, i in enumerate(idx):
            lp = logp[j, : int(lens[j])]
            ids = lp.argmax(-1)
            sp = ids != proc.tokenizer.pad_token_id
            out[i] = (round(float(lp.max(-1).values[sp].mean()) if sp.any() else -9.0, 4), proc.decode(ids))
    return out


def listen(rows: list[dict], r: Run, asked: list[list[str]]) -> list[dict]:
    """Each clip through the ears of its candidate languages (see `ear`). Cached per clip audio."""
    import hashlib
    import json as _json
    cdir = r.path("cache/mms_lid"); cdir.mkdir(parents=True, exist_ok=True)
    paths, out, todo, audio = [], [], defaultdict(list), {}
    for i, row in enumerate(rows):
        raw = (r.work / row["audio_path"]).read_bytes()
        p = cdir / f"{hashlib.sha256(raw).hexdigest()[:24]}.json"
        got = _json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"mms_conf": {}, "mms_text": {}}
        paths.append(p); out.append(got)
        for l in asked[i]:
            if l not in got["mms_conf"]:
                todo[l].append(i)
    for l, idx in todo.items():
        for i in idx:
            if i not in audio:
                audio[i] = sf.read(r.work / rows[i]["audio_path"], dtype="float32")[0][: 20 * 16000]
        for i, (c, t) in zip(idx, ear([audio[i] for i in idx], l)):
            out[i]["mms_conf"][l], out[i]["mms_text"][l] = c, t
        print(f"lid ear {l}: {len(idx)} clips", flush=True)
    for p, o in zip(paths, out):
        p.write_text(_json.dumps(o, ensure_ascii=False), encoding="utf-8")
    return out


def witnesses(rows: list[dict], r: Run, P_raw: np.ndarray, auto: list[dict], P_today: np.ndarray, langs: list[str],
              lc: dict):
    """The learned fusion (curate/lidfuse.py): each witness weighed by what it has earned at this clip length, so a
    one-second turn's posterior says how sure it can be. Witnesses that need MMS passes are asked only for short
    turns and ones the others leave unsettled. Returns (posterior or None, each witness's vote)."""
    none = [None] * len(rows)
    if not lc.get("witnesses", True) or not lidfuse_ready(langs):
        return None, none
    from . import lexlid, lidfuse
    W = lidfuse.load()
    use = tuple(W["witnesses"]); w = np.array(W["weights"])
    dur = np.array([x["duration_s"] for x in rows])
    needs_ears = bool({"ear", "sounds"} & set(use))
    # MMS ears cost a forward pass per candidate language: only for short turns and ones the others leave unsettled
    gate = (dur < lc.get("witness_max_s", 3.5)) | (P_today.max(1) < lc.get("witness_conf", 0.9)) if needs_ears \
        else np.ones(len(rows), bool)
    idx = np.flatnonzero(gate)
    post, votes = P_today.copy(), list(none)
    if not len(idx):
        return post, votes
    asked = [lidfuse.candidates(np.log(P_raw[i] + 1e-12), auto[i]["code"], langs) for i in idx]
    ears = listen([rows[i] for i in idx], r, asked) if needs_ears else [{}] * len(idx)
    ears = [{"mms_conf": {l: e["mms_conf"][l] for l in a}, "mms_text": {l: e["mms_text"][l] for l in a}} if e else e
            for e, a in zip(ears, asked)]
    items = []
    for i, e in zip(idx, ears):
        items.append({"vox_logp": np.log(P_raw[i] + 1e-12), "prisma_code": auto[i]["code"],
                      "lex": lexlid.score(auto[i]["text"], langs)[0] if "words" in use else {}} | e)
    F = lidfuse.channels(items, langs, use, W.get("prisma_confusion"))
    post[idx] = lidfuse.posterior(F, dur[idx], w)
    for n, i in enumerate(idx):
        v = {"voice": langs[int(P_raw[i].argmax())], "prisma": auto[i]["code"]}
        for k, name in (("ear", "ear"), ("sounds", "sounds")):
            if k in use:
                v[name] = langs[int(F[n, :, use.index(k)].argmax())]
        votes[i] = v
    return post, votes


def resolve(rows: list[dict], r: Run, prisma=None) -> list[dict]:
    """The whole language decision for a list of segments; used by this stage and by the self-test alike."""
    lc = r.cfg["lid"]
    langs = lc["languages"]
    P_raw = audio_lid(rows, r, langs)
    P = temper(P_raw, lc.get("voxlingua_temperature", 1.0))
    auto = prisma_auto(rows, r, prisma) if prisma is not None and lc.get("prisma_auto", True) else \
        [{"code": None, "text": "", "model": None}] * len(rows)
    today = fuse(P, auto, langs, lc.get("prisma_auto_acc", 0.9))
    fused, votes = witnesses(rows, r, P_raw, auto, today, langs, lc)
    out = with_priors(rows, today if fused is None else fused, langs, lc)
    for o, p, a, wd in zip(out, P, auto, votes):
        j = int(p.argmax())
        o.update(lid_audio=langs[j], lid_audio_conf=round(float(p[j]), 3), lid_prisma=a["code"],
                 prisma_auto_text=a["text"], prisma_auto_model=a["model"],
                 lid_agree=a["code"] == langs[j] if a["code"] else None, lid_witnesses=wd,
                 lid_fusion="witnesses" if wd else "voxlingua_prisma")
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
