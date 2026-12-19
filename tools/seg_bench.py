"""Segmentation measured against a known truth (question 1).

The sample has no reference for who spoke when, so the segmenter had never been scored. This builds two-speaker
calls whose turns are known exactly: FLEURS sentences from two different voices (tools/fleurs_speakers.py), taking
turns with pauses, short replies (1-3 s pieces of a sentence) and some overlapping speech, through a phone line.
Each call goes through the segmenter twice, as the pipeline would see it:
  mono    both voices mixed on one channel (the `mono_diarize` route: voice activity + speaker clustering)
  stereo  one voice per channel (the `stereo_split` route)

Scored, per call and overall:
  DER          diarization error rate: missed speech + false speech + wrong speaker, over all speech (10 ms frames,
               0.25 s forgiveness collar at each true boundary, the standard; best one-to-one speaker mapping)
  purity       share of each output utterance's speech that belongs to its main speaker (by duration)
  coverage     share of true speech inside some output utterance
  changes      true speaker changes that have an utterance boundary within 0.5 s
  overlap      true overlaps (both speaking) that the segmenter flagged (overlap or speaker ambiguity > 0)
  speakers     voices found per call (truth: 2)

    python tools/seg_bench.py --calls 24
Writes runs/segbench/{calls/*.wav, truth.jsonl, results.json}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curate import segment as seg  # noqa: E402
from curate.channel._audio import resample  # noqa: E402
from curate.channel.sim import PRESETS, apply_channel  # noqa: E402
from curate.common import ROOT, read_jsonl, write_jsonl  # noqa: E402

OUT = ROOT / "runs" / "segbench"
SR = 16000
LANGS = ["hi", "ta", "ml", "pa", "te", "mr"]
PROFILES = ["clean", "landline", "fan_room", "street", "market"]


def load16(p: Path) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    return resample(x, sr, SR) if sr != SR else x


def trim(x: np.ndarray, db: float = 35) -> np.ndarray:
    """FLEURS clips carry silence at both ends; a turn's truth must be its speech, not the file."""
    hop = SR // 100
    e = np.array([np.mean(x[i:i + hop] ** 2) + 1e-12 for i in range(0, len(x) - hop, hop)])
    act = np.flatnonzero(10 * np.log10(e / e.max()) > -db)
    return x[act[0] * hop: act[-1] * hop + hop] if len(act) else x


def speech_spans(x: np.ndarray, db: float = 35, bridge: float = 0.3) -> list[list[float]]:
    """Where the clean voice is actually speaking (10 ms frames within 35 dB of its loudest), pauses shorter than the
    segmenter's own pause length bridged: the truth for speech, so a phrase pause is not counted as missed speech."""
    hop = SR // 100
    e = np.array([np.mean(x[i:i + hop] ** 2) + 1e-12 for i in range(0, max(1, len(x) - hop), hop)])
    act = 10 * np.log10(e / e.max()) > -db
    spans, start, last = [], None, None
    for k, a in enumerate(act):
        if a:
            if start is None:
                start = k
            elif (k - last) * 0.01 > bridge:
                spans.append([start * 0.01, (last + 1) * 0.01])
                start = k
            last = k
    if start is not None:
        spans.append([start * 0.01, (last + 1) * 0.01])
    return spans


_CENT: dict = {}


def voice_centroid(v: str, files: list[Path]) -> np.ndarray:
    """A FLEURS voice's mean speaker embedding (up to 10 recordings), to check two voices are really two people."""
    if v not in _CENT:
        import torch
        m = seg.speaker_model()
        E = []
        for p in sorted(files)[:10]:
            x = load16(p)[: 8 * SR]
            with torch.no_grad():
                e = m.encode_batch(torch.from_numpy(x).unsqueeze(0)).squeeze().cpu().numpy()
            E.append(e / np.linalg.norm(e))
        c = np.mean(E, 0)
        _CENT[v] = c / np.linalg.norm(c)
    return _CENT[v]


def build_call(k: int, rng: random.Random, spk: dict, out: Path, distinct: float = 0.0) -> dict:
    lang = LANGS[k % len(LANGS)]
    files = defaultdict(list)
    for d in ("dev", "test"):
        for p in sorted((ROOT / "data" / "fleurs" / "audio" / f"{lang}_in" / d).glob("*.wav")):
            if p.stem in spk:
                files[spk[p.stem]].append(p)
    voices = [v for v, fs in files.items() if len(fs) >= 8]
    a, b = rng.sample(sorted(voices), 2)
    # FLEURS voices are themselves clusters (tools/fleurs_speakers.py); two clusters can be one person (measured: two
    # pairs 0.13 apart, against a median 0.78 between different voices). With `distinct`, a pair must be at least that
    # far apart, the line fleurs_speakers.py uses to call two recordings different voices.
    while distinct and 1 - float(voice_centroid(a, files[a]) @ voice_centroid(b, files[b])) < distinct:
        a, b = rng.sample(sorted(voices), 2)
    n_turns = rng.randint(8, 12)
    track = {a: np.zeros(0, np.float32), b: np.zeros(0, np.float32)}
    t, turns = 0.6, []
    pool = {v: rng.sample(files[v], min(len(files[v]), 14)) for v in (a, b)}
    for i in range(n_turns):
        v = (a, b)[i % 2]
        x = trim(load16(pool[v][i // 2 % len(pool[v])]))
        if rng.random() < 0.3:                                   # a short reply: 1-3 s of a sentence
            n = int(rng.uniform(1.0, 3.0) * SR)
            o = rng.randrange(0, max(1, len(x) - n))
            x = x[o:o + n]
        x = x / (np.abs(x).max() + 1e-9) * rng.uniform(0.3, 0.6)
        if i and rng.random() < 0.15:                             # the next speaker starts before the last ends
            start = max(turns[-1]["end"] - rng.uniform(0.3, 1.0), turns[-1]["start"] + 0.5)
        else:
            start = turns[-1]["end"] + rng.uniform(0.2, 1.5) if turns else t
        s0 = int(start * SR)
        for w in (a, b):
            need = s0 + len(x) if w == v else 0
            if len(track[w]) < need:
                track[w] = np.concatenate([track[w], np.zeros(need - len(track[w]), np.float32)])
        track[v][s0:s0 + len(x)] += x
        turns.append({"start": round(start, 3), "end": round(start + len(x) / SR, 3), "speaker": v,
                      "speech": [[round(start + a, 3), round(start + b, 3)] for a, b in speech_spans(x)]})
    n = max(len(track[a]), len(track[b])) + int(0.6 * SR)
    chans = [np.pad(track[v], (0, n - len(track[v]))) for v in (a, b)]
    prof = PROFILES[k % len(PROFILES)]
    seed = int(hashlib.sha256(f"call{k}".encode()).hexdigest()[:8], 16)

    def line(x):
        y, ysr, _ = apply_channel(x, SR, PRESETS[prof], seed=seed)
        return resample(y, ysr, SR).astype(np.float32)
    mono = line(chans[0] + chans[1])
    stereo = [line(c) for c in chans]
    cid = f"call{k:02d}_{lang}"
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / f"{cid}_mono.wav", mono, SR, subtype="PCM_16")
    sf.write(out / f"{cid}_stereo.wav", np.stack(stereo, 1), SR, subtype="PCM_16")
    return {"call": cid, "lang": lang, "profile": prof, "voices": [a, b], "turns": turns, "dur": n / SR}


def frames(spans, n, hop=0.01):
    """[n] speaker index per 10 ms frame (-1 none, -2 several)."""
    lab = np.full(n, -1)
    for s, e, k in spans:
        a, b = int(s / hop), min(n, int(e / hop))
        cur = lab[a:b]
        lab[a:b] = np.where(cur == -1, k, np.where(cur == k, k, -2))
    return lab


def score(truth: dict, utts: list, flags: list, dur: float) -> dict:
    from scipy.optimize import linear_sum_assignment
    n = int(dur / 0.01) + 1
    tv = {v: i for i, v in enumerate(truth["voices"])}
    T = frames([(a, b, tv[x["speaker"]]) for x in truth["turns"] for a, b in x.get("speech", [[x["start"], x["end"]]])], n)
    hs = sorted({u[2] for u in utts})
    hv = {v: i for i, v in enumerate(hs)}
    H = frames([(u[0], u[1], hv[u[2]]) for u in utts], n)
    collar = np.zeros(n, bool)
    for x in truth["turns"]:
        for b in (x["start"], x["end"]):
            collar[max(0, int((b - 0.25) / 0.01)): int((b + 0.25) / 0.01)] = True
    ok = ~collar & (T != -2)                                       # overlap frames are scored separately
    speech = ok & (T >= 0)
    miss = np.sum(speech & (H == -1))
    fa = np.sum(ok & (T == -1) & (H >= 0))
    C = np.zeros((len(tv), max(len(hv), 1)))
    for i in range(len(tv)):
        for j in range(len(hv)):
            C[i, j] = np.sum(speech & (T == i) & (H == j))
    r, c = linear_sum_assignment(-C)
    conf = np.sum(speech & (H >= 0)) - C[r, c].sum()
    der = (miss + fa + conf) / max(speech.sum(), 1)
    pur = []
    for s, e, _ in utts:
        a, b = int(s / 0.01), int(e / 0.01)
        seg_t = T[a:b]
        seg_t = seg_t[seg_t >= 0]
        if len(seg_t):
            pur.append((np.bincount(seg_t).max() / len(seg_t), len(seg_t)))
    cov_lab = frames([(u[0], u[1], 0) for u in utts], n)
    true_speech = T != -1
    changes = [truth["turns"][i]["start"] for i in range(1, len(truth["turns"]))]
    bounds = [u[0] for u in utts] + [u[1] for u in utts]
    found = [any(abs(b - c) <= 0.5 for b in bounds) for c in changes]
    ov = []
    for i in range(1, len(truth["turns"])):
        p, q = truth["turns"][i - 1], truth["turns"][i]
        if q["start"] < p["end"] - 0.1:
            ov.append(any(f and u[0] < p["end"] and u[1] > q["start"] for u, f in zip(utts, flags)))
    ov_spans = [(max(truth["turns"][i - 1]["start"], truth["turns"][i]["start"]), min(truth["turns"][i - 1]["end"], truth["turns"][i]["end"]))
                for i in range(1, len(truth["turns"])) if truth["turns"][i]["start"] < truth["turns"][i - 1]["end"] - 0.1]
    fl = [u for u, f in zip(utts, flags) if f]
    flag_prec = (float(np.mean([any(u[0] < b and u[1] > a for a, b in ov_spans) for u in fl])) if fl else None)
    return {"der": round(float(der), 4), "overlap_flag_precision": None if flag_prec is None else round(flag_prec, 4), "miss": round(float(miss / max(speech.sum(), 1)), 4),
            "false_alarm": round(float(fa / max(speech.sum(), 1)), 4), "confusion": round(float(conf / max(speech.sum(), 1)), 4),
            "purity": round(float(sum(p * w for p, w in pur) / max(sum(w for _, w in pur), 1)), 4),
            "pure_utterances": round(float(np.mean([p >= 0.95 for p, _ in pur])), 4) if pur else None,
            "coverage": round(float(np.sum(true_speech & (cov_lab >= 0)) / max(true_speech.sum(), 1)), 4),
            "changes_found": round(float(np.mean(found)), 4) if found else None, "overlaps": len(ov),
            "overlaps_flagged": round(float(np.mean(ov)), 4) if ov else None, "speakers_found": len(hs),
            "utterances": len(utts), "short_utterances": sum(1 for u in utts if u[1] - u[0] < 1.0)}


def run_routes(c: dict, sc: dict, d: Path) -> dict:
    out = {}
    x = load16(d / f"{c['call']}_mono.wav")
    utt = seg.build_utterances(x, seg.mono_turns(x, c["call"], sc), sc)
    out["mono"] = score(c, [(u.start, u.end, u.speaker) for u in utt], [u.overlap_s > 0 for u in utt], c["dur"])
    st, _ = sf.read(d / f"{c['call']}_stereo.wav", dtype="float32")
    chans = {i: st[:, i] for i in range(2)}
    per = seg.stereo_turns(chans, c["call"], sc)
    utt2 = [(u, i) for i in per for u in seg.build_utterances(chans[i], per[i], sc)]
    out["stereo"] = score(c, [(u.start, u.end, f"ch{i}") for u, i in utt2], [u.overlap_s > 0 for u, _ in utt2], c["dur"])
    return out


def main(n_calls: int, seed: int, merge: float | None, only: str, cluster: str = "", distinct: float = 0.0) -> dict:
    """seed 0 is the shipped set (calls/, results.json); other seeds are fresh calls for a confirmatory test."""
    import yaml
    sc = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["segment"]
    if merge is not None:
        sc["spk_merge"] = merge
    if cluster:
        sc["spk_cluster"], sc["spk_min"] = cluster.split(":")[0], int(cluster.split(":")[1]) if ":" in cluster else 1
    spk = json.loads((ROOT / "runs" / "lidbench" / "fleurs_speakers.json").read_text(encoding="utf-8"))
    d = OUT / ("calls" if seed == 0 else f"calls_seed{seed}")
    tf = OUT / ("truth.jsonl" if seed == 0 else f"truth_seed{seed}.jsonl")
    if tf.exists() and len(list(read_jsonl(tf))) == n_calls and all("speech" in t for x in read_jsonl(tf) for t in x["turns"]):
        calls = list(read_jsonl(tf))
    else:
        rng = random.Random(seed)
        calls = [build_call(k, rng, spk, d, distinct) for k in range(n_calls)]
        write_jsonl(tf, calls)
    if only:
        a, b = (int(v) for v in only.split("-"))
        calls = calls[a:b + 1]
    res = []
    for c in calls:
        r = run_routes(c, sc, d)
        res.append({"call": c["call"], "lang": c["lang"], "profile": c["profile"], "turns": len(c["turns"]),
                    "minutes": round(c["dur"] / 60, 2)} | {f"{k}_{m}": v for k, dd in r.items() for m, v in dd.items()})
        print(c["call"], {k: (dd["der"], dd["purity"], dd["speakers_found"]) for k, dd in r.items()}, flush=True)
    summary = {}
    for route in ("mono", "stereo"):
        m = {k[len(route) + 1:]: [x[k] for x in res if x.get(k) is not None] for k in res[0] if k.startswith(route + "_")}
        summary[route] = {k: round(float(np.mean(v)), 4) for k, v in m.items() if v and k not in ("overlaps", "utterances", "short_utterances")}
        summary[route]["speakers_right"] = round(float(np.mean([x[f"{route}_speakers_found"] == 2 for x in res])), 4)
        summary[route]["overlaps"] = int(sum(m["overlaps"]))
    out = {"calls": res, "summary": summary, "spk_merge": sc.get("spk_merge"), "spk_cluster": sc.get("spk_cluster"), "seed": seed}
    name = ("results.json" if seed == 0 and merge is None and not only and not cluster
            else f"results_seed{seed}_{cluster.replace(':', '_min') or 'merge' + str(merge)}_{only or 'all'}.json")
    (OUT / name).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", type=float, default=None, help="override segment.spk_merge (0 = off)")
    ap.add_argument("--only", default="", help="a range of calls, e.g. 0-11")
    ap.add_argument("--cluster", default="", help="override segment.spk_cluster (ahc or nme_sc)")
    ap.add_argument("--distinct", type=float, default=0.0, help="two voices at least this far apart (cosine distance)")
    a = ap.parse_args()
    main(a.calls, a.seed, a.merge, a.only, a.cluster, a.distinct)
