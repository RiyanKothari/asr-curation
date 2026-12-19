"""Witnesses to a clip's language, each weighed by how much it has earned at that clip length.

  vox      VoxLingua: the sound of the voice (log-probabilities over the allowed languages)
  prisma   Prisma's own detected language (indic-auto): a single vote
  ear      MMS heard through each language's adapter: how sure each language's ear is (mean best-frame log-prob)
  vox_cm   VoxLingua's top language as a single vote, worth its measured confusion for that pair (like prisma_cm)
  head     VoxLingua's voice embedding read by a language head retrained on the run's own long turns and FLEURS. It
           looked like +5 points until FLEURS speakers were kept apart (its dev and test splits share voices): then
           +0.7, inside noise, and 36% on a Punjabi voice it had not heard. It learns voices, not languages.
  sounds   what MMS wrote, read for its sounds (curate/lexlid.py) by every language's sound model. MMS is a CTC
           model with no language model, so it writes roughly what it hears; Prisma, which has one, writes Hindi
           words when it decides a clip is Hindi, so its own words cannot overrule it (measured: tools/lid_bench.py).
Only vox and prisma_cm are used: every other witness was measured and earned nothing (the ablation is in
curate/lid_weights.json; docs/V2.md sections 11-12).

score(l) = Σ_k w_k(d) · feature_k(l),   w_k(d) = base_k + slope_k · log(d / 2 s)

The weights are fitted by maximum likelihood on the short-clip benchmark (windows cut from real speech whose language
is known) and checked by cross-validation grouped by conversation (and, for FLEURS, by speaker: tools/fleurs_speakers.py),
so no clip is scored by weights that saw its own call or its own voice. They go to curate/lid_weights.json with what they measured; the language-ID stage uses them when present.
"""

from __future__ import annotations

import json
import zlib
from collections import Counter

import numpy as np

from .common import ROOT

WEIGHTS = ROOT / "curate" / "lid_weights.json"


def rel(M: np.ndarray) -> np.ndarray:
    return M - M.max(1, keepdims=True)


def logsoftmax(M: np.ndarray) -> np.ndarray:
    M = rel(M)
    return M - np.log(np.exp(M).sum(1, keepdims=True))


def candidates(vox_logp, prisma_code, langs: list[str], k: int = 3) -> list[str]:
    """The languages worth asking an MMS ear about: VoxLingua's top k (English aside) and Prisma's call. On the
    short-clip benchmark this set holds the true language 94.8% of the time, with about 3 ears per clip, not 9."""
    order = [langs[i] for i in np.argsort(-np.asarray(vox_logp)) if langs[i] != "en"][:k]
    return order + [prisma_code] if prisma_code in langs and prisma_code != "en" and prisma_code not in order else order


def vote(i: dict, langs: list[str], who: str) -> str | None:
    """A witness's single call: Prisma's detected language, or VoxLingua's top language."""
    if who == "vox":
        return langs[int(np.argmax(i["vox_logp"]))]
    return i.get("prisma_code")


def confusion(items: list[dict], langs: list[str], alpha: float = 1.0, who: str = "prisma") -> list[list[float]]:
    """log P(the witness says c | the clip is in l), from benchmark windows: a vote is worth what it has earned for
    that pair (Prisma says Hindi for 20% of short Gujarati clips but for under 1% of Tamil ones). Languages with no
    benchmark audio get the pooled average behaviour."""
    L = len(langs)
    C = np.full((L, L), alpha)
    seen = np.zeros(L, bool)
    for i in items:
        c = vote(i, langs, who)
        if c in langs:
            C[langs.index(i["true_lang"]), langs.index(c)] += 1
            seen[langs.index(i["true_lang"])] = True
    P = C / C.sum(1, keepdims=True)
    if seen.any():
        diag = float(np.mean(np.diag(P)[seen]))
        for l in np.flatnonzero(~seen):
            P[l] = (1 - diag) / (L - 1); P[l, l] = diag
    return np.log(P).round(4).tolist()


def channels(items: list[dict], langs: list[str], names: tuple[str, ...], cm=None, vcm=None) -> np.ndarray:
    """[n, L, K] features for the named witnesses, from benchmark rows or pipeline rows alike. `cm` is Prisma's
    confusion (see `confusion`), needed by the "prisma_cm" witness."""
    from . import lexlid
    out = []
    for k in names:
        if k == "vox":
            out.append(logsoftmax(np.array([i["vox_logp"] for i in items])))
        elif k == "prisma":
            out.append(np.array([[1.0 if i.get("prisma_code") == l else 0.0 for l in langs] for i in items]))
        elif k == "prisma_cm":
            M = np.asarray(cm)
            out.append(np.array([M[:, langs.index(i["prisma_code"])] if i.get("prisma_code") in langs
                                 else np.zeros(len(langs)) for i in items]))
        elif k == "vox_cm":
            M = np.asarray(vcm)
            out.append(np.array([M[:, langs.index(vote(i, langs, "vox"))] for i in items]))
        elif k == "head":
            out.append(logsoftmax(np.array([i["head_logp"] for i in items])))
        elif k == "words":
            out.append(rel(np.array([[i["lex"].get(l, 0.0) for l in langs] for i in items])))
        elif k == "ear":
            M = np.array([[i["mms_conf"].get(l, np.nan) for l in langs] for i in items])
            M = np.where(np.isnan(M), np.nanmin(M, 1, keepdims=True), M)     # not asked: as unsure as the worst asked
            out.append(rel(M))
        elif k == "sounds":
            M = np.zeros((len(items), len(langs)))
            for n, i in enumerate(items):
                for t in i["mms_text"].values():
                    sc, _ = lexlid.score(t, langs)
                    M[n] += [sc[l] for l in langs]
            out.append(rel(M))
        else:
            raise ValueError(k)
    return np.stack(out, axis=2)


def train_head(E: np.ndarray, labels, C: float = 0.03) -> dict:
    """Multinomial logistic regression on standardised embeddings, every language weighed equally."""
    from sklearn.linear_model import LogisticRegression
    mu, sd = E.mean(0), E.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit((E - mu) / sd, labels)
    W, b = clf.coef_, clf.intercept_
    if len(clf.classes_) == 2:                  # binary: one row; softmax over (-z/2, z/2) is the same sigmoid
        W, b = np.vstack([-W / 2, W / 2]), np.array([-b[0] / 2, b[0] / 2])
    return {"classes": [str(c) for c in clf.classes_], "mean": np.round(mu, 5).tolist(), "scale": np.round(sd, 5).tolist(),
            "coef": np.round(W, 5).tolist(), "intercept": np.round(b, 5).tolist(), "C": C}


def head_logp(E: np.ndarray, head: dict, langs: list[str]) -> np.ndarray:
    """[n, L] log-probabilities from a trained head; a language it never learned is as unlikely as its least likely."""
    Z = (np.asarray(E) - np.array(head["mean"])) / np.array(head["scale"])
    lp = logsoftmax(Z @ np.array(head["coef"]).T + np.array(head["intercept"]))
    M = np.full((len(Z), len(langs)), np.nan)
    for j, c in enumerate(head["classes"]):
        if c in langs:
            M[:, langs.index(c)] = lp[:, j]
    return np.where(np.isnan(M), np.nanmin(M, 1, keepdims=True), M)


def scores(F: np.ndarray, dur: np.ndarray, w: np.ndarray) -> np.ndarray:
    t = np.log(np.maximum(dur, 0.3) / 2.0)[:, None]
    S = np.zeros(F.shape[:2])
    for k in range(F.shape[2]):
        S += (w[2 * k] + w[2 * k + 1] * t) * F[:, :, k]
    return S


def posterior(F: np.ndarray, dur: np.ndarray, w: np.ndarray) -> np.ndarray:
    S = np.exp(rel(scores(F, dur, w)))
    return S / S.sum(1, keepdims=True)


def fit(F: np.ndarray, dur: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    from scipy.optimize import minimize

    def nll(w):
        S = scores(F, dur, w)
        m = S.max(1, keepdims=True)
        lse = (m + np.log(np.exp(S - m).sum(1, keepdims=True)))[:, 0]
        return float(np.mean(lse - S[np.arange(len(y)), y]) + l2 * np.sum(w ** 2))
    return minimize(nll, np.tile([0.5, 0.0], F.shape[2]), method="L-BFGS-B").x


def today(items: list[dict], langs: list[str], T: float, acc: float) -> np.ndarray:
    """The decision before this change, without the speaker prior: tempered VoxLingua times Prisma's vote."""
    from .lid import fuse, temper
    V = np.exp(logsoftmax(np.array([i["vox_logp"] for i in items])))
    return fuse(temper(V, T), [{"code": i.get("prisma_code")} for i in items], langs, acc)


def ece(P: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: how far stated confidence is from accuracy, averaged over confidence bins."""
    c, ok, e = P.max(1), P.argmax(1) == y, 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        b = (c >= lo) & (c < lo + 1 / bins)
        if b.any():
            e += b.mean() * abs(c[b].mean() - ok[b].mean())
    return float(e)


def cv_posterior(items: list[dict], langs: list[str], use: tuple[str, ...], k: int = 5) -> np.ndarray:
    """Each window scored by weights (and a Prisma confusion) fitted without its conversation."""
    y = np.array([langs.index(i["true_lang"]) for i in items])
    dur = np.array([i["dur"] for i in items])
    fold = np.array([zlib.crc32(i["file_id"].encode()) % k for i in items])
    P = np.zeros((len(items), len(langs)))
    for f in range(k):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        cm = confusion([items[i] for i in tr], langs) if "prisma_cm" in use else None
        vcm = confusion([items[i] for i in tr], langs, who="vox") if "vox_cm" in use else None
        F = channels(items, langs, use, cm, vcm)
        P[te] = posterior(F[te], dur[te], fit(F[tr], dur[tr], y[tr]))
    return P


def paired_gain(a_ok: np.ndarray, b_ok: np.ndarray, groups: list[str], n: int = 2000) -> dict:
    """b minus a, with a 95% interval from resampling whole conversations."""
    g = np.array(groups); ug = np.unique(g); gi = {u: np.flatnonzero(g == u) for u in ug}
    diff = b_ok.astype(float) - a_ok.astype(float)
    rng = np.random.default_rng(0)
    boots = [diff[np.concatenate([gi[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(n)]
    return {"mean": round(float(diff.mean()), 4), "ci95": [round(float(np.percentile(boots, 2.5)), 4),
                                                           round(float(np.percentile(boots, 97.5)), 4)]}


def fit_and_eval(items: list[dict], langs: list[str], use: tuple[str, ...], ablate: list[tuple[str, ...]] = (),
                 verbose: bool = False, save: bool = True, extra: dict | None = None) -> dict:
    import yaml
    lc = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["lid"]
    items = [i for i in items if not i["prisma_text"].startswith("__error__")]
    y = np.array([langs.index(i["true_lang"]) for i in items])
    dur = np.array([i["dur"] for i in items])
    groups = [i["file_id"] for i in items]
    src = np.array([i["source"] for i in items])
    pred = {"today": today(items, langs, lc.get("voxlingua_temperature", 1.0), lc.get("prisma_auto_acc", 0.9)).argmax(1)}
    for k in sorted({c for u in [use, *ablate] for c in u} - {"prisma_cm", "vox_cm"}):
        pred[f"{k} alone"] = channels(items, langs, (k,))[:, :, 0].argmax(1)
    for u in [*ablate, use]:
        pred["+".join(u)] = cv_posterior(items, langs, u).argmax(1)
    best = "+".join(use)
    cm = confusion(items, langs) if "prisma_cm" in use else None
    vcm = confusion(items, langs, who="vox") if "vox_cm" in use else None
    F = channels(items, langs, use, cm, vcm)
    w_all = fit(F, dur, y)
    res = {"n": len(items), "witnesses": list(use), "weights": np.round(w_all, 4).tolist(), "accuracy": {},
           "prisma_confusion": cm, "vox_confusion": vcm}
    res["overall"] = {k: round(float(np.mean(p == y)), 3) for k, p in pred.items()}
    for s in ("call", "fleurs"):
        for d in sorted(set(dur)):
            m = (src == s) & (dur == d)
            if m.any():
                res["accuracy"][f"{s} {d:g}s"] = {"n": int(m.sum()), "today": round(float(np.mean(pred["today"][m] == y[m])), 3),
                                                  "new": round(float(np.mean(pred[best][m] == y[m])), 3)}
    res["gain"] = paired_gain(pred["today"] == y, pred[best] == y, groups)
    short = dur <= 1.5
    res["gain_short"] = paired_gain(pred["today"][short] == y[short], pred[best][short] == y[short],
                                    [g for g, s in zip(groups, short) if s])
    res["confusions"] = {name: {f"{langs[a]}->{langs[b]}": int(n) for (a, b), n in
                                Counter(zip(y[pred[name] != y], pred[name][pred[name] != y])).most_common(10)}
                         for name in ("today", best)}
    tl = np.array([i["true_lang"] for i in items])
    tm = (src == "fleurs") & np.isin(tl, ["ta", "ml"])
    res["tamil_malayalam"] = {name: {"accuracy": round(float(np.mean(pred[name][tm] == y[tm])), 3), "n": int(tm.sum()),
                                     "ta->ml": int(np.sum((y[tm] == langs.index("ta")) & (pred[name][tm] == langs.index("ml")))),
                                     "ml->ta": int(np.sum((y[tm] == langs.index("ml")) & (pred[name][tm] == langs.index("ta"))))}
                              for name in ("today", best)}
    pa, hi = langs.index("pa"), langs.index("hi")
    if (y == pa).any():
        res["punjabi_hindi"] = {name: {"punjabi_right": round(float(np.mean(pred[name][y == pa] == pa)), 3),
                                       "punjabi_as_hindi": round(float(np.mean(pred[name][y == pa] == hi)), 3),
                                       "hindi_as_punjabi": round(float(np.mean(pred[name][y == hi] == pa)), 3),
                                       "anything_else_as_punjabi": round(float(np.mean(pred[name][y != pa] == pa)), 4),
                                       "n_punjabi": int((y == pa).sum()), "n_hindi": int((y == hi).sum())}
                                for name in ("today", "+".join(ablate[0]) if ablate else best, best)}
    if verbose:
        print(json.dumps(res, indent=1, ensure_ascii=False))
    if save:
        WEIGHTS.write_text(json.dumps({"witnesses": list(use), "weights": res["weights"], "langs": langs,
                                       "prisma_confusion": cm, "vox_confusion": vcm, **(extra or {}),
                                       "measured": {k: v for k, v in res.items() if k not in ("weights", "witnesses", "prisma_confusion", "vox_confusion")},
                                       "how": "tools/lid_bench.py --build --add pa,hi --embed --pool --eval; cross-validated by conversation (5 folds)"},
                                      indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def load() -> dict | None:
    return json.loads(WEIGHTS.read_text(encoding="utf-8")) if WEIGHTS.exists() else None
