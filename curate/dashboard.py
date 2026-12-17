"""dashboard.html: the run at a glance, one self-contained file (inline SVG, no scripts from anywhere).

Generated from the manifest and self-test files, like REPORT.md, so it can never disagree with the data.
"""

from __future__ import annotations

import html
import json
from collections import Counter, defaultdict

from .common import Run, read_jsonl

TIER_COL = {"accept": "var(--ok)", "review": "var(--warn)", "reject": "var(--bad)"}


def esc(s) -> str:
    return html.escape(str(s))


def fmt(v: float) -> str:
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"


def hbar(rows: list[tuple[str, dict[str, float]]], keys: list[str], cols: dict[str, str], unit: str, width: int = 920,
         lab_w: int = 90) -> str:
    """Horizontal stacked bars: one row per label, segments per key."""
    top = max((sum(v.values()) for _, v in rows), default=1) or 1
    bar_w, rh = width - lab_w - 80, 26
    out = [f'<svg viewBox="0 0 {width} {len(rows) * rh + 6}" width="{width}" role="img" class="chart">']
    for i, (label, vals) in enumerate(rows):
        y = i * rh + 3
        out.append(f'<text x="{lab_w - 8}" y="{y + 16}" text-anchor="end" class="lab">{esc(label)}</text>')
        x = lab_w
        for k in keys:
            w = bar_w * vals.get(k, 0) / top
            if w > 0:
                out.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{w:.1f}" height="{rh - 9}" rx="2" fill="{cols[k]}">'
                           f'<title>{esc(label)} · {esc(k)}: {fmt(vals.get(k, 0))} {unit}</title></rect>')
                x += w
        out.append(f'<text x="{x + 6:.1f}" y="{y + 16}" class="val">{f"{sum(vals.values()):.1f}" if unit == "%" else fmt(sum(vals.values()))}{unit if unit == "%" else " " + unit}</text>')
    out.append("</svg>")
    return "".join(out)


def scatter(points: list[tuple[float, float, str, str]], width: int = 920, height: int = 340) -> str:
    """Acoustic fit (x) against cross-model disagreement (y), one dot per segment, coloured by tier."""
    pad = 44
    x0, x1, y0, y1 = -3.0, 0.2, 0.0, 1.0
    X = lambda v: pad + (min(max(v, x0), x1) - x0) / (x1 - x0) * (width - pad - 10)
    Y = lambda v: (height - pad) - (min(max(v, y0), y1) - y0) / (y1 - y0) * (height - pad - 10)   # 0 at the bottom
    out = [f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" class="chart">']
    for gx in (-3, -2, -1, 0):
        out.append(f'<line x1="{X(gx):.1f}" x2="{X(gx):.1f}" y1="10" y2="{height - pad}" class="grid"/>'
                   f'<text x="{X(gx):.1f}" y="{height - pad + 16}" text-anchor="middle" class="val">{gx}</text>')
    for gy in (0, 0.5, 1):
        out.append(f'<line x1="{pad}" x2="{width - 10}" y1="{Y(gy):.1f}" y2="{Y(gy):.1f}" class="grid"/>'
                   f'<text x="{pad - 6}" y="{Y(gy) + 4:.1f}" text-anchor="end" class="val">{gy:g}</text>')
    for fx, cy, tier, sid in points:
        out.append(f'<circle cx="{X(fx):.1f}" cy="{Y(cy):.1f}" r="2.2" fill="{TIER_COL[tier]}" fill-opacity="0.55">'
                   f'<title>{esc(sid)} · {tier} · fit {fx:.2f} · disagreement {cy:.2f}</title></circle>')
    out.append(f'<text x="{(width + pad) / 2}" y="{height - 8}" text-anchor="middle" class="lab">acoustic fit of Prisma\'s text '
               f'(0 = matches the audio)</text>')
    out.append(f'<text x="12" y="{(height - pad) / 2}" class="lab" transform="rotate(-90 12 {(height - pad) / 2})" '
               f'text-anchor="middle">Prisma vs MMS CER</text></svg>')
    return "".join(out)


def build(r: Run) -> str:
    man = list(read_jsonl(r.path("dataset/manifest.jsonl")))
    st = json.loads(r.path("05_selftest.json").read_text(encoding="utf-8")) if r.path("05_selftest.json").exists() else {}
    H = lambda xs: sum(x["duration_s"] for x in xs) / 3600
    tiers = ["accept", "review", "reject"]
    by_lang = defaultdict(lambda: defaultdict(float))
    for x in man:
        by_lang[x["language"]][x["tier"]] += x["duration_s"] / 3600
    lang_rows = sorted(by_lang.items(), key=lambda kv: -sum(kv[1].values()))
    reasons = Counter()
    for x in man:
        if x["tier"] != "accept":
            reasons[f"{x['tier']}: {x['tier_reason'].replace('_', ' ')}"] += x["duration_s"] / 3600
    reason_rows = [(k, {"h": v}) for k, v in reasons.most_common(10)]
    tot = {t: H([x for x in man if x["tier"] == t]) for t in tiers}
    pts = [(x["fit_prisma"] if x["fit_prisma"] is not None else -3.0, min(1.0, x["agree_cer"] or 0), x["tier"], x["segment_id"])
           for x in man]

    kpis = [("speech", f"{H(man):.2f} h", f"{len(man)} segments"),
            ("accepted", f"{tot['accept']:.2f} h", f"{100 * tot['accept'] / max(H(man), 1e-9):.0f}% of speech"),
            ("for review", f"{tot['review']:.2f} h", "ranked by value"),
            ("languages", str(len(by_lang)), ", ".join(k for k, _ in lang_rows[:6]))]
    if st:
        c = st["canaries"]
        kpis.append(("planted errors caught", f"{c['caught']}/{c['planted']}", "never auto-accepted"))
        k = st["known_answer"]
        if k.get("true_cer_of_accepted") is not None:
            kpis.append(("true CER of accepted", f"{100 * k['true_cer_of_accepted']:.1f}%", f"known-answer audio, {k['items']} clips"))

    sections = [
        ("Hours by language and tier", hbar(lang_rows, tiers, TIER_COL, "h")),
        ("Why speech was held back", hbar(reason_rows, ["h"], {"h": "var(--warn)"}, "h", lab_w=300)),
        ("Every segment: does the text fit the audio, and do two models agree?",
         scatter(pts) + '<p class="note">Bottom right is where both independent checks pass. Hover a dot for its id.</p>'),
    ]
    if st:
        c = st["canaries"]
        kind_rows = [(k.replace("_", " "), {"caught": v["caught"], "missed": v["planted"] - v["caught"]})
                     for k, v in c["by_kind"].items()]
        sections.append(("Planted bad transcripts: caught vs missed",
                         hbar(kind_rows, ["caught", "missed"], {"caught": "var(--ok)", "missed": "var(--bad)"}, "", lab_w=170)))
        lsrc = st["known_answer"].get("lid_accuracy_by_source")
        if lsrc:
            names = {"voxlingua_alone": "VoxLingua alone", "prisma_auto_alone": "Prisma auto-detect", "fused": "fused (used)"}
            sections.append(("Language ID on known-answer audio: accuracy by evidence source",
                             hbar([(names[k], {"acc": 100 * v}) for k, v in lsrc.items()], ["acc"], {"acc": "var(--acc)"}, "%", lab_w=150)))
        tct = st["known_answer"].get("true_cer_by_text")
        if tct:
            names = {"prisma_fixed_code_v2.5": "Prisma v2.5 (code)", "prisma_auto_v3.0": "Prisma v3.0 (auto)", "chosen_by_audio": "chosen by audio"}
            sections.append(("Known-answer audio: true CER of each transcript (lower is better)",
                             hbar([(names[k], {"cer": 100 * v}) for k, v in tct.items()], ["cer"], {"cer": "var(--warn)"}, "%", lab_w=150)))
        prof = st["known_answer"].get("by_profile", {})
        if prof:
            sections.append(("Known-answer audio: Prisma's true CER by phone-line condition",
                             hbar([(p, {"cer": 100 * v["true_cer"]}) for p, v in prof.items()], ["cer"], {"cer": "var(--acc)"}, "%", lab_w=110)))
    abp = r.path("dataset/model_ab.json")
    if abp.exists():
        ab = json.loads(abp.read_text(encoding="utf-8"))
        rows_ab = [(l, {"auto": c.get("auto", 0), "fixed_code": c.get("fixed_code", 0), "tie": c.get("tie", 0)})
                   for l, c in sorted(ab.items(), key=lambda kv: -sum(kv[1].values())) if l != "_all"]
        sections.insert(2, ("Prisma v3.0 (auto) vs v2.5 (code): which one the audio supports, per language (identical texts left out)",
                            hbar(rows_ab, ["auto", "fixed_code", "tie"], {"auto": "var(--acc)", "fixed_code": "var(--ok)", "tie": "var(--mut)"}, "")
                            + '<p class="note">Indigo: v3.0 better · green: v2.5 better · grey: too close to call.</p>'))
    kpi_html = "".join(f'<div class="kpi"><div class="k">{esc(a)}</div><div class="v">{esc(b)}</div><div class="s">{esc(c)}</div></div>'
                       for a, b, c in kpis)
    body = "".join(f"<section><h2>{esc(t)}</h2>{svg}</section>" for t, svg in sections)
    legend = "".join(f'<span><i style="background:{c}"></i>{t}</span>' for t, c in TIER_COL.items())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Curation run</title><style>
:root {{ --bg:#fafaf9; --fg:#1c1917; --mut:#78716c; --line:#e7e5e4; --card:#fff; --ok:#16a34a; --warn:#d97706; --bad:#dc2626; --acc:#4f46e5; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#0c0a09; --fg:#f5f5f4; --mut:#a8a29e; --line:#292524; --card:#1c1917; --ok:#22c55e; --warn:#f59e0b; --bad:#f87171; --acc:#818cf8; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; }}
main {{ max-width:980px; margin:0 auto; padding:28px 16px 60px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:15px; margin:0 0 10px; }}
.sub {{ color:var(--mut); margin-bottom:20px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin-bottom:18px; }}
.kpi, section {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }}
section {{ margin-bottom:14px; }}
.k {{ color:var(--mut); font-size:12px; text-transform:uppercase; letter-spacing:.05em; }} .v {{ font-size:24px; font-weight:650; }} .s {{ color:var(--mut); font-size:12px; }}
.chart {{ max-width:100%; height:auto; display:block; }} .lab {{ fill:var(--fg); font-size:12px; }} .val {{ fill:var(--mut); font-size:11px; }} .grid {{ stroke:var(--line); }}
.legend span {{ margin-right:14px; font-size:12px; color:var(--mut); }} .legend i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }}
.note {{ color:var(--mut); font-size:12px; margin:6px 0 0; }}
</style></head><body><main>
<h1>Multilingual ASR curation: run report</h1>
<div class="sub">Pipeline {esc(r.cfg['version'])} · config {esc(r.config_hash)} · generated from the run's own files</div>
<div class="kpis">{kpi_html}</div>
<div class="legend" style="margin:0 0 10px">{legend}</div>
{body}
</main></body></html>"""


def run(r: Run) -> list[dict]:
    r.path("dataset").mkdir(exist_ok=True)
    r.path("dataset/dashboard.html").write_text(build(r), encoding="utf-8")
    return []
