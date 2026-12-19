// Evidence views: every audio set explained and every clip reviewable; the seven assignment questions with the
// measurements behind each answer. Data comes from curate/audiosets.py; nothing goes through innerHTML.
import { el, api, fmt, LANG } from "./app.js";

const KIND = { curated: "Data being curated", test: "Test set", benchmark: "Benchmark", retired: "Retired experiment" };
const VERDICT = { right: "Right", wrong: "Wrong", accept: "Accepted", review: "Review", reject: "Rejected", "n/a": "No verdict" };

function verdictChip(v) {
  const cls = v === "right" || v === "accept" ? "a" : v === "wrong" || v === "reject" ? "x" : "v";
  return el(`span.tier.${cls}`, {}, VERDICT[v] || v);
}

export async function audioSets(p, box) {
  if (p.arg) return oneSet(p, box);
  const sets = await api("/api/audiosets");
  box.append(el("div.head", {}, el("h1", {}, "Audio sets")),
    el("p", {}, "Every set of audio this pipeline curates or is tested on. Each says where its audio came from, what it measures, how to rebuild it, and what it cannot tell you. Open one to hear any clip and read why the pipeline got it right or wrong."));
  for (const kind of ["curated", "test", "benchmark", "retired"]) {
    const group = sets.filter((s) => s.kind === kind);
    if (!group.length) continue;
    box.append(el("h2", {}, KIND[kind]));
    box.append(el("div.cols", {}, group.map((s) => el("div.panel", {},
      el("h3", {}, s.n ? el("a", { href: `#/sets/${s.id}` }, s.name) : s.name),
      el("p", {}, s.what),
      el("p.mut", {}, el("b", {}, "Result: "), s.summary || "–"),
      el("dl.facts", {},
        el("dt", {}, "Audio from"), el("dd", {}, s.source),
        el("dt", {}, "Measures"), el("dd", {}, s.measures),
        el("dt", {}, "Rebuild"), el("dd", {}, el("code", {}, s.built)),
        el("dt", {}, "Cannot tell you"), el("dd", {}, s.limits)),
      s.n ? el("p", {}, el("a.btn", { href: `#/sets/${s.id}` }, `Review ${fmt.n(s.n)} clips`),
        " ", Object.entries(s.verdicts || {}).map(([k, v]) => el("span.mut", {}, ` ${VERDICT[k] || k} ${fmt.n(v)} `))) : null))));
  }
}

async function oneSet(p, box) {
  const id = p.arg, verdict = p.q.verdict || "", lang = p.q.lang || "", offset = Number(p.q.offset || 0);
  const [sets, d] = await Promise.all([api("/api/audiosets"),
    api(`/api/audioset?set=${encodeURIComponent(id)}&verdict=${encodeURIComponent(verdict)}&lang=${encodeURIComponent(lang)}&offset=${offset}&limit=50`)]);
  const s = sets.find((x) => x.id === id);
  if (!s) { box.append(el("p.empty", {}, "No such audio set.")); return; }
  const go = (q) => { const u = new URLSearchParams({ verdict, lang, offset: 0, ...q }); location.hash = `#/sets/${id}?${u}`; };
  box.append(el("div.head", {}, el("h1", {}, s.name), el("a.btn", { href: "#/sets" }, "All audio sets")),
    el("p", {}, s.what), el("p.mut", {}, s.summary),
    el("div.filters", {},
      el("div.seg", { role: "group", "aria-label": "Verdict" }, ["", ...Object.keys(s.verdicts || {})].map((v) =>
        el("button", { type: "button", "aria-pressed": String(v === verdict), onclick: () => go({ verdict: v }) }, v ? VERDICT[v] || v : "All"))),
      el("select.field", { "aria-label": "Language", onchange: (e) => go({ lang: e.target.value }) },
        el("option", { value: "" }, "All languages"),
        Object.entries(LANG).map(([k, v]) => el("option", { value: k, selected: k === lang }, v))),
      el("span.count", {}, `${fmt.n(d.total)} clips`)));
  const player = el("audio", { controls: true, preload: "none", style: { width: "100%" } });
  const now = el("p.mut", {}, "Choose a clip to hear it.");
  box.append(el("div.panel", { style: { position: "sticky", top: "0", zIndex: 2 } }, now, player));
  const play = (c) => {
    player.src = `/api/setaudio?set=${encodeURIComponent(id)}&id=${encodeURIComponent(c.id)}`;
    player.play().catch(() => {});
    now.replaceChildren(el("b", {}, c.id), " · ", c.why);
  };
  box.append(el("table.rows", {}, el("thead", {}, el("tr", {}, el("th", {}, ""), el("th", {}, "Clip"), el("th", {}, "Truth"),
      el("th", {}, "Pipeline"), el("th", {}, "Verdict"), el("th", {}, "Why"))),
    el("tbody", {}, d.clips.map((c) => el("tr", {},
      el("td", {}, el("button.btn", { type: "button", "aria-label": `Play ${c.id}`, onclick: () => play(c) }, "Play")),
      el("td", {}, el("span.id", {}, c.id), c.duration_s ? el("div.faint", {}, fmt.s(c.duration_s)) : null),
      el("td.indic", {}, c.truth || el("span.faint", {}, "unknown")),
      el("td", {}, LANG[c.said] || c.said || "–"),
      el("td", {}, verdictChip(c.verdict)),
      el("td", { style: { fontSize: "13.5px", maxWidth: "60ch" } }, c.why))))));
  const pages = el("div.actions", {});
  if (offset > 0) pages.append(el("a.btn", { href: `#/sets/${id}?${new URLSearchParams({ verdict, lang, offset: Math.max(0, offset - 50) })}` }, "Previous 50"));
  if (offset + 50 < d.total) pages.append(el("a.btn", { href: `#/sets/${id}?${new URLSearchParams({ verdict, lang, offset: offset + 50 })}` }, "Next 50"));
  box.append(pages);
}

export async function questions(p, box) {
  const [qs, sets] = await Promise.all([api("/api/questions"), api("/api/audiosets")]);
  const name = Object.fromEntries(sets.map((s) => [s.id, s.name]));
  box.append(el("div.head", {}, el("h1", {}, "The seven questions")),
    el("p", {}, "Each question the assignment asks, how this pipeline answers it, and the measurements that back the answer. Every number is read from this run's files when the page loads. Follow a set's name to hear its audio."));
  for (const q of qs) {
    box.append(el("section.panel", { style: { marginBottom: "16px" } },
      el("h2", {}, `${q.n}. ${q.q}`),
      el("p", {}, q.how),
      el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Measured"), el("th.r", {}, "Result"), el("th", {}, "Audio"))),
        el("tbody", {}, q.evidence.map((e) => el("tr", {}, el("td", {}, e.claim), el("td.r.num", { style: { whiteSpace: "nowrap" } }, e.value),
          el("td", {}, e.sets.map((s, i) => [i ? ", " : "", el("a", { href: `#/sets/${s}` }, name[s] || s)])))))),
      el("p.mut", {}, el("b", {}, "Still open: "), q.open)));
  }
}
