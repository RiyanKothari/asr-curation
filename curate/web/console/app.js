// curate console: hash router, a safe element builder (data never goes through innerHTML), and the views.
import { segmentView } from "./segment.js";
import { audioSets, questionPanels } from "./evidence.js";
import { training, handoff } from "./train.js";

export const $ = (s, r = document) => r.querySelector(s);
const main = $("#main");

/** el("tag.cls", {attrs}, ...children): children are nodes or strings (strings become text, never HTML). */
export function el(spec, attrs = {}, ...kids) {
  const [tag, ...cls] = spec.split(".");
  const n = document.createElement(tag || "div");
  if (cls.length) n.className = cls.join(" ");
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object") Object.assign(n.style, v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat(Infinity)) if (k !== null && k !== undefined && k !== false) n.append(k.nodeType ? k : String(k));
  return n;
}
const SVG = "http://www.w3.org/2000/svg";
export function sv(tag, attrs = {}, ...kids) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  for (const k of kids.flat()) if (k != null) n.append(k.nodeType ? k : String(k));
  return n;
}
export const icon = (d) => sv("svg", { class: "i", viewBox: "0 0 24 24", "aria-hidden": "true" }, sv("path", { d }));
export const ICON = {
  play: "M7 5v14l12-7z", pause: "M8 5v14M16 5v14", check: "M5 12.5l4 4L19 7", x: "M6 6l12 12M18 6L6 18",
  undo: "M9 7L4 12l5 5M4 12h11a5 5 0 010 10h-2", next: "M9 6l6 6-6 6", prev: "M15 6l-6 6 6 6",
};

// ── snapshot mode (curate site): the same pages, answered from files, read-only ──────────────────────────────────
export const STATIC = window.CURATE_STATIC || null;
const skey = (p) => p.replace(/^\//, "").replace(/[^A-Za-z0-9_.-]/g, "_");
class SnapshotOnly extends Error {}
// the live console (curate serve behind a tunnel), when one is running: live.json next to the snapshot names it
export let LIVE_URL = null;
const liveReady = window.CURATE_STATIC ? fetch("live.json").then((r) => r.ok ? r.json() : null).then((j) => { LIVE_URL = j?.url || null; }).catch(() => {}) : Promise.resolve();
export const liveLink = (label = "Open this on the live console") => LIVE_URL &&
  el("a.btn.primary", { href: `${LIVE_URL}/console/${location.hash}`, target: "_blank", rel: "noopener" }, label);
const LIVE = (what) => new SnapshotOnly(LIVE_URL
  ? `${what} runs on the live console (it asks for the reviewer password): ${LIVE_URL}/console/${location.hash}`
  : `${what} needs the live console. This is a read-only snapshot; run curate serve on the machine that holds the data.`);
let MEDIA = null;
async function snapshot(path, opts) {
  await liveReady;
  const [route, qs] = path.split("?");
  const q = new URLSearchParams(qs || "");
  if (opts?.method === "POST") {
    if (route === "/api/handoff/preview") {
      const s = JSON.parse(opts.body).spec || {};
      if (s.min_p_good || s.tts_only || s.max_minutes) throw LIVE("This filter");
      const f = await fetch(`data/${skey(`/preview/${[...s.langs].sort().join("-")}_${s.tiers}_${s.third_ear ? 1 : 0}`)}.json`);
      if (!f.ok) throw LIVE("This combination of languages");
      return f.json();
    }
    if (route === "/api/translate") {              // English the snapshot was built with, for clips that have it
      const f = await fetch(`data/${skey(`/api/translate?id=${JSON.parse(opts.body).id}`)}.json`);
      if (f.ok) return f.json();
      throw LIVE("English for this clip");
    }
    if (route === "/api/decide") {               // online review: decisions live in this browser until downloaded
      const b = JSON.parse(opts.body), d = localDec();
      if (b.decision === "accept" || b.decision === "reject")
        d[b.id] = { decision: b.decision, ...(b.text ? { text: b.text } : {}), ...(b.language ? { language: b.language } : {}) };
      else delete d[b.id];
      localStorage.setItem(DKEY, JSON.stringify(d));
      return { decided: Object.keys(d).length };
    }
    if (route === "/api/apply") {                // hand the decisions over as the file `curate apply-review` reads
      const d = localDec(), a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([JSON.stringify(d, null, 1)], { type: "application/json" }));
      a.download = "decisions.json"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      return { applied: Object.keys(d).length, downloaded: true };
    }
    throw LIVE({ "/api/handoff/build": "Building a bundle", "/api/handoff/train": "Training", "/api/decide": "Saving a decision",
      "/api/apply": "Applying decisions" }[route] || "This action");
  }
  if (route === "/job") throw LIVE("This job");
  if (route === "/api/audioset") {                 // one file per set, filtered and paged here as the server would
    const f = await fetch(`data/${skey(`/api/audioset-all?set=${q.get("set")}`)}.json`);
    if (!f.ok) throw LIVE("Listening to this set");
    const d = await f.json(), v = q.get("verdict"), l = q.get("lang"), o = +q.get("offset") || 0, n = +q.get("limit") || 100;
    const got = d.clips.filter((c) => (!v || c.verdict === v) && (!l || c.language === l));
    return { set: d.set, total: got.length, clips: got.slice(o, o + n) };
  }
  if (route === "/api/decisions") return localDec();
  const f = await fetch(`data/${skey(path)}.json`);
  if (!f.ok) throw LIVE(STATIC.with_data ? "This view" : "This view shows transcripts or audio, so it");
  const j = await f.json(), d = localDec();
  if (route === "/api/segments") return j.map((x) => ({ ...x, decided: d[x.segment_id]?.decision || x.decided }));
  if (route === "/api/segment") return { ...j, decision: d[j.segment_id] || null };
  return j;
}
const DKEY = "curate-decisions";
const localDec = () => { try { return JSON.parse(localStorage.getItem(DKEY) || "{}"); } catch { return {}; } };
/** An audio URL as the live console names it, mapped to the snapshot's file. */
export function media(u) {
  if (!STATIC) return u;
  const [route, qs] = u.split("?"); const q = new URLSearchParams(qs || "");
  if (route === "/api/audio") return `media/seg/${q.get("id")}.ogg`;
  if (route === "/api/training/audio") return `media/train/${q.get("lang")}/${q.get("id")}.ogg`;
  if (route === "/api/setaudio") return MEDIA?.[q.get("set")]?.[q.get("id")] || "";
  return u;
}
if (STATIC) fetch("data/media-map.json").then((r) => r.ok && r.json()).then((m) => { MEDIA = m || {}; }).catch(() => {});

export async function api(path, opts) {
  if (STATIC) return snapshot(path, opts);
  const r = await fetch(path, opts);
  const ct = r.headers.get("Content-Type") || "";
  const body = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((body && body.error) || `${r.status} ${r.statusText}`);
  return body;
}
export const post = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

export const fmt = {
  h: (h) => !h ? "–" : h >= 1 ? `${h.toFixed(2)} h` : h * 60 < 1 ? "<1 min" : `${Math.round(h * 60)} min`,
  s: (s) => `${s.toFixed(1)} s`,
  pct: (x, d = 1) => x == null ? "–" : `${(x * 100).toFixed(d)}%`,
  n: (x) => x == null ? "–" : Number(x).toLocaleString("en-IN"),
  t: (s) => { const m = Math.floor(s / 60); return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`; },
};
export const LANG = { hi: "Hindi", mr: "Marathi", gu: "Gujarati", bn: "Bengali", pa: "Punjabi", kn: "Kannada", ta: "Tamil",
  te: "Telugu", ml: "Malayalam", en: "English", or: "Odia", ur: "Urdu", as: "Assamese" };

/** Plain-language reason for every tier decision the pipeline makes. */
export const WHY = {
  all_signals_agree: "Every check agrees: the transcript fits the audio, both models agree, nothing is left out.",
  supplied_transcript_verified: "The supplied transcript was checked against the audio and holds up.",
  human_review: "Decided by a reviewer. The decision is kept on every rerun.",
  confident_after_calibration: "Held for review, then accepted: the calibrated estimate is above the line where labelled segments it never saw were good at the target rate.",
  pii_in_reviewed_text: "The reviewer typed a personal number this clip's audio still holds, so the clip cannot ship.",
  benchmark_sentence_held_out: "This sentence is in a public benchmark, so it is kept out of training to keep the benchmark honest.",
  empty_transcript: "There is speech, but the transcript is empty.",
  low_quality: "Too many signals are bad at once to be worth a reviewer's time.",
  overlapping_speech: "Two people talk at once for much of the clip.",
  repetition_loop: "The transcript repeats itself: a known hallucination pattern.",
  speech_missing_from_transcript: "The audio holds speech the transcript leaves out.",
  text_does_not_match_audio: "The audio does not support this transcript.",
  too_little_text_for_audio: "Far too few words for this much speech.",
  wrong_script: "The transcript is not in the language's script.",
  borderline_quality: "The combined quality estimate sits near the line: a reviewer decides.",
  fit_disagrees_with_agreement: "The audio fits the transcript, but the second model disagrees with it.",
  models_disagree: "The two recognisers disagree by more than usual for this language.",
  number_contested: "The two Prisma versions disagree on a number, and the audio cannot tell which is right.",
  number_not_heard: "A number in the transcript is not heard in the audio.",
  some_overlap: "Part of the clip has two voices at once.",
  some_speech_unaccounted: "Some speech in the clip is not covered by the transcript.",
  supplied_transcript_suspect: "The supplied transcript does not hold up against the audio.",
  uncertain_speaker: "The speaker label is unsure: the voice sits between two speakers.",
  unverified_number: "The transcript has a number that could not be verified.",
  versions_disagree_on_number: "The two Prisma versions disagree on a number; the audio favours one, a reviewer confirms.",
  weak_acoustic_fit: "The audio supports the transcript only weakly.",
  word_not_heard: "One word of the transcript is not heard in the audio.",
  pii_not_locatable_in_audio: "The transcript holds a personal number that could not be located in the audio, so the clip cannot be released.",
  duplicate: "The same audio is already in the dataset.",
  mixed_script: "Part of the transcript is written in another Indian language's letters, as if the transcriber switched alphabets mid-sentence. A model cannot learn a word spelled in the wrong script, so a person rewrites it.",
  against_speaker_language: "This turn is labelled in a different language from the rest of its speaker's conversation. Both models heard it that way, but real switches are rare and two models can share a mistake, so a person checks which language it really is.",
  language_switch: "On its own this turn sounds like another language than the rest of the speaker's conversation, and it is sure of itself. Real switches are rare, so it was kept in the conversation's language and sent to a person to check.",
  uncertain_language: "Neither the turn nor its conversation settles which language this is.",
};
export const why = (r) => WHY[r] || r.replaceAll("_", " ");
export const reasonLabel = (r) => (r || "").replaceAll("_", " ");

export function toast(msg) {
  document.querySelectorAll(".toast").forEach((t) => t.remove());
  const t = el("div.toast", { role: "status" }, msg);
  document.body.append(t);
  setTimeout(() => t.remove(), 3200);
}
const loading = () => el("div", {}, el("div.skel", { style: { width: "60%" } }), el("div.skel"), el("div.skel", { style: { width: "80%" } }));
const failed = (e, retry) => el("div.empty", {}, el("p.err", {}, `Could not load this view: ${e.message}.`),
  el("button.btn", { type: "button", onclick: retry }, "Try again"));

// ── shared data ──────────────────────────────────────────────────────────────────────────────────────────────────
export const store = { segs: null, filtered: null };
export async function segs(force = false) {
  if (!store.segs || force) store.segs = await api("/api/segments");
  return store.segs;
}

// ── router ───────────────────────────────────────────────────────────────────────────────────────────────────────
const routes = { "": overview, segments, segment: segmentView, review: (p, box) => segmentView(p, box, { review: true }), ingest,
  trust, privacy, training, handoff, exports, sets: audioSets };
// which assignment questions each page answers (evidence.js shows the measurements under the page)
const QFOR = { "": [2, 6], segments: [1, 3], trust: [4, 5], exports: [7] };
let cleanup = null;
export function parse() {
  const [path, qs] = location.hash.replace(/^#\/?/, "").split("?");
  const [name, ...rest] = path.split("/");
  return { name, arg: decodeURIComponent(rest.join("/")), q: Object.fromEntries(new URLSearchParams(qs || "")) };
}
export async function render() {
  const p = parse();
  const view = routes[p.name] || overview;
  if (cleanup) { cleanup(); cleanup = null; }
  const nav = p.name === "segment" ? "segments" : (routes[p.name] ? p.name || "overview" : "overview");
  document.querySelectorAll(".nav a").forEach((a) => a.dataset.route === nav ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if ($("#side").classList.contains("open")) drawer(false);
  const box = el("div.view");
  main.replaceChildren(box);
  box.append(loading());
  const run = async () => {
    try {
      box.replaceChildren(); cleanup = (await view(p, box)) || null;
      if (QFOR[p.name] && routes[p.name] === view) questionPanels(QFOR[p.name], p.name).then((w) => box.isConnected && box.append(w)).catch(console.error);
    }
    catch (e) {
      if (e instanceof SnapshotOnly) { box.replaceChildren(el("div.empty.snap", {}, el("h1", {}, LIVE_URL ? "On the live console" : "Not in this snapshot"),
        el("p", {}, LIVE_URL ? "This page needs the machine that holds the data. It is online now:" : e.message),
        el("div.actions", {}, liveLink(), el("a.btn", { href: "#/" }, "Back to the overview")))); return; }
      console.error(e); box.replaceChildren(failed(e, run));
    }
  };
  await run();
}
// every table scrolls inside its own labelled region, so a wide table never widens the page
function wrapTables(root) {
  for (const t of root.querySelectorAll("table")) {
    if (t.parentElement?.classList.contains("scroll") || t.closest(".scroll")) continue;
    const h = t.closest("section, details, .panel, .view")?.querySelector("h1, h2, h3, summary");
    const w = el("div.scroll", { role: "region", "aria-label": (h?.textContent || "Table").trim().slice(0, 80) });
    t.replaceWith(w); w.append(t);
  }
}
new MutationObserver(() => wrapTables(main)).observe(main, { childList: true, subtree: true });
addEventListener("hashchange", () => { render(); main.focus({ preventScroll: true }); scrollTo(0, 0); });

// ── shell ────────────────────────────────────────────────────────────────────────────────────────────────────────
function themeLabel() {
  const dark = document.documentElement.dataset.theme === "dark";
  $("#theme span").textContent = dark ? "Light" : "Dark";
}
$("#theme").addEventListener("click", () => {
  const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = t; localStorage.setItem("curate-theme", t); themeLabel();
  dispatchEvent(new Event("themechange"));
});
// sections: a drawer on narrow screens; on wide ones a sidebar that can be hidden ([ toggles it) and stays as left
const narrow = matchMedia("(max-width: 860px)");
function drawer(open) {
  $("#side").classList.toggle("open", open);
  $("#menu").setAttribute("aria-expanded", String(open));
  $("#scrim").hidden = !open;
  document.body.classList.toggle("locked", open);
  if (open) $(".nav a[aria-current]")?.focus() || $(".nav a")?.focus();
}
function setNav(hidden, focus = true) {
  document.documentElement.dataset.nav = hidden ? "hidden" : "shown";
  localStorage.setItem("curate-nav", hidden ? "hidden" : "shown");
  $("#show-nav").setAttribute("aria-expanded", String(!hidden));
  if (focus) (hidden ? $("#show-nav") : $("#hide-nav")).focus();
}
$("#menu").addEventListener("click", () => drawer(!$("#side").classList.contains("open")));
$("#scrim").addEventListener("click", () => drawer(false));
$("#hide-nav").addEventListener("click", () => narrow.matches ? drawer(false) : setNav(true));
$("#show-nav").addEventListener("click", () => setNav(false));
narrow.addEventListener("change", () => drawer(false));
addEventListener("keydown", (e) => {
  if (e.key === "Escape" && $("#side").classList.contains("open")) { drawer(false); $("#menu").focus(); return; }
  if (e.key !== "[" || e.ctrlKey || e.metaKey || e.altKey || e.target.matches("input, textarea, select, [contenteditable]")) return;
  e.preventDefault();
  if (narrow.matches) drawer(!$("#side").classList.contains("open"));
  else setNav(document.documentElement.dataset.nav !== "hidden");
});
setNav(document.documentElement.dataset.nav === "hidden", false);
themeLabel();
if (STATIC) {
  $("#run").textContent = `Snapshot, ${STATIC.built}`;
  $(".side .foot").prepend(el("p.snapnote", {}, STATIC.with_data ? "Online snapshot with the dataset. Review decisions stay in this browser until you download them." : "Read-only snapshot: aggregates only, no transcripts or audio."));
}

export async function refreshNav() {
  try {
    const o = await api("/api/overview");
    $("#nav-review").textContent = o.queue.pending ? fmt.n(o.queue.pending) : "";
    $("#run").textContent = o.run.split(/[\\/]/).slice(-2).join("/");
    $("#run").title = o.run;
    return o;
  } catch { return null; }
}

// ── overview ─────────────────────────────────────────────────────────────────────────────────────────────────────
async function overview(p, box) {
  const o = await refreshNav() || await api("/api/overview");
  if (!o.segments) {
    box.append(el("h1", {}, "No dataset yet"),
      el("p.empty", {}, "This run has no exported dataset. Run ", el("code", {}, "curate run"),
        " on a folder of recordings, or add recordings here and the pipeline builds the dataset from them."),
      el("a.btn.primary", { href: "#/ingest" }, "Add recordings"));
    return;
  }
  const T = o.total, all = T.accept.h + T.review.h + T.reject.h;
  box.append(
    el("p.lede", {}, el("b", {}, fmt.h(T.accept.h)), ` of ${fmt.h(all)} is ready to train on. `,
      el("b", {}, fmt.n(o.queue.pending)), ` segments (${fmt.h(o.queue.minutes / 60)}) wait for a reviewer; the queue starts with the ones a decision changes most.`),
    STATIC && !STATIC.with_data
      ? el("div.actions", {}, el("a.btn.primary", { href: "#/training" }, "See what it trains"), el("a.btn", { href: "#/handoff" }, "Train a model on it"))
      : el("div.actions", {}, el("a.btn.primary", { href: "#/review" }, "Start reviewing"),
        el("a.btn", { href: "#/segments" }, `Browse all ${fmt.n(o.segments)} segments`)),
  );

  // the ledger: each language's hours by tier, on one scale
  const max = Math.max(...o.table.map((r) => r.accept.h + r.review.h + r.reject.h));
  const rows = o.table.map((r) => {
    const tot = r.accept.h + r.review.h + r.reject.h;
    const w = (h) => `${(h / max) * 100}%`;
    return el("tr.link", { tabindex: "0", onclick: () => (location.hash = `#/segments?lang=${r.lang}`),
      onkeydown: (e) => e.key === "Enter" && (location.hash = `#/segments?lang=${r.lang}`) },
      el("td.lang", {}, r.name, el("small", {}, r.lang)),
      el("td.barcell", {}, el("div.bar", { title: `${fmt.h(r.accept.h)} accepted, ${fmt.h(r.review.h)} review, ${fmt.h(r.reject.h)} rejected` },
        el("i.a", { style: { width: w(r.accept.h) } }), el("i.v", { style: { width: w(r.review.h) } }), el("i.x", { style: { width: w(r.reject.h) } }))),
      el("td.r", {}, fmt.h(r.accept.h)), el("td.r", {}, fmt.h(r.review.h)), el("td.r", {}, fmt.h(r.reject.h)),
      el("td.r.faint", {}, fmt.h(tot)), el("td.r", {}, fmt.n(r.speakers)));
  });
  box.append(el("h2", {}, "Hours by language"),
    el("table.ledger", {}, el("thead", {}, el("tr", {}, el("th", {}, "Language"), el("th", {}, ""),
      el("th.r", {}, el("span.tier.accept", {}, "Accept")), el("th.r", {}, el("span.tier.review", {}, "Review")),
      el("th.r", {}, el("span.tier.reject", {}, "Reject")), el("th.r", {}, "Total"), el("th.r", {}, "Speakers"))),
      el("tbody", {}, rows)));

  const t = o.trust;
  const claims = el("div.claims", {},
    t.canaries[1] && el("div", {}, el("b", {}, `${t.canaries[0]}/${t.canaries[1]}`),
      el("span", {}, "planted transcript errors caught (wrong numbers, dropped words, invented endings, wrong language)")),
    t.precision_accept != null && el("div", {}, el("b", {}, fmt.pct(t.precision_accept)),
      el("span", {}, `of accepted clips with a known answer had a correct transcript; their true character error rate is ${fmt.pct(t.true_cer_accepted)}`)),
    t.brier != null && el("div", {}, el("b", {}, t.brier.toFixed(3)),
      el("span", {}, "Brier score of the quality estimate: when it says 80% likely good, about 80% are")),
    el("div", {}, el("b", {}, fmt.h(o.tts.h)), el("span", {}, `clean enough to teach a voice (${fmt.n(o.tts.n)} clips): wideband, one speaker, high perceived quality`)),
    el("div", {}, el("b", {}, fmt.n(o.pii)), el("span", {}, "segments had a dictated personal number cut from text and audio")),
  );
  const reasons = el("ul.reasons", {}, o.reasons.map(([r, n]) =>
    el("li", {}, el("a", { href: `#/segments?reason=${r}` }, reasonLabel(r)), el("span", {}, fmt.n(n)))));
  const next = el("ul.nextlist", {}, o.queue.next.map((x) =>
    el("li", {}, el("a", { href: `#/review/${encodeURIComponent(x.segment_id)}` }, LANG[x.language] || x.language, " · ", reasonLabel(x.tier_reason)),
      el("span", {}, fmt.s(x.duration_s)))));
  box.append(el("section", {}, el("h2", {}, "How far to trust it"), claims, el("p", { style: { marginTop: "12px" } }, el("a", { href: "#/trust" }, "How these were measured"))),
    el("div.cols", {},
    el("section", {}, el("h2", {}, "Why segments were held back"), reasons),
    el("section", {}, el("h2", {}, "Review next"), o.queue.next.length ? next : el("p.mut", {}, "Nothing waits for review."))));

  if (o.stages.length) {
    box.append(el("h2", {}, "Pipeline speed on this machine"),
      el("p.mut", {}, o.machine ? `${o.machine.gpu}, ${o.machine.cpu}` : ""),
      el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Stage"), el("th.r", {}, "Seconds"), el("th.r", {}, "Audio"), el("th.r", {}, "× real time"))),
        el("tbody", {}, o.stages.map((s) => el("tr", {}, el("td", {}, s.stage), el("td.r", {}, fmt.n(Math.round(s.seconds))),
          el("td.r", {}, s.audio_hours != null ? fmt.h(s.audio_hours) : "–"), el("td.r", {}, s.x_realtime != null ? fmt.n(Math.round(s.x_realtime)) : "–"))))));
  }
}

// ── segments ─────────────────────────────────────────────────────────────────────────────────────────────────────
export function applyFilters(all, q) {
  const s = (q.q || "").trim().toLowerCase();
  return all.filter((x) => (!q.lang || x.language === q.lang) && (!q.tier || x.tier === q.tier)
    && (!q.reason || x.tier_reason === q.reason) && (!q.tts || x.tts_grade) && (!q.pii || x.pii)
    && (!q.supplied || x.supplied) && (!q.batch || x.ingest_batch === q.batch) && (!q.mix || x.code_mix > 0)
    && (!q.human || x.human)
    && (!s || x.text.toLowerCase().includes(s) || x.segment_id.toLowerCase().includes(s)));
}
function setQuery(q) {
  const qs = new URLSearchParams(Object.entries(q).filter(([, v]) => v)).toString();
  history.replaceState(null, "", `#/segments${qs ? "?" + qs : ""}`);
}
async function segments(p, box) {
  const all = await segs(true);
  const q = { ...p.q };
  const langs = [...new Set(all.map((x) => x.language))].sort();
  const reasons = [...new Set(all.map((x) => x.tier_reason))].sort();
  const list = el("tbody"), count = el("span.count", { "aria-live": "polite" });
  let shown = [], drawn = 0;
  const more = el("tr", {}, el("td", { colspan: 6 }, ""));
  const draw = (n) => {
    const frag = document.createDocumentFragment();
    for (const x of shown.slice(drawn, drawn + n)) {
      const go = () => (location.hash = `#/segment/${encodeURIComponent(x.segment_id)}`);
      frag.append(el("tr.link", { tabindex: "0", onclick: go, onkeydown: (e) => e.key === "Enter" && go() },
        el("td", {}, el("span.tier." + x.tier, { title: x.tier }, el("span.sr", {}, x.tier))),
        el("td.text", { lang: x.language, title: x.text }, x.text || el("span.faint", {}, "(no words)")),
        el("td.why", {}, reasonLabel(x.tier_reason)),
        el("td", {}, el("span.flags", {}, x.pii && el("span.flag.pii", { title: "a personal number was cut out" }, "redacted"),
          x.tts_grade && el("span.flag", { title: "clean enough to train a voice" }, "voice"),
          x.supplied && el("span.flag", { title: x.supplied_text_ok ? "supplied transcript, verified" : "supplied transcript, did not hold up" }, x.supplied_text_ok ? "supplied, verified" : "supplied, suspect"),
          x.code_mix > 0 && el("span.flag", { title: `${Math.round(x.code_mix * 100)}% of the words are English` }, "English words"),
          x.human && el("span.flag", { title: "a reviewer's decision, kept on every rerun" }, "reviewed"),
          x.decided && el("span.flag", {}, `you: ${x.decided}`))),
        el("td.r.faint", {}, LANG[x.language] || x.language),
        el("td.r.num", {}, fmt.s(x.duration_s))));
    }
    drawn += n; more.before(frag);
    more.hidden = drawn >= shown.length;
  };
  const refresh = () => {
    shown = applyFilters(all, q); store.filtered = shown.map((x) => x.segment_id);
    list.replaceChildren(more); drawn = 0; draw(120);
    const h = shown.reduce((a, x) => a + x.duration_s, 0) / 3600;
    count.textContent = `${fmt.n(shown.length)} segments, ${fmt.h(h)}`;
    setQuery(q);
  };
  const obs = new IntersectionObserver((e) => e[0].isIntersecting && drawn < shown.length && draw(120), { rootMargin: "600px" });
  obs.observe(more);
  const sel = (name, opts, label) => el("select.field", { "aria-label": label, onchange: (e) => { q[name] = e.target.value; refresh(); } },
    el("option", { value: "" }, label), opts.map(([v, t]) => el("option", { value: v, selected: q[name] === v }, t)));
  const tierBtns = ["", "accept", "review", "reject"].map((t) => el("button", { type: "button", "aria-pressed": String((q.tier || "") === t),
    onclick: (e) => { q.tier = t; e.target.parentNode.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === e.target))); refresh(); } },
    t ? t[0].toUpperCase() + t.slice(1) : "All"));
  const chk = (name, label) => el("label.check", {}, el("input", { type: "checkbox", checked: !!q[name], onchange: (e) => { q[name] = e.target.checked ? "1" : ""; refresh(); } }), label);
  let timer;
  box.append(el("div.head", {}, el("h1", {}, "Segments")),
    el("div.filters", {},
      el("input.field", { type: "search", placeholder: "Search words or segment id", value: q.q || "", "aria-label": "Search",
        oninput: (e) => { clearTimeout(timer); timer = setTimeout(() => { q.q = e.target.value; refresh(); }, 160); } }),
      el("div.seg", { role: "group", "aria-label": "Tier" }, tierBtns),
      sel("lang", langs.map((l) => [l, LANG[l] || l]), "All languages"),
      sel("reason", reasons.map((r) => [r, reasonLabel(r)]), "Any reason"),
      chk("tts", "Voice-grade"), chk("pii", "Redacted"), chk("supplied", "Supplied text"), chk("mix", "English words"),
      chk("human", "Reviewed"), count),
    el("table.rows", {}, el("thead", {}, el("tr", {}, el("th", {}, el("span.sr", {}, "Tier")), el("th", {}, "Transcript"), el("th", {}, "Reason"),
      el("th", {}, ""), el("th.r", {}, "Language"), el("th.r", {}, "Length"))), list));
  refresh();
  return () => obs.disconnect();
}

// ── ingest ───────────────────────────────────────────────────────────────────────────────────────────────────────
async function ingest(p, box) {
  if (STATIC) {                       // a static host has no server to process audio: send people to the live console
    const live = await fetch("live.json").then((r) => r.ok ? r.json() : null).catch(() => null);
    if (live?.url) box.append(el("div.head", {}, el("h1", {}, "Add data")),
      el("p", {}, "Uploads run on the live console, which processes each recording on the machine that holds the data."),
      el("p", {}, el("a.btn.primary", { href: `${live.url}/console/#/ingest`, target: "_blank", rel: "noopener" }, "Open Add data on the live console")),
      el("p.mut", {}, "It asks for the reviewer password. If it does not open, the machine is offline; the steps below work on any machine."));
    box.append(live?.url ? el("h2", {}, "Run it yourself") : el("div.head", {}, el("h1", {}, "Add data")),
      el("p", {}, "Uploading runs on the live console, because every new recording is segmented, transcribed by Prisma and checked against its audio on the machine that holds the data."),
      el("ol", {}, el("li", {}, "Clone github.com/RiyanKothari/asr-curation and install it (README, Run it)."),
        el("li", {}, "Put GNANI_API_KEY in .env, then run: python -m curate.cli serve"),
        el("li", {}, "Open Add data and drop in audio or video in any format (mp3, m4a, ogg, mp4, zip of folders), with or without transcripts (.txt, .srt, .json or a CSV manifest)."),
        el("li", {}, "Or from the command line: python -m curate.cli ingest <files | folders | zips>")),
      el("p.mut", {}, "Each upload's transcripts are checked against its audio, not trusted; new segments join the dataset, the review queue and the next training bundle."));
    return;
  }
  const log = el("div.log", { hidden: true, "aria-live": "polite" });
  const out = el("div");
  const lang = el("select.field", { "aria-label": "Language of the recordings" },
    el("option", { value: "" }, "Detect the language"), Object.entries(LANG).map(([k, v]) => el("option", { value: k }, v)));
  const pick = el("input", { type: "file", multiple: true, hidden: true, onchange: (e) => send([...e.target.files].map((f) => [f.name, f])) });
  const pickDir = el("input", { type: "file", multiple: true, webkitdirectory: true, hidden: true,
    onchange: (e) => send([...e.target.files].map((f) => [f.webkitRelativePath || f.name, f])) });
  const drop = el("div.drop", {},
    el("h3", {}, "Drop recordings, transcripts or a whole folder"),
    el("p.mut", {}, "Audio or video in any common format (wav, mp3, m4a, ogg, opus, flac, webm, mp4), zip archives, and transcripts beside them with the same name (txt, srt, vtt, json), or one manifest (csv, tsv, jsonl). Supplied transcripts are checked against the audio, not trusted."),
    el("div.actions", { style: { justifyContent: "center" } },
      el("button.btn", { type: "button", onclick: () => pick.click() }, "Choose files"),
      el("button.btn", { type: "button", onclick: () => pickDir.click() }, "Choose a folder"), lang),
    pick, pickDir);
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", async (e) => {
    e.preventDefault(); drop.classList.remove("over");
    const files = [];
    const walk = async (entry, path) => {
      if (entry.isFile) files.push([path + entry.name, await new Promise((res, rej) => entry.file(res, rej))]);
      else if (entry.isDirectory) {
        const rd = entry.createReader();
        for (;;) { const ents = await new Promise((res) => rd.readEntries(res)); if (!ents.length) break;
          for (const c of ents) await walk(c, path + entry.name + "/"); }
      }
    };
    for (const it of e.dataTransfer.items) { const en = it.webkitGetAsEntry && it.webkitGetAsEntry(); if (en) await walk(en, ""); }
    send(files);
  });

  async function send(files) {
    if (!files.length) return;
    const up = [...crypto.getRandomValues(new Uint8Array(6))].map((b) => b.toString(16).padStart(2, "0")).join("");
    log.hidden = false; log.textContent = ""; out.replaceChildren();
    const say = (s) => { log.textContent += s + "\n"; log.scrollTop = log.scrollHeight; };
    let bytes = 0; const total = files.reduce((a, [, f]) => a + f.size, 0);
    for (const [name, f] of files) {
      const r = await fetch(`/upload?up=${up}&name=${encodeURIComponent(name)}`, { method: "PUT", body: f });
      if (!r.ok) { say(`could not upload ${name}: ${r.status}`); return; }
      bytes += f.size; say(`uploaded ${name} (${Math.round(bytes / total * 100)}%)`);
    }
    let job;
    try { job = (await post(`/ingest?up=${up}&language=${lang.value}`, {})).job; }
    catch (e) { say(e.message); return; }
    say("processing: decoding, splitting into segments, language, transcription, checks…");
    let seen = 0;
    for (;;) {
      await new Promise((r) => setTimeout(r, 1500));
      const j = await api(`/job?id=${job}`);
      for (const l of j.log.slice(seen)) say(l);
      seen = j.log.length;
      if (j.status !== "running") { if (j.status === "done") summary(j); break; }
    }
    store.segs = null; refreshNav(); loadBatches();
  }
  function summary(j) {
    const s = j.summary, rep = j.report || {};
    const st = {}; (rep.files || []).forEach((f) => (st[f.status || "added"] = (st[f.status || "added"] || 0) + 1));
    out.replaceChildren(el("h2", {}, "What happened to this batch"),
      el("dl.facts", {},
        el("dt", {}, "Files"), el("dd", {}, Object.entries(st).map(([k, v]) => `${v} ${k.replaceAll("_", " ")}`).join(", ") || "none"),
        el("dt", {}, "Segments"), el("dd", {}, `${fmt.n(s.segments)}: ` + ["accept", "review", "reject"].map((t) => `${s.tiers[t] || 0} ${t}`).join(", ")),
        el("dt", {}, "Supplied text"), el("dd", {}, s.supplied.segments ? `${s.supplied.verified} of ${s.supplied.segments} segments verified against the audio` +
          (Object.keys(s.supplied.suspect).length ? `; flagged: ${Object.entries(s.supplied.suspect).map(([k, v]) => `${reasonLabel(k)} ${v}`).join(", ")}` : "") : "none supplied"),
        s.supplied.prisma_cer_vs_verified != null && el("dt", {}, "Prisma vs verified text"),
        s.supplied.prisma_cer_vs_verified != null && el("dd", {}, `${fmt.pct(s.supplied.prisma_cer_vs_verified)} character error rate`)),
      el("div.actions", {}, el("a.btn.primary", { href: `#/segments?batch=${encodeURIComponent(rep.batch)}` }, "Open this batch's segments")));
  }
  const hist = el("div");
  async function loadBatches() {
    const b = await api("/api/batches").catch(() => []);
    hist.replaceChildren(b.length ? el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Batch"), el("th.r", {}, "Files"), el("th", {}, "Outcome"), el("th.r", {}, "Segments"))),
      el("tbody", {}, b.slice().reverse().map((x) => el("tr.link", { onclick: () => (location.hash = `#/segments?batch=${encodeURIComponent(x.batch)}`) },
        el("td.id", {}, x.batch), el("td.r", {}, fmt.n(x.files)),
        el("td", {}, Object.entries(x.statuses).map(([k, v]) => `${v} ${k.replaceAll("_", " ")}`).join(", ")),
        el("td.r", {}, fmt.n(x.segments))))))
      : el("p.mut", {}, "No outside data added to this run yet."));
  }
  box.append(el("div.head", {}, el("h1", {}, "Add data")),
    el("p.mut", {}, "Recordings added here go through every stage, then join this dataset under the same rules. Copies of audio already in the dataset are found and skipped, even when re-encoded."),
    drop, el("h2", {}, "Progress"), log, out, el("h2", {}, "Earlier batches"), hist);
  loadBatches();
}

// ── trust ────────────────────────────────────────────────────────────────────────────────────────────────────────
const KIND = { change_number: "A number changed", drop_middle: "Words dropped from the middle", hallucinated_tail: "Invented words added at the end",
  misaligned_label: "Transcript of a different clip", repetition_loop: "Words repeated in a loop", swap_words: "Words swapped for others",
  truncate: "Transcript cut short", wrong_language: "Transcript in the wrong language" };
const PROFILE = { clean: "Clean line", landline: "Landline (narrowband)", fan_room: "Room with a fan", street: "Street noise", market: "Busy market" };
async function trust(p, box) {
  const t = await api("/api/trust");
  const st = t.selftest || {};
  box.append(el("div.head", {}, el("h1", {}, "Self-test")),
    el("p", {}, "Every run sits an exam it cannot see the answers to: the pipeline is fed transcripts with errors planted on purpose, and clips whose correct text is known, played through simulated phone lines. These numbers are how well it did, so thresholds come with a measured error rate instead of a guess."));
  if (!st.canaries) { box.append(el("p.empty", {}, "This run has not sat the self-test yet. Run ", el("code", {}, "curate run --from selftest"), ".")); return; }
  const c = st.canaries;
  box.append(el("h2", {}, `Planted errors: ${c.caught} of ${c.planted} caught`),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Error planted in a correct transcript"), el("th.r", {}, "Caught"), el("th", {}, ""))),
      el("tbody", {}, Object.entries(c.by_kind).map(([k, v]) => el("tr", {}, el("td", {}, KIND[k] || reasonLabel(k)),
        el("td.r", {}, `${v.caught}/${v.planted}`),
        el("td", { style: { width: "40%" } }, el("div.bar", {}, el("i.a", { style: { width: `${v.caught / v.planted * 100}%` } }), el("i.x", { style: { width: `${(1 - v.caught / v.planted) * 100}%` } }))))))));
  const ka = st.known_answer;
  if (ka) box.append(el("h2", {}, `Known-answer clips: ${ka.items} through simulated phone lines`),
    el("dl.facts", {},
      el("dt", {}, "Accepted and correct"), el("dd", {}, `${fmt.pct(ka.precision_accept)} of accepted clips (true character error rate ${fmt.pct(ka.true_cer_of_accepted)}, against ${fmt.pct(ka.true_cer_of_all)} over all clips)`),
      el("dt", {}, "Good clips kept"), el("dd", {}, `${fmt.pct(ka.recall_good)} of clips with a good transcript were accepted`),
      el("dt", {}, "Language identified"), el("dd", {}, `${fmt.pct(ka.lid_accuracy)} (acoustic model alone ${fmt.pct(ka.lid_accuracy_by_source.voxlingua_alone)}, Prisma alone ${fmt.pct(ka.lid_accuracy_by_source.prisma_auto_alone)})`)),
    el("table", { style: { marginTop: "14px" } }, el("thead", {}, el("tr", {}, el("th", {}, "Line"), el("th.r", {}, "Clips"), el("th.r", {}, "True error rate"), el("th.r", {}, "Accepted"))),
      el("tbody", {}, Object.entries(ka.by_profile).map(([k, v]) => el("tr", {}, el("td", {}, PROFILE[k] || k), el("td.r", {}, v.n), el("td.r", {}, fmt.pct(v.true_cer)), el("td.r", {}, `${v.accepted}/${v.n}`))))));
  const cal = st.calibration;
  if (cal) {
    const W = 320, H = 240, P = 34, x = (v) => P + v * (W - P - 8), y = (v) => H - P - v * (H - P - 8);
    const g = sv("svg", { class: "rel", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Predicted probability of a good transcript against the share that were good" },
      sv("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "var(--line-2)", "stroke-dasharray": "3 3" }),
      sv("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(0), stroke: "var(--line-2)" }), sv("line", { x1: x(0), y1: y(0), x2: x(0), y2: y(1), stroke: "var(--line-2)" }),
      [0, .5, 1].map((v) => [sv("text", { x: x(v), y: H - 14, "text-anchor": "middle" }, String(v)), sv("text", { x: P - 6, y: y(v) + 4, "text-anchor": "end" }, String(v))]),
      sv("text", { x: x(.5), y: H - 1, "text-anchor": "middle" }, "predicted chance it is good"),
      sv("polyline", { points: cal.reliability.map((b) => `${x(b.mean_p)},${y(b.actual_good)}`).join(" "), fill: "none", stroke: "var(--accent)", "stroke-width": 2 }),
      cal.reliability.map((b) => sv("circle", { cx: x(b.mean_p), cy: y(b.actual_good), r: 3 + Math.sqrt(b.n) / 3, fill: "var(--accent)", "fill-opacity": .25, stroke: "var(--accent)" },
        sv("title", {}, `${b.p_range}: ${b.n} segments, predicted ${fmt.pct(b.mean_p)}, actually good ${fmt.pct(b.actual_good)}`))));
    box.append(el("h2", {}, "Is the quality estimate honest?"),
      el("div.cols", {}, el("div", {}, g),
        el("div", {}, el("p", {}, `Across ${cal.n} segments with a known verdict, the estimate's Brier score is ${cal.brier.toFixed(3)}. On the chart, a point on the dashed line means the estimate is right about itself: of segments it gave about 70%, about 70% really were good. Larger points hold more segments.`),
          el("p.mut", {}, `Labels come from planted errors, known-answer clips${t.human_labels ? `, and ${t.human_labels} reviewer decisions` : ""}${st.supplied_transcripts ? ", and verified supplied transcripts" : ""}.`),
          el("p.mut", {}, `${t.benchmark_held_out} segments match a public benchmark sentence and are held out of training.`))));
    const pr = cal.promote;
    box.append(el("h2", {}, "What the estimate is allowed to decide"),
      pr ? el("p", {}, `Review segments whose estimated chance of being good is at least ${pr.threshold} are accepted without a person: ${t.promoted} in this dataset. The line is set where labelled segments the estimate never saw were good ${fmt.pct(pr.precision_cv)} of the time (${pr.n_above} of them above it). Segments held for a number, a privacy cut or a supplied transcript always wait for a person.`)
         : el("p", {}, "No confidence level reaches the target precision on the labelled segments yet, so nothing is accepted on the estimate alone. Reviewer decisions add labels; the line is measured again each round."),
      pr && Object.keys(pr.by_source || {}).length ? el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Labelled segments above the line"), el("th.r", {}, "Segments"), el("th.r", {}, "Good"))),
        el("tbody", {}, Object.entries(pr.by_source).map(([k, v]) => el("tr", {}, el("td", {}, SRC[k] || k), el("td.r", {}, v.n), el("td.r", {}, fmt.pct(v.precision)))))) : null);
  }
  const L = t.loop || [];
  box.append(el("h2", {}, "Review rounds"));
  if (!L.length) { box.append(el("p.empty", {}, "No review round has run. Decide segments in Review, then press Apply, or run ", el("code", {}, "curate loop"), ".")); return; }
  box.append(el("p", {}, "Each round applies reviewers' decisions, keeps them for every later run, refits the estimate with them as labels, measures the line again and re-ranks the queue so the next hour of listening goes where the estimate is least sure."),
    el("table", {}, el("thead", {}, el("tr", {}, ["Round", "Decisions", "Accepted", "Waiting for review", "Decided by people", "Accepted on the estimate", "Brier"].map((h, i) => el(i ? "th.r" : "th", {}, h)))),
      el("tbody", {}, L.slice(-8).map((e) => el("tr", {}, el("td", {}, String(e.round)), el("td.r", {}, e.decisions_this_round),
        el("td.r", {}, fmt.h(e.after.accept_h)), el("td.r", {}, e.after.review_n), el("td.r", {}, e.after.human), el("td.r", {}, e.after.promoted),
        el("td.r", {}, e.after.brier == null ? "–" : e.after.brier.toFixed(3)))))));
}
const SRC = { planted: "Planted errors (all bad on purpose)", known_answer: "Known-answer clips", benchmark: "Benchmark sentences", human: "Reviewer decisions", supplied: "Verified supplied transcripts" };

// ── privacy ──────────────────────────────────────────────────────────────────────────────────────────────────────
async function privacy(p, box) {
  const d = await api("/api/privacy");
  box.append(el("div.head", {}, el("h1", {}, "Redaction")),
    el("p", {}, `Call audio carries account, card, ID, OTP and phone numbers, read out digit by digit or in groups ("ninety-eight forty-five…"). A run of ${d.config.min_digits || 4} or more spoken digits is treated as one. It is masked in every transcript field and cut from the audio at the times forced alignment gives for its words; the dataset ships only the cut audio. Amounts, years and rough ranges are left alone.`));
  if (!d.segments.length) { box.append(el("p.empty", {}, "No segment in this run holds a dictated personal number.")); return; }
  box.append(el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Segment"), el("th", {}, "Transcript as shipped"), el("th.r", {}, "Digits"), el("th", {}, "Audio"))),
    el("tbody", {}, d.segments.map((x) => el("tr.link", { onclick: () => (location.hash = `#/segment/${encodeURIComponent(x.segment_id)}`) },
      el("td.id", {}, x.segment_id), el("td.indic", {}, x.text), el("td.r", {}, (x.pii_runs || []).map((r) => r.digits).join(", ")),
      el("td", {}, x.pii_audio_redacted ? `cut at ${(x.pii_spans_s || []).map(([a, b]) => `${a.toFixed(2)}–${b.toFixed(2)} s`).join(", ")}` : el("span.err", {}, "not located: rejected")))))));
}

// ── exports ──────────────────────────────────────────────────────────────────────────────────────────────────────
async function exports(p, box) {
  const d = await api("/api/exports");
  const kb = (b) => b > 1 << 20 ? `${(b / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`;
  box.append(el("div.head", {}, el("h1", {}, "Exports")),
    el("p", {}, "Everything a trainer needs, in the dataset folder of this run. Accepted segments only; splits keep each speaker and each recording on one side; benchmark sentences are held out."),
    el("h2", {}, "Speech recognition: NeMo tarred, bucketed by length"),
    d.buckets.length ? el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Language"), el("th", {}, "Bucket"), el("th.r", {}, "Clips"), el("th.r", {}, "Hours"), el("th.r", {}, "Shards"))),
      el("tbody", {}, d.buckets.map((b) => el("tr", {}, el("td", {}, LANG[b.lang] || b.lang), el("td.id", {}, b.bucket), el("td.r", {}, fmt.n(b.clips)), el("td.r", {}, fmt.h(b.hours)), el("td.r", {}, b.shards)))))
      : el("p.mut", {}, "Not exported yet."),
    el("h2", {}, "Speech generation: voice-grade clips"),
    d.tts.length ? el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Language"), el("th.r", {}, "Clips"), el("th.r", {}, "Hours"), el("th", {}, "Manifest"))),
      el("tbody", {}, d.tts.map((t) => el("tr", {}, el("td", {}, LANG[t.lang] || t.lang), el("td.r", {}, fmt.n(t.n)), el("td.r", {}, fmt.h(t.h)), el("td.id", {}, `tts_${t.lang}.jsonl`)))))
      : el("p.mut", {}, "No clip met the voice grade."),
    el("h2", {}, "Files"),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "File"), el("th.r", {}, "Size"))),
      el("tbody", {}, d.files.map((f) => el("tr", {}, el("td", {}, el("a", { href: `/dataset/${encodeURIComponent(f.name)}`, download: f.name }, f.name)), el("td.r", {}, kb(f.bytes)))))),
    el("p.mut", { style: { marginTop: "10px" } }, `${d.shards} WebDataset shard(s) in shards/.`));
}

render();
refreshNav();
