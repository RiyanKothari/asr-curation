// One segment, with its evidence: the waveform, each transcript word placed where forced alignment says it is spoken,
// coloured by how well the audio supports it, and the redacted spans blacked out. Also the review workflow.
import { $, el, api, post, fmt, LANG, why, reasonLabel, toast, icon, ICON, segs, store, refreshNav, media, STATIC, LIVE_URL } from "./app.js";
import { romanise, convertScript, mainScript, LANG_SCRIPT, SCRIPTS, SCRIPT_NAME } from "./translit.js";

const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Word-level diff: the words of `other` not in the longest common subsequence with `base` are marked. */
function diffWords(base, other) {
  const a = (base || "").split(/\s+/).filter(Boolean), b = (other || "").split(/\s+/).filter(Boolean);
  const n = a.length, m = b.length, L = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out = []; let i = 0, j = 0;
  while (j < m) {
    if (i < n && a[i] === b[j]) { out.push(b[j]); i++; j++; }
    else if (i < n && L[i + 1][j] >= L[i][j + 1]) i++;
    else { out.push(el("ins", {}, b[j])); j++; }
    out.push(" ");
  }
  return out;
}

const SCORE = (s) => s == null ? "" : s < -5 ? "bad" : s < -1 ? "weak" : "";

/** The evidence strip. Returns {node, audio, destroy}. */
function strip(seg, version) {
  const dur = seg.duration_s;
  const canvas = el("canvas", { role: "slider", tabindex: "0", "aria-label": "Position in the clip", "aria-valuemin": 0, "aria-valuemax": dur.toFixed(1), "aria-valuenow": 0 });
  const words = el("div.words");
  const marks = el("div");
  const state = el("span.faint", {}, "Placing words on the audio…");
  const audio = el("audio", { preload: "auto" });
  const node = el("div.strip", {}, canvas, marks, words, el("div.head2", {}, el("span", {}, "0:00.0"), state, el("span", {}, fmt.t(dur))));
  let peaks = null, raf = 0, wordEls = [], placed = null, dead = false;
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = devicePixelRatio || 1;
    if (!w) return;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    // spans of words the audio does not support, behind the wave
    if (placed) for (const p of placed) if (SCORE(p.score)) {
      g.fillStyle = css(p.score < -5 ? "--reject-soft" : "--review-soft");
      g.fillRect((p.t0 / dur) * w, 0, ((p.t1 - p.t0) / dur) * w, h);
    }
    if (!peaks) { g.fillStyle = css("--line"); g.fillRect(0, h / 2 - 0.5, w, 1); return; }
    const cols = Math.floor(w / 3), at = audio.currentTime / dur, mid = h / 2;
    for (let i = 0; i < cols; i++) {
      const v = peaks[Math.floor((i / cols) * peaks.length)] || 0, bh = Math.max(1, v * (h - 6));
      g.fillStyle = css(i / cols <= at ? "--wave-played" : "--wave");
      g.fillRect(i * 3, mid - bh / 2, 2, bh);
    }
  }
  function tick() {
    draw();
    const t = audio.currentTime;
    canvas.setAttribute("aria-valuenow", t.toFixed(1));
    node.querySelector(".head2 span").textContent = fmt.t(t);
    if (placed) wordEls.forEach((e, i) => e.classList.toggle("now", t >= placed[i].t0 && t < placed[i].t1));
    if (!audio.paused) raf = requestAnimationFrame(tick);
  }
  audio.addEventListener("play", () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); });
  audio.addEventListener("pause", tick); audio.addEventListener("seeked", tick); audio.addEventListener("ended", tick);
  const seek = (t) => { audio.currentTime = Math.max(0, Math.min(dur, t)); tick(); };
  canvas.addEventListener("click", (e) => { const r = canvas.getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * dur); });
  canvas.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { seek(audio.currentTime + 1); e.preventDefault(); }
    if (e.key === "ArrowLeft") { seek(audio.currentTime - 1); e.preventDefault(); }
  });

  // audio: fetched once, decoded for the waveform, and played from the same bytes
  (async () => {
    try {
      const r = await fetch(media(`/api/audio?id=${encodeURIComponent(seg.segment_id)}&v=${version}`));
      if (!r.ok) throw new Error(r.status);
      const buf = await r.arrayBuffer();
      if (dead) return;
      audio.src = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
      const ctx = new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(1, 2, 16000);
      const ab = await ctx.decodeAudioData(buf.slice(0));
      const d = ab.getChannelData(0), n = 900, step = Math.max(1, Math.floor(d.length / n));
      const pk = new Float32Array(n);
      for (let i = 0; i < n; i++) { let m = 0; for (let j = i * step; j < Math.min(d.length, (i + 1) * step); j++) m = Math.max(m, Math.abs(d[j])); pk[i] = m; }
      const top = Math.max(...pk) || 1; peaks = pk.map((v) => Math.sqrt(v / top));
      draw();
    } catch (e) { state.textContent = "Audio could not be loaded."; }
  })();

  // redacted spans: a black bar wipes across each, acting out the cut
  function redactions() {
    marks.replaceChildren();
    if (version !== "dataset") return;
    for (const [a, b] of seg.pii_spans_s || []) {
      marks.append(el("div.redact", { style: { left: `${(a / dur) * 100}%`, width: `${((b - a) / dur) * 100}%` }, title: "a personal number was cut out here" },
        el("span", {}, "redacted")));
    }
  }

  // words: first laid out as plain text, then each one moves to the time the audio says it is spoken
  (async () => {
    let a;
    try { a = await api(`/api/align?id=${encodeURIComponent(seg.segment_id)}`); } catch (e) { a = { error: "x", message: e.message }; }
    if (dead) return;
    if (a.error) { state.textContent = a.message || "Word timing is not available."; redactions(); return; }
    placed = a.words; state.textContent = "";
    const W = canvas.clientWidth || 800;
    wordEls = placed.map((p) => el("span.w" + (SCORE(p.score) ? "." + SCORE(p.score) : ""),
      { lang: seg.language, title: p.score == null ? `${p.t0.toFixed(2)}–${p.t1.toFixed(2)} s` : `${p.t0.toFixed(2)}–${p.t1.toFixed(2)} s, audio support ${p.score.toFixed(2)}`,
        onclick: () => { seek(p.t0); audio.play(); } }, p.w));
    words.replaceChildren(...wordEls);
    // final positions: x from the start time, a lane below any word it would overlap
    const lanes = [], target = wordEls.map((e, i) => {
      const x = Math.min((placed[i].t0 / dur) * W, W - e.offsetWidth), wd = e.offsetWidth;
      let lane = lanes.findIndex((end) => x >= end + 4); if (lane < 0) { lane = lanes.length; lanes.push(0); }
      lanes[lane] = x + wd; return { x, y: 6 + lane * 26 };
    });
    words.style.height = `${12 + lanes.length * 26}px`;
    // start: as a line of text; end: on the timeline
    let fx = 0, fy = 6;
    wordEls.forEach((e, i) => {
      const w = e.offsetWidth;
      if (fx + w > W) { fx = 0; fy += 26; }
      const from = { x: fx, y: fy }; fx += w + 6;
      e.style.left = `${target[i].x}px`; e.style.top = `${target[i].y}px`;
      if (!reduce) e.animate([{ transform: `translate(${from.x - target[i].x}px, ${from.y - target[i].y}px)`, opacity: .55 },
        { transform: "none", opacity: 1 }], { duration: 640, delay: Math.min(i * 14, 320) + 120, easing: "cubic-bezier(0.16, 1, 0.3, 1)", fill: "backwards" });
    });
    draw();
    setTimeout(redactions, reduce ? 0 : 520);
  })();

  const onResize = () => draw();
  addEventListener("resize", onResize); addEventListener("themechange", onResize);
  return { node, audio, destroy() { dead = true; cancelAnimationFrame(raf); audio.pause(); removeEventListener("resize", onResize);
    removeEventListener("themechange", onResize); if (audio.src) URL.revokeObjectURL(audio.src); } };
}

function signals(x) {
  const s = x.signals || {}, base = s.agree_base;
  const rows = [
    ["Transcript fits the audio", x.fit_prisma, (v) => v.toFixed(2), "0 is a perfect fit; below −1 weak, below −2 it does not match", (v) => v < -1],
    ["Disagreement between the two recognisers", x.agree_cer, (v) => fmt.pct(v), base != null ? `usual for this language: ${fmt.pct(base)}` : "", (v) => base != null && v > base * 1.8 + 0.05],
    ["Speech the transcript leaves out", x.unexplained_speech_s, (v) => `${v.toFixed(1)} s`, "1.2 s or more is flagged", (v) => v >= 1.2],
    ["Least supported word", s.weakest_word, (v) => v.toFixed(1), "below −15 the word is not heard", (v) => v < -15],
    ["Characters per second", x.cps, (v) => v.toFixed(1), "far outside the speaker's pace means missing or invented text", () => false],
    ["Chance the transcript is good", x.quality, (v) => fmt.pct(v, 0), "calibrated on the self-test", (v) => v < 0.5],
    ["Perceived quality (DNSMOS overall)", x.mos_ovr, (v) => v.toFixed(2), "1 to 5; voice training needs 3.0 or more", (v) => v < 2.5],
    ["Real bandwidth", x.effective_bandwidth_hz, (v) => `${(v / 1000).toFixed(1)} kHz`, "about 3.4 kHz means a phone line", () => false],
    ["Signal to noise", x.snr_db, (v) => `${v.toFixed(0)} dB`, "", (v) => v < 5],
    ["Two voices at once", x.overlap_frac, (v) => fmt.pct(v, 0), "of the clip", (v) => v > 0.3],
    ["Speaker label doubt", x.speaker_ambiguity, (v) => v.toFixed(2), "0 sure, 1 unsure", (v) => v > 0.5],
    ["Who heard which language", x.lid_witnesses ? x.language : null, (v) => LANG[v] || v,
      x.lid_witnesses ? Object.entries({ "the voice": "voice", "Prisma": "prisma", "each language's ear": "ear", "the sounds it wrote": "sounds" })
        .filter(([, k]) => k in x.lid_witnesses).map(([n, k]) => `${n} ${LANG[x.lid_witnesses[k]] || x.lid_witnesses[k] || "no call"}`).join(", ")
        + (x.lid_prior ? `; the speaker's other turns ${LANG[x.lid_prior] || x.lid_prior}` : "") : "",
      (v) => Object.values(x.lid_witnesses || {}).some((w) => w && w !== v)],
    ["Language confidence", x.language_conf,(v) => fmt.pct(v, 0), Object.entries(x.lid_top3 || {}).map(([l, v]) => `${LANG[l] || l} ${fmt.pct(v, 0)}`).join(", "), (v) => v < 0.6],
  ].filter((r) => r[1] != null);
  return el("table.sig", {}, el("tbody", {}, rows.map(([name, v, f, note, off]) =>
    el("tr" + (off(v) ? ".off" : ""), {}, el("td", {}, name, note ? el("div.faint", { style: { fontSize: "12.5px" } }, note) : null), el("td.v", {}, f(v))))));
}

async function queueIds() {
  const all = await segs();
  return all.filter((x) => x.tier === "review" && !x.decided).sort((a, b) => (b.review_priority || 0) - (a.review_priority || 0)).map((x) => x.segment_id);
}

export async function segmentView(p, box, opts = {}) {
  const review = !!opts.review;
  let id = p.arg;
  if (review && !id) {
    const q = await queueIds();
    if (!q.length) return reviewDone(box);
    id = q[0]; history.replaceState(null, "", `#/review/${encodeURIComponent(id)}`);
  }
  const x = await api(`/api/segment?id=${encodeURIComponent(id)}`);
  const all = await segs();
  const order = review ? await queueIds() : (store.filtered || all.map((s) => s.segment_id));
  const at = order.indexOf(id);
  const go = (d) => { const n = order[(at < 0 ? 0 : at) + d]; if (n) location.hash = `#/${review ? "review" : "segment"}/${encodeURIComponent(n)}`; };

  const redacted = !!x.pii_audio_redacted;
  let version = "dataset";
  let st = strip(x, version);
  const stripBox = el("div", {}, st.node);
  const play = el("button.btn", { type: "button", "aria-label": "Play", onclick: () => (st.audio.paused ? st.audio.play() : st.audio.pause()) }, icon(ICON.play), el("span", {}, "Play"), el("kbd", {}, "Space"));
  const setPlay = () => { play.replaceChildren(icon(st.audio.paused ? ICON.play : ICON.pause), el("span", {}, st.audio.paused ? "Play" : "Pause"), el("kbd", {}, "Space")); };
  const bindAudio = () => { ["play", "pause", "ended"].forEach((e) => st.audio.addEventListener(e, setPlay)); };
  bindAudio();
  const verBtn = redacted && el("button.btn", { type: "button", onclick: () => {
    version = version === "dataset" ? "original" : "dataset";
    st.destroy(); st = strip(x, version); stripBox.replaceChildren(st.node); bindAudio(); setPlay();
    verBtn.textContent = version === "dataset" ? "Hear as recorded" : "Hear as shipped (redacted)";
  } }, "Hear as recorded");

  // decision controls
  const dec = x.decision || null;
  const editor = el("textarea.edit", { lang: x.language, "aria-label": "Transcript to keep", spellcheck: "false" }, x.text || "");
  editor.value = (dec && dec.text) || x.text || "";
  const status = el("span.mut", {}, dec ? `Your decision: ${dec.decision}${dec.language ? ` as ${LANG[dec.language] || dec.language}` : ""}${dec.text ? " with an edited transcript" : ""}.` : "");
  const editable = x.tier === "review" || review;
  let lang = (dec && dec.language) || x.language;
  const langSel = el("select.langpick", { "aria-label": "Language of this clip", title: "The language this clip is in. Change it if the machine got it wrong.",
    onchange: () => { lang = langSel.value; editor.lang = lang; checkLang(); } },
    Object.entries(LANG).map(([k, v]) => el("option", { value: k }, v)));
  langSel.value = lang;
  const langNote = el("div.langnote", { role: "status" });
  const mismatch = () => { const want = LANG_SCRIPT[lang], got = mainScript(editor.value); return got && want && got !== want ? [got, want] : null; };
  function checkLang() {
    const mm = mismatch();
    langNote.replaceChildren(...[
      lang !== x.language ? el("p", {}, `Accept saves it as ${LANG[lang] || lang}. The machine said ${LANG[x.language] || x.language}.`) : null,
      mm ? el("p.warn", {}, `The transcript is in ${SCRIPT_NAME[mm[0]]} letters, but ${LANG[lang] || lang} is written in ${SCRIPT_NAME[mm[1]]}. `,
        SCRIPTS[mm[0]] != null && SCRIPTS[mm[1]] != null ? el("button.btn.small", { type: "button", onclick: () => {
          editor.value = convertScript(editor.value, mm[1]); editor.dispatchEvent(new Event("input")); editor.focus();
        } }, `Rewrite in ${SCRIPT_NAME[mm[1]]} letters`) : "Type it in the right script before accepting.",
        SCRIPTS[mm[0]] != null && SCRIPTS[mm[1]] != null ? el("span.faint", {}, " Letter for letter: check the spelling after.") : null) : null].filter(Boolean));
  }
  editor.addEventListener("input", checkLang);
  async function decide(decision) {
    const text = decision === "accept" && editor.value.trim() !== (x.text || "").trim() ? editor.value.trim() : null;
    const language = editable && lang !== x.language ? lang : undefined;
    if (decision === "accept" && language && mismatch()) { toast(`Not saved: the transcript is not in ${SCRIPT_NAME[LANG_SCRIPT[lang]]} letters yet.`); return; }
    try {
      await post("/api/decide", { id: x.segment_id, decision, text, language });
      const s = (store.segs || []).find((s) => s.segment_id === x.segment_id); if (s) s.decided = decision;
      refreshNav();
      toast(decision ? `${decision === "accept" ? "Accepted" : "Rejected"}${decision === "accept" && language ? ` as ${LANG[language]}` : ""}${text ? " with your edit" : ""}. Saved.` : "Decision undone.");
      if (review && decision) { const q = await queueIds(); location.hash = q.length ? `#/review/${encodeURIComponent(q[0])}` : "#/review"; }
      else status.textContent = decision ? `Your decision: ${decision}.` : "";
    } catch (e) { toast(`Not saved: ${e.message}`); }
  }
  const actions = el("div.actions", {},
    el("button.btn.accept", { type: "button", onclick: () => decide("accept") }, icon(ICON.check), "Accept", el("kbd", {}, "A")),
    el("button.btn.reject", { type: "button", onclick: () => decide("reject") }, icon(ICON.x), "Reject", el("kbd", {}, "R")),
    el("button.btn", { type: "button", onclick: () => decide(null), disabled: !dec }, icon(ICON.undo), "Undo", el("kbd", {}, "U")),
    status);

  // one key puts another version's text in the editor: a wrong transcript is usually fixed by another version
  const alts = [];
  const use = (text) => {
    if (!(x.tier === "review" || review) || !text) return null;
    alts.push(text);
    const n = alts.length;
    return el("button.btn.use", { type: "button", title: "Put this text in the editor; Accept keeps it as the transcript",
      onclick: () => { editor.value = text; editor.dispatchEvent(new Event("input")); editor.focus(); } }, "Use this", el("kbd", {}, String(n)));
  };
  const rom = (t) => t ? el("div.rom", { lang: "en", "aria-label": "In Latin letters" }, romanise(t)) : null;
  const EN = {};                                     // field -> the node its English goes in
  const en = (field, t) => t ? (EN[field] = el("div.en", { lang: "en", "aria-label": "In English" })) : null;
  const edRom = el("div.rom", { lang: "en", "aria-label": "In Latin letters" });
  const setEdRom = () => { edRom.textContent = romanise(editor.value); };
  editor.addEventListener("input", setEdRom); setEdRom();
  const LATIN = "curate-latin";
  const latinBtn = el("button.btn.small", { type: "button", "aria-pressed": "false", title: "Show every version in Latin letters, for reviewers who do not read the script",
    onclick: () => setLatin(!texts.classList.contains("latin")) }, "Latin letters", el("kbd", {}, "L"));
  const setLatin = (on) => { texts.classList.toggle("latin", on); latinBtn.setAttribute("aria-pressed", String(on)); localStorage.setItem(LATIN, on ? "1" : "0"); };
  const ENG = "curate-english";
  let enGot = null, enBusy = false;
  const engBtn = el("button.btn.small", { type: "button", "aria-pressed": "false", title: "Show what every version means in English (translated on this machine)",
    onclick: () => setEnglish(!texts.classList.contains("english")) }, "English", el("kbd", {}, "T"));
  async function setEnglish(on) {
    texts.classList.toggle("english", on); engBtn.setAttribute("aria-pressed", String(on)); localStorage.setItem(ENG, on ? "1" : "0");
    if (!on || enBusy) return;
    const edited = editable && editor.value.trim() !== (x.text || "").trim() ? editor.value.trim() : null;
    if (enGot && (!edited || enGot.extraFor === edited)) return;
    enBusy = true;
    Object.values(EN).forEach((n) => { if (!n.textContent) n.replaceChildren(el("span.faint", {}, "Translating…")); });
    try {
      const got = await post("/api/translate", { id: x.segment_id, extra: edited });
      enGot = { ...got, extraFor: edited };
      for (const [f, n] of Object.entries(EN)) {
        const t = f === "text" && edited ? got.extra : got.by_field[f];
        n.replaceChildren(t ? el("span", {}, t) : el("span.faint", {}, "(no translation)"));
      }
      engBtn.title = `English by ${got.model}, on this machine. A machine translation: a guide to the meaning, not a second transcript.`;
    } catch (e) {
      Object.values(EN).forEach((n) => n.replaceChildren(LIVE_URL
        ? el("span.faint", {}, "English is translated on the live console: ", el("a", { href: `${LIVE_URL}/console/${location.hash}`, target: "_blank", rel: "noopener" }, "open this clip there"))
        : el("span.faint", {}, e.message)));
    } finally { enBusy = false; }
  }
  editor.addEventListener("input", () => {                // the editor's English is for the text before this edit
    if (EN.text && enGot) { EN.text.replaceChildren(el("span.faint", {}, "Edited: press T twice for the English of your edit.")); enGot = { ...enGot, extraFor: "\u0000" }; }
  });
  const textbar = el("div.textbar", {},
    editable ? el("label.langrow", {}, "Language", langSel) : el("span.faint", {}, LANG[x.language] || x.language),
    el("span.tbtns", {}, latinBtn, engBtn));
  const texts = el("div.texts", {},
    el("div", {}, el("label", {}, x.label_source === "supplied" ? "Transcript (supplied, verified against the audio)" : "Transcript (what the dataset keeps)"),
      editable ? [editor, edRom, en("text", x.text), langNote] : [el("div.t", { lang: x.language }, x.text || el("span.faint", {}, "(empty)")), rom(x.text), en("text", x.text)]),
    x.prisma_fixed_text != null && x.prisma_fixed_text !== x.text && el("div", {}, el("label", {}, `Prisma ${(x.prisma_model || "").replace("prisma-", "")} in the detected language: differences from the transcript marked`, use(x.prisma_fixed_text)),
      el("div.t", { lang: x.language }, diffWords(x.text, x.prisma_fixed_text)), rom(x.prisma_fixed_text), en("prisma_fixed_text", x.prisma_fixed_text)),
    x.prisma_auto_text && x.prisma_auto_text !== x.text && el("div", {}, el("label", {}, `Prisma ${(x.prisma_auto_model || "").replace("prisma-", "")} choosing the language itself: differences marked`, use(x.prisma_auto_text)),
      el("div.t", { lang: x.language }, diffWords(x.text, x.prisma_auto_text)), rom(x.prisma_auto_text), en("prisma_auto_text", x.prisma_auto_text)),
    x.mms_text && el("div", {}, el("label", {}, "MMS, an independent model, hearing the audio on its own", use(x.mms_text)), el("div.t.mut", { lang: x.language }, diffWords(x.text, x.mms_text)), rom(x.mms_text), en("mms_text", x.mms_text)),
    x.ic_text && x.ic_text !== x.text && el("div", {}, el("label", {}, "IndicConformer, a third independent model (AI4Bharat), hearing the audio on its own", use(x.ic_text)), el("div.t.mut", { lang: x.language }, diffWords(x.text, x.ic_text)), rom(x.ic_text), en("ic_text", x.ic_text)),
    x.supplied_text && x.label_source !== "supplied" && el("div", {}, el("label", {}, `Supplied transcript${x.supplied_source ? " from " + x.supplied_source : ""}: did not hold up (${(x.supplied_issues || []).map(reasonLabel).join(", ")})`),
      el("div.t", { lang: x.supplied_language || x.language }, diffWords(x.text, x.supplied_text)), rom(x.supplied_text), en("supplied_text", x.supplied_text)),
    x.language_check && el("div", {}, el("label", {}, `Read again in ${LANG[x.language_check.supplied] || x.language_check.supplied}, the transcript's stated language: audio score ${x.language_check.score_supplied} against ${x.language_check.score_detected}${x.language_check.switched ? ", so the language was switched" : ", not enough to switch"}`),
      el("div.t", { lang: x.language_check.supplied }, x.language_check.text_supplied_language || x.language_check.text_detected_language || ""),
      rom(x.language_check.text_supplied_language || x.language_check.text_detected_language),
      en("language_check", x.language_check.text_supplied_language || x.language_check.text_detected_language)));
  setLatin(localStorage.getItem(LATIN) === "1");
  if (localStorage.getItem(ENG) === "1") setEnglish(true);
  checkLang();

  const tierWord = { accept: "Accepted", review: "Needs a reviewer", reject: "Rejected" }[x.tier];
  const crumbs = el("div.crumbs", {}, review ? el("a", { href: "#/" }, "Overview") : el("a", { href: "#/segments" }, "Segments"), "/",
    el("span.id", {}, x.segment_id), el("span", {}, `${LANG[x.language] || x.language} · ${fmt.s(x.duration_s)} · speaker ${x.speaker_id ?? "?"}${x.lid_prior && x.lid_prior !== x.language ? ` (speaks ${LANG[x.lid_prior] || x.lid_prior} in the rest of the call)` : ""} · ${x.split || "not in a split"}`),
    at >= 0 && el("span", { style: { marginLeft: "auto" } }, `${at + 1} of ${fmt.n(order.length)}${review ? " in the queue" : ""}`));
  const head = el("div", {}, crumbs,
    el("div.verdict", {}, el("span.tier." + x.tier, {}, tierWord), el("p", {}, why(x.tier_reason))),
    (x.issues || []).filter((i) => i !== x.tier_reason).length ? el("p.faint", { style: { marginTop: "4px" } }, `Also noted: ${x.issues.filter((i) => i !== x.tier_reason).map(reasonLabel).join(", ")}`) : null);

  const nav = el("div.actions", {},
    play, verBtn,
    el("button.btn", { type: "button", onclick: () => go(-1), disabled: at <= 0, "aria-label": "Previous" }, icon(ICON.prev), el("kbd", {}, "K")),
    el("button.btn", { type: "button", onclick: () => go(1), disabled: at < 0 || at >= order.length - 1, "aria-label": "Next" }, icon(ICON.next), el("kbd", {}, "J")),
    el("span.legend", { style: { marginLeft: "auto" } }, el("span", {}, el("i", { style: { textDecoration: "underline wavy var(--review)", textUnderlineOffset: "4px" } }, "weakly supported")),
      el("span", {}, el("i", { style: { background: "var(--reject-soft)", color: "var(--reject)" } }, "not heard")), redacted && el("span", {}, el("i", { style: { background: "var(--redact)", color: "#fff" } }, "redacted"))));

  const reviewHead = review && el("div", {}, el("div.head", {}, el("h1", {}, "Review"), applyButton()),
    el("div.progress", {}, el("i", { style: { width: "0%" } })));
  if (review) {
    const qn = order.length, decided = all.filter((s) => s.decided).length;
    reviewHead.querySelector(".progress i").style.width = `${(decided / Math.max(1, decided + qn)) * 100}%`;
  }

  box.append(reviewHead || el("span"), head, stripBox, nav,
    el("div.cols", { style: { marginTop: "18px" } }, el("section", {}, textbar, texts, actions), el("section", {}, el("h3", {}, "The evidence"), signals(x))));

  const keys = (e) => {
    if (e.target.matches("textarea, input, select")) { if (e.key === "Escape") e.target.blur(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === " ") { e.preventDefault(); st.audio.paused ? st.audio.play() : st.audio.pause(); }
    else if (k === "a") decide("accept"); else if (k === "r") decide("reject"); else if (k === "u") decide(null);
    else if (k === "l") setLatin(!texts.classList.contains("latin"));
    else if (k === "t") setEnglish(!texts.classList.contains("english"));
    else if (k === "j") go(1); else if (k === "k") go(-1); else if (k === "e") { e.preventDefault(); editor.focus(); } else if (/^[1-9]$/.test(k) && alts[+k - 1]) { e.preventDefault(); editor.value = alts[+k - 1]; editor.dispatchEvent(new Event("input")); }
  };
  addEventListener("keydown", keys);
  return () => { removeEventListener("keydown", keys); st.destroy(); };
}

function applyButton() {
  const b = el("button.btn.primary", { type: "button", onclick: async () => {
    b.disabled = true; b.textContent = "Folding decisions into the dataset…";
    try {
      const r = await post("/api/apply", {});
      toast(r.downloaded ? `Downloaded decisions.json (${r.applied} decisions). Fold them in with: python -m curate.cli apply-review decisions.json`
        : `${r.applied} decisions applied; ${r.labels_kept ?? 0} reviewer labels now calibrate the next self-test.`);
      store.segs = null; refreshNav(); location.hash = "#/review"; dispatchEvent(new HashChangeEvent("hashchange"));
    } catch (e) { toast(e.message); b.disabled = false; b.textContent = "Apply decisions"; }
  } }, "Apply decisions");
  api("/api/decisions").then((d) => { const n = Object.keys(d).length; b.textContent = n ? (STATIC ? `Download ${n} decision${n > 1 ? "s" : ""}` : `Apply ${n} decision${n > 1 ? "s" : ""} to the dataset`) : "No decisions yet"; b.disabled = !n; });
  return b;
}

function reviewDone(box) {
  box.append(el("div.head", {}, el("h1", {}, "Review"), applyButton()),
    el("p.empty", {}, "The queue is empty: every segment that needed a person has a decision. Apply the decisions to fold them into the dataset; the next self-test uses them as calibration labels."));
}
