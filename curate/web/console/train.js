// Training evidence (did the curated data train a better model, and how) and the hand-off builder (send a selection of
// the dataset to any model). Data never goes through innerHTML.
import { el, sv, api, post, fmt, LANG, toast, media, STATIC, LIVE_URL } from "./app.js";
const openLive = () => { if (STATIC && LIVE_URL) window.open(`${LIVE_URL}/console/#/handoff`, "_blank", "noopener"); };

const L = (c) => LANG[c] || c;
const pts = (d) => Math.abs(d) < 0.0005 ? "0.0" : `${d > 0 ? "+" : "−"}${Math.abs(d * 100).toFixed(1)}`;
/** -1 better, +1 worse, 0 no difference: by whether the 95% interval of (a - b) excludes zero. */
const verdict = (c) => !c || !c.ci95 ? 0 : c.ci95[1] < 0 ? -1 : c.ci95[0] > 0 ? 1 : 0;
const VCLS = { "-1": "good", 0: "flat", 1: "bad" };

function seg(options, value, onpick, label) {
  const g = el("div.seg", { role: "group", "aria-label": label });
  const draw = () => g.replaceChildren(...options.map(([v, t]) => el("button", {
    type: "button", "aria-pressed": String(v === value), onclick: () => { value = v; draw(); onpick(v); } }, t)));
  draw();
  return g;
}

/** Word-level difference of hyp against ref: hyp's words that are not in their longest common run are marked. */
function wordDiff(ref, hyp) {
  const a = ref.split(/\s+/).filter(Boolean), b = hyp.split(/\s+/).filter(Boolean);
  const n = a.length, m = b.length, t = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) t[i][j] = a[i] === b[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j], t[i][j + 1]);
  const out = []; let i = 0, j = 0, missed = 0;
  while (j < m) {
    if (i < n && a[i] === b[j]) { out.push(el("span", {}, b[j] + " ")); i++; j++; }
    else if (i < n && t[i + 1][j] >= t[i][j + 1]) { i++; missed++; }
    else { out.push(el("span.wrong", {}, b[j]), " "); j++; }
  }
  missed += n - i;
  return { nodes: out, missed };
}

// ── training evidence ────────────────────────────────────────────────────────────────────────────────────────────
export async function training(p, box) {
  const res = await api("/api/training");
  box.append(el("div.head", {}, el("div", {},
    el("h1", {}, "Does curation train a better model?"),
    el("p.mut", { style: { marginTop: "6px" } }, "MMS fine-tuned on this dataset, then scored on a whole conversation it never heard and on known-answer clips. Lower character error rate (CER) is better. A difference counts only when its 95% interval excludes zero."))));
  const runs = res.filter((r) => r.file.endsWith("/results.json"));
  if (!runs.length) {
    box.append(el("p.empty", {}, "No training experiment has run on this dataset. Run ", el("code", {}, "curate train"), "."));
    return;
  }
  const wins = runs.filter((r) => verdict(r.compare?.["heldout:curated-base"]) < 0 || verdict(r.compare?.["gold:curated-base"]) < 0);
  const vsRandom = runs.filter((r) => verdict(r.compare?.["heldout:curated-random"]) < 0 && verdict(r.compare?.["gold:curated-random"]) <= 0);
  box.append(el("p.lede", {}, "Trained on the curated data, our own model makes fewer errors than MMS as released in ",
    el("b", {}, `${wins.length} of ${runs.length} languages`), "."),
  el("p.mut", {}, `Against a random selection of the same minutes, curated wins outright in ${vsRandom.length} of ${runs.length}: at this size, how much audio matters more than which. Both results are below, with every interval.`));

  // 1. before → after, per language
  box.append(el("h2", {}, "Before and after training"),
    el("div.panel", {}, el("div.dumbbells", {}, dumbbell(runs, "heldout", "Held-out conversation (real call, labels from the pipeline)"),
      dumbbell(runs, "gold", "Known-answer clips (true text known)")),
    el("div.legend", { style: { marginTop: "10px" } }, el("span", {}, el("i.dot.base"), "MMS as released"),
      el("span", {}, el("i.dot.good"), "trained on curated data, better"), el("span", {}, el("i.dot.bad"), "worse"),
      el("span", {}, el("i.dot.flat"), "no significant change"))));

  // 2. what changed inside the errors
  const ev = runs.filter((r) => r.evidence?.heldout);
  if (ev.length) {
    box.append(el("h2", {}, "Where the improvement comes from"),
      el("p.mut", {}, "Errors per 100 characters of the held-out conversation, by kind: characters the model missed, wrote wrong, or added."),
      el("div.panel", {}, errorBars(ev)),
      el("h2", {}, "Clip by clip"),
      el("p.mut", {}, "Every test clip, compared before and after training: did its error go down, stay the same, or go up?"),
      el("div.panel", {}, clipBars(ev)));
    box.append(el("h2", {}, "Listen"), listen(ev.map((r) => r.lang)));
  }

  // 3. the fair tests
  box.append(el("h2", {}, "Is it the curation, or just more audio?"),
    el("p.mut", {}, "The same steps, seed and settings, trained on different selections of the same recordings. Each cell is curated minus the other, in CER points: below zero means curated is better."),
    el("div.panel.scroll", {}, fairTable(runs)));

  // 4. the raw tables
  const det = el("details.raw", {}, el("summary", {}, `Every run (${res.length}) with its numbers`));
  for (const r of res) det.append(runTable(r));
  box.append(det);
}

function dumbbell(runs, ev, title) {
  const rows = runs.filter((r) => r.cer?.base?.[ev] != null && r.cer?.curated?.[ev] != null);
  const W = 460, rowH = 34, top = 46, left = 92, right = 64;
  const H = top + rows.length * rowH + 8;
  const max = Math.max(...rows.flatMap((r) => [r.cer.base[ev], r.cer.curated[ev]])) * 1.08;
  const x = (v) => left + (v / max) * (W - left - right);
  const g = sv("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": title });
  g.append(sv("text", { x: 0, y: 14, class: "t" }, title));
  for (const t of [0, 0.1, 0.2, 0.3, 0.4].filter((t) => t <= max)) {
    g.append(sv("line", { x1: x(t), x2: x(t), y1: top - 6, y2: H - 4, class: "grid" }),
      sv("text", { x: x(t), y: top - 10, class: "ax", "text-anchor": "middle" }, `${Math.round(t * 100)}%`));
  }
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2, b = r.cer.base[ev], c = r.cer.curated[ev];
    const v = VCLS[verdict(r.compare?.[`${ev}:curated-base`])];
    g.append(sv("text", { x: 0, y: y + 4, class: "lab" }, L(r.lang)),
      sv("line", { x1: x(b), x2: x(c), y1: y, y2: y, class: `stem ${v}` }),
      sv("circle", { cx: x(b), cy: y, r: 5, class: "dot base" }),
      sv("circle", { cx: x(c), cy: y, r: 5.5, class: `dot ${v}` }),
      sv("text", { x: W - right + 8, y: y + 4, class: `val ${v}` }, `${pts(c - b)} pts`));
    const tip = sv("title", {}, `${L(r.lang)}: ${fmt.pct(b)} → ${fmt.pct(c)}`);
    g.lastChild.append(tip);
  });
  return g;
}

function errorBars(runs) {
  const wrap = el("div.ebars");
  const max = Math.max(...runs.flatMap((r) => ["ops_base", "ops_trained"].map((k) => {
    const o = r.evidence.heldout[k]; return (o.sub + o.del + o.ins) / Math.max(o.chars, 1); })));
  for (const r of runs) {
    const e = r.evidence.heldout;
    const bar = (o, name) => {
      const per = (n) => (100 * n) / Math.max(o.chars, 1), tot = per(o.sub + o.del + o.ins);
      return el("div.erow", {}, el("span.who", {}, name),
        el("div.track", {}, el("div.fill", { style: { width: `${(tot / (max * 100)) * 100}%` } },
          el("i.del", { style: { flex: o.del }, title: `missed ${per(o.del).toFixed(1)}` }),
          el("i.sub", { style: { flex: o.sub }, title: `wrong ${per(o.sub).toFixed(1)}` }),
          el("i.ins", { style: { flex: o.ins }, title: `added ${per(o.ins).toFixed(1)}` }))),
        el("span.num", {}, tot.toFixed(1)));
    };
    const b = e.ops_base, t = e.ops_trained;
    const d = (k) => ((100 * (t[k] - b[k])) / Math.max(b.chars, 1));
    const biggest = ["del", "sub", "ins"].sort((x, y) => d(x) - d(y))[0];
    const name = { del: "missed", sub: "wrong", ins: "added" };
    wrap.append(el("div.egroup", {}, el("div.elang", {}, el("b", {}, L(r.lang)),
      el("span.faint", {}, ` ${name[biggest]} characters ${pts(d(biggest) / 100)} per 100`)),
    bar(b, "before"), bar(t, "after")));
  }
  wrap.append(el("div.legend", {}, el("span", {}, el("i.sw.del"), "missed"), el("span", {}, el("i.sw.sub"), "wrong"),
    el("span", {}, el("i.sw.ins"), "added")));
  return wrap;
}

function clipBars(runs) {
  const wrap = el("div.cbars");
  for (const r of runs) for (const ev of ["heldout", "gold"]) {
    const s = r.evidence[ev]; if (!s) continue;
    const pc = (n) => `${(100 * n) / s.n}%`;
    wrap.append(el("div.crow", {}, el("span.who", {}, `${L(r.lang)} `, el("span.faint", {}, ev === "gold" ? "known-answer" : "held-out")),
      el("div.bar.tall", { role: "img", "aria-label": `${s.better} better, ${s.same} same, ${s.worse} worse of ${s.n}` },
        el("i.a", { style: { width: pc(s.better) } }), el("i.same", { style: { width: pc(s.same) } }), el("i.x", { style: { width: pc(s.worse) } })),
      el("span.num", {}, el("b.good", {}, s.better), " better, ", s.same, " same, ", el("b.bad", {}, s.worse), " worse")));
  }
  return wrap;
}

function listen(langs, bundle = null, evs = [["heldout", "Held-out call"], ["gold", "Known-answer"]]) {
  const st = { lang: langs[0], ev: evs[0][0], kind: "better" };
  const list = el("div.examples");
  const load = async () => {
    list.replaceChildren(el("div.skel"));
    const q = new URLSearchParams({ lang: st.lang, eval: st.ev, kind: st.kind, n: 8 });
    if (bundle) q.set("bundle", bundle);
    let xs;
    try { xs = await api(`/api/training/examples?${q}`); }
    catch (e) { list.replaceChildren(el("p.empty", {}, e.message)); return; }   // a data-free snapshot has no clips
    if (!xs.length) { list.replaceChildren(el("p.empty", {}, st.kind === "better" ? "No clip improved here." : "No clip got worse here.")); return; }
    list.replaceChildren(...xs.map((x) => example(x, st.lang, bundle)));
  };
  const bar = el("div.filters.flat", {},
    seg(langs.map((l) => [l, L(l)]), st.lang, (v) => { st.lang = v; load(); }, "Language"),
    seg(evs, st.ev, (v) => { st.ev = v; load(); }, "Test set"),
    seg([["better", "Most improved"], ["worse", "Got worse"]], st.kind, (v) => { st.kind = v; load(); }, "Direction"));
  load();
  return el("div", {}, el("p.mut", {}, "The clips training changed most. Words in the model's output that are not in the label are marked."), bar, list);
}

function example(x, lang, bundle) {
  const q = new URLSearchParams({ lang, id: x.id }); if (bundle) q.set("bundle", bundle);
  const b = wordDiff(x.label, x.base), t = wordDiff(x.label, x.trained);
  const d = x.cer_trained - x.cer_base;
  return el("article.ex", {},
    el("div.exhead", {}, el("span.id", {}, x.id),
      el("span", { class: `delta ${d < 0 ? "good" : "bad"}` }, `CER ${fmt.pct(x.cer_base, 0)} → ${fmt.pct(x.cer_trained, 0)}`),
      el("audio", { controls: true, preload: "none", src: media(`/api/training/audio?${q}`), "aria-label": `Audio of ${x.id}` })),
    el("dl.lines", {},
      el("dt", {}, "Label"), el("dd.indic", {}, x.label),
      el("dt", {}, "MMS as released"), el("dd.indic", {}, b.nodes),
      el("dt", {}, "Trained on curated"), el("dd.indic", {}, t.nodes)));
}

function fairTable(runs) {
  const cols = [["base", "vs untrained"], ["random", "vs random, same minutes"], ["all", "vs every tier"], ["curated_before_ear", "vs before the third ear"]];
  const cell = (r, k) => el("td", {}, ...["heldout", "gold"].map((ev) => {
    const c = r.compare?.[`${ev}:curated-${k}`];
    if (!c) return null;
    const v = verdict(c);
    return el("div", { class: `fair ${VCLS[v]}`, title: `95% interval ${pts(c.ci95[0])} to ${pts(c.ci95[1])}` },
      el("span.faint", {}, ev === "gold" ? "known " : "held-out "), el("b", {}, pts(c.diff)),
      el("span.ci", {}, ` [${pts(c.ci95[0])}, ${pts(c.ci95[1])}]`));
  }));
  return el("table.fairt", {}, el("thead", {}, el("tr", {}, el("th", {}, "Language"), ...cols.map(([, t]) => el("th", {}, t)))),
    el("tbody", {}, runs.map((r) => el("tr", {}, el("td", {}, el("b", {}, L(r.lang)), el("div.faint", {}, `${r.sizes?.curated?.minutes ?? "–"} min curated`)),
      ...cols.map(([k]) => cell(r, k))))));
}

const COND = { base: "MMS as released", curated: "Curated selection", curated_before_ear: "Curated, before the third ear",
  random: "Random selection, same minutes", all: "Everything", noisy_all: "Everything, 30% labels corrupted",
  noisy_no_reject: "Corrupted, rejects dropped", noisy_accept: "Corrupted, accepted only", clean_all: "Everything, clean labels" };
function runTable(r) {
  const conds = Object.keys(r.cer);
  const sig = Object.entries(r.compare || {}).filter(([, v]) => verdict(v) !== 0);
  return el("section.run", {},
    el("h3", {}, `${L(r.lang)}, ${r.mode === "top4" ? "top 4 layers" : "adapters"}${r.noise ? `, ${Math.round(r.noise * 100)}% label noise` : ""}`),
    el("p.mut", {}, `Held out: ${r.heldout_file} (${r.eval_sizes?.heldout} segments); gold: ${r.eval_sizes?.gold} clips; ${r.steps} steps, seed ${r.seed}. File ${r.file}.`),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Trained on"), el("th.r", {}, "Held-out CER"), el("th.r", {}, "Gold CER"), el("th.r", {}, "Training data"))),
      el("tbody", {}, conds.map((c) => el("tr", {}, el("td", {}, COND[c] || c), el("td.r", {}, fmt.pct(r.cer[c].heldout, 2)),
        el("td.r", {}, fmt.pct(r.cer[c].gold, 2)), el("td.r.faint", {}, r.sizes?.[c] ? `${r.sizes[c].minutes} min` : ""))))),
    el("p", { style: { marginTop: "10px" } }, sig.length ? `Significant: ${sig.map(([k, v]) => `${k.replace(":", " ")} ${pts(v.diff)} points`).join("; ")}.`
      : "No difference here is significant."));
}

// ── hand-off: choose data, choose a model, get a bundle ─────────────────────────────────────────────────────────────
export async function handoff(p, box) {
  const o = await api("/api/handoff");
  const spec = { langs: o.languages.filter((l) => l.accept.n >= 150).map((l) => l.lang), tiers: "accept", third_ear: true,
    min_p_good: 0, tts_only: false, max_minutes: 0 };
  const st = { target: "mms", model: "", epochs: "", lr: "", name: "" };
  box.append(el("div.head", {}, el("div", {}, el("h1", {}, "Train a model on this data"),
    el("p.mut", { style: { marginTop: "6px" } }, "Pick the data, pick the model, and get one folder that any trainer reads: audio, splits, manifests in every common layout, and a ready training script."))));

  const summary = el("aside.sumcard", { "aria-live": "polite" });
  const left = el("div.steps");
  box.append(el("div.handoff", {}, left, summary));

  // step 1: data
  const langRows = el("tbody");
  const maxMin = Math.max(...o.languages.map((l) => l.accept.min + l.third_ear.min + l.review.min), 1);
  const drawLangs = () => langRows.replaceChildren(...o.languages.map((l) => {
    const on = spec.langs.includes(l.lang);
    const w = (m) => `${(m / maxMin) * 100}%`;
    return el("tr", { class: on ? "on" : "" },
      el("td", {}, el("label.check", {}, el("input", { type: "checkbox", checked: on, onchange: (e) => {
        spec.langs = e.target.checked ? [...spec.langs, l.lang] : spec.langs.filter((x) => x !== l.lang);
        e.target.closest("tr").classList.toggle("on", e.target.checked); refresh(); } }), L(l.lang))),
      el("td.barcell", {}, el("div.bar", {}, el("i.a", { style: { width: w(l.accept.min) } }),
        el("i.ear", { style: { width: w(spec.third_ear ? l.third_ear.min : 0) } }),
        el("i.v", { style: { width: w(spec.tiers === "accept+review" ? l.review.min : 0) } }))),
      el("td.r.num", {}, `${Math.round(l.accept.min + (spec.third_ear ? l.third_ear.min : 0) + (spec.tiers === "accept+review" ? l.review.min : 0))} min`),
      el("td.r.faint", {}, `${l.speakers} speakers`));
  }));
  drawLangs();
  const pslider = el("input", { type: "range", min: 0, max: 0.95, step: 0.05, value: 0, "aria-label": "Minimum probability the label is right" });
  const pval = el("span.num", {}, "any");
  pslider.addEventListener("input", () => { spec.min_p_good = Number(pslider.value); pval.textContent = spec.min_p_good ? `≥ ${spec.min_p_good.toFixed(2)}` : "any"; refresh(); });
  const cap = el("input.field", { type: "number", min: 0, step: 5, placeholder: "no cap", style: { width: "110px" },
    oninput: (e) => { spec.max_minutes = Number(e.target.value) || 0; refresh(); }, "aria-label": "Cap training minutes per language" });
  left.append(step(1, "The data", "Which languages, and how sure the labels must be.",
    el("table.langs", {}, el("thead", {}, el("tr", {}, el("th", {}, "Language"), el("th", {}, el("span.key", {}, el("i.a"), "accepted ", el("i.ear"), "third ear ", el("i.v"), "review")), el("th.r", {}, "Minutes"), el("th.r", {}, ""))), langRows),
    el("div.opts", {},
      el("div.opt", {}, el("span.olab", {}, "Labels"), seg([["accept", "Accepted"], ["accept+review", "Accepted + review"]], spec.tiers,
        (v) => { spec.tiers = v; drawLangs(); refresh(); }, "Labels")),
      el("label.check", {}, el("input", { type: "checkbox", checked: true, onchange: (e) => { spec.third_ear = e.target.checked; drawLangs(); refresh(); } }),
        "Include segments the third ear promoted"),
      el("label.check", {}, el("input", { type: "checkbox", onchange: (e) => { spec.tts_only = e.target.checked; refresh(); } }),
        "Clean enough for speech generation only"),
      el("div.opt", {}, el("span.olab", {}, "P(label right)"), pslider, pval),
      el("div.opt", {}, el("span.olab", {}, "Training minutes per language"), cap))));

  // step 2: model
  const cards = el("div.targets", { role: "radiogroup", "aria-label": "Model" });
  const params = el("div.params");
  const drawTargets = () => {
    cards.replaceChildren(...o.targets.map((t) => el("button", { type: "button", role: "radio", "aria-checked": String(st.target === t.id),
      class: `target${st.target === t.id ? " on" : ""}`, onclick: () => { st.target = t.id; st.model = ""; drawTargets(); } },
    el("div.tname", {}, t.name, t.here ? el("span.here", {}, "runs here") : null), el("div.tfam", {}, t.family),
    el("p", {}, t.what), el("p.tver", {}, t.verified))));
    const t = o.targets.find((x) => x.id === st.target);
    const fields = [];
    if (["hf-ctc", "whisper"].includes(t.id)) {
      const sugg = t.id === "whisper" ? ["openai/whisper-small", "openai/whisper-medium", "openai/whisper-large-v3", "openai/whisper-large-v3-turbo"]
        : ["facebook/wav2vec2-xls-r-300m", "facebook/wav2vec2-xls-r-1b", "ai4bharat/indicwav2vec-hindi", "facebook/mms-300m"];
      fields.push(el("label.f", {}, "Model on Hugging Face", el("input.field", { list: "msugg", value: st.model || t.model, oninput: (e) => { st.model = e.target.value; } }),
        el("datalist", { id: "msugg" }, sugg.map((s) => el("option", { value: s })))));
    }
    if (t.script) {
      fields.push(el("label.f", {}, "Epochs", el("input.field", { type: "number", min: 1, step: 1, placeholder: t.id === "mms" ? "4" : "10", value: st.epochs, oninput: (e) => { st.epochs = e.target.value; } })),
        el("label.f", {}, "Learning rate", el("input.field", { placeholder: t.id === "mms" ? "0.001" : t.id === "whisper" ? "0.00003" : "0.0001", value: st.lr, oninput: (e) => { st.lr = e.target.value; } })));
    }
    params.replaceChildren(...fields);
  };
  drawTargets();
  left.append(step(2, "The model", "Every bundle holds all the layouts below; the choice sets the training script and its defaults.", cards, params));

  // step 3: build
  const out = el("div.built");
  const nameIn = el("input.field", { placeholder: "name, e.g. kn-hi-mms-v1", style: { width: "260px" }, oninput: (e) => { st.name = e.target.value; }, "aria-label": "Bundle name" });
  const go = el("button.btn.primary", { type: "button", onclick: async () => {
    go.disabled = true;
    try {
      const b = await post("/api/handoff/build", { spec, target: st.target, name: st.name,
        params: { model: st.model || undefined, epochs: st.epochs || undefined, lr: st.lr || undefined } });
      toast(`Built ${b.name}`); showBundle(out, b); drawBundles();
    } catch (e) { openLive(); toast(e.message); } finally { go.disabled = false; }
  } }, "Build the bundle");
  left.append(step(3, "The bundle", "Written inside this run's folder. The audio is linked, not copied, so it costs no disk.",
    el("div.actions", {}, nameIn, go), out));

  // past bundles
  const past = el("div.past");
  const drawBundles = async () => {
    const bs = (await api("/api/handoff")).bundles;
    past.replaceChildren(...(bs.length ? [el("div.scroll", {}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Bundle"), el("th", {}, "For"), el("th", {}, "Languages"), el("th.r", {}, "Hours"), el("th", {}, "Trained here"), el("th", {}, "Built"))),
      el("tbody", {}, bs.map((b) => el("tr.link", { tabindex: 0, onclick: async () => showBundle(out, await api(`/api/handoff/bundle?name=${encodeURIComponent(b.name)}`)),
        onkeydown: async (e) => { if (e.key === "Enter") showBundle(out, await api(`/api/handoff/bundle?name=${encodeURIComponent(b.name)}`)); } },
      el("td", {}, el("b", {}, b.name)), el("td", {}, o.targets.find((t) => t.id === b.target)?.name || b.target), el("td", {}, b.langs.map(L).join(", ")),
      el("td.r.num", {}, b.hours.toFixed(2)), el("td", {}, b.trained.length ? b.trained.map((x) => `${L(x.lang)} ${fmt.pct(x.cer.test.base)} → ${fmt.pct(x.cer.test.trained)}`).join("; ") : el("span.faint", {}, "–")),
      el("td.faint", {}, b.built))))))] : [el("p.empty", {}, "No bundle yet.")]));
  };
  drawBundles();
  box.append(el("h2", {}, "Bundles"), past);

  // live summary
  let timer = null, seq = 0;
  async function refresh() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const my = ++seq;
      if (!spec.langs.length) { summary.replaceChildren(el("p.empty", {}, "Choose at least one language.")); go.disabled = true; return; }
      const s = await post("/api/handoff/preview", { spec }).catch((e) => ({ error: e.message }));
      if (my !== seq) return;
      if (s.error) { summary.replaceChildren(el("p.err", {}, s.error)); return; }
      go.disabled = !s.segments;
      summary.replaceChildren(...sumCard(s));
    }, 120);
  }
  refresh();
}

function step(n, title, sub, ...kids) {
  return el("section.step", {}, el("div.stephead", {}, el("span.stepn", {}, n), el("div", {}, el("h2", {}, title), el("p.mut", {}, sub))), ...kids);
}

function sumCard(s) {
  const tot = { train: 0, validation: 0, test: 0 };
  for (const l of s.languages) for (const k of Object.keys(tot)) tot[k] += l[k].min;
  const all = tot.train + tot.validation + tot.test || 1;
  return [
    el("div.big", {}, el("b", {}, fmt.h(s.hours)), el("span", {}, `${fmt.n(s.segments)} segments in ${s.languages.length} language${s.languages.length === 1 ? "" : "s"}`)),
    el("div.bar.tall.splits", { role: "img", "aria-label": `train ${Math.round(tot.train)} min, validation ${Math.round(tot.validation)}, test ${Math.round(tot.test)}` },
      el("i.tr", { style: { width: `${(100 * tot.train) / all}%` } }), el("i.va", { style: { width: `${(100 * tot.validation) / all}%` } }), el("i.te", { style: { width: `${(100 * tot.test) / all}%` } })),
    el("div.legend", {}, el("span", {}, el("i.sw.tr"), `train ${Math.round(tot.train)} min`), el("span", {}, el("i.sw.va"), `validation ${Math.round(tot.validation)}`), el("span", {}, el("i.sw.te"), `test ${Math.round(tot.test)}`)),
    el("table.mini", {}, el("thead", {}, el("tr", {}, el("th", {}, "minutes"), el("th.r", {}, "train"), el("th.r", {}, "valid."), el("th.r", {}, "test"))),
      el("tbody", {}, s.languages.map((l) => el("tr", {}, el("td", {}, L(l.lang)),
      el("td.r.num", {}, `${l.train.min}`), el("td.r.num", {}, `${l.validation.min}`), el("td.r.num", {}, `${l.test.min}`))))),
    el("dl.facts", {},
      el("dt", {}, "Labels off"), el("dd", {},
        s.measured ? el("div", {}, el("b", {}, fmt.pct(s.measured.accept_off)), el("span.faint.small", {}, ` measured on ${s.measured.n} accepted known-answer clips`)) : null,
        el("div", {}, el("b", {}, s.expected_wrong == null ? "–" : fmt.pct(s.expected_wrong)), el("span.faint.small", {}, " estimated for this selection")),
        el("div.faint.small", {}, "Off means more than 10% of characters wrong. The estimate applies the self-test's calibration to real calls it was not fitted on: treat it as rough.")),
      el("dt", {}, "Tiers"), el("dd", {}, Object.entries(s.tiers).map(([k, v]) => `${k.replace("_", " ")} ${v}`).join(", "))),
    s.notes.length ? el("ul.notes", {}, s.notes.map((n) => el("li", {}, n))) : null,
  ];
}

function showBundle(out, b) {
  const t = b.target;
  const cmd = { mms: "python train_ctc.py", "hf-ctc": "python train_ctc.py", whisper: "python train_whisper.py",
    nemo: "NEMO=/path/to/NeMo NEMO_MODEL=/path/to/model.nemo bash train_nemo.sh",
    espnet: "cp -r kaldi/* <espnet>/egs2/<recipe>/asr1/data/", "hf-datasets": 'load_dataset("audiofolder", data_dir="audio")' }[t];
  const copy = (txt) => navigator.clipboard?.writeText(txt).then(() => toast("Copied"), () => toast("Copy failed"));
  const log = el("pre.log", { hidden: true });
  const res = el("div.results");
  const trainBtn = t === "mms" ? el("button.btn.primary", { type: "button", onclick: async () => {
    trainBtn.disabled = true; log.hidden = false; log.textContent = "starting…";
    try {
      const { job } = await post("/api/handoff/train", { name: b.name });
      for (;;) {
        await new Promise((r) => setTimeout(r, 1500));
        const j = await api(`/job?id=${job}`);
        log.textContent = j.log.join("\n") || "loading the model…"; log.scrollTop = log.scrollHeight;
        if (j.status !== "running") {
          if (j.status === "done") { toast("Training finished"); showBundle(out, await api(`/api/handoff/bundle?name=${encodeURIComponent(b.name)}`)); }
          else toast("Training failed; see the log");
          break;
        }
      }
    } catch (e) { openLive(); toast(e.message); } finally { trainBtn.disabled = false; }
  } }, b.trained?.length ? "Train here again" : "Train here") : null;
  if (b.trained?.length) {
    res.append(el("h3", {}, "Trained here"), el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Language"), el("th.r", {}, "Training min"),
      el("th.r", {}, "Test CER before → after"), el("th.r", {}, "Known-answer before → after"), el("th", {}, "Verdict"))),
    el("tbody", {}, b.trained.map((x) => { const v = verdict(x.compare?.test); return el("tr", {}, el("td", {}, L(x.lang)), el("td.r.num", {}, x.train_minutes),
      el("td.r.num", {}, `${fmt.pct(x.cer.test.base)} → ${fmt.pct(x.cer.test.trained)}`),
      el("td.r.num", {}, x.cer.gold ? `${fmt.pct(x.cer.gold.base)} → ${fmt.pct(x.cer.gold.trained)}` : "–"),
      el("td", {}, el("span", { class: `fair ${VCLS[v]}` }, v < 0 ? "better" : v > 0 ? "worse" : "no significant change"))); }))),
    listen(b.trained.map((x) => x.lang), b.name, [["test", "Bundle test split"], ["gold", "Known-answer"]]));
  }
  out.replaceChildren(el("div.panel.bundle", {},
    el("div.bhead", {}, el("div", {}, el("h3", {}, b.name), el("p.id", {}, b.path)),
      el("button.btn", { type: "button", onclick: () => copy(b.path) }, "Copy path")),
    el("div.cmd", {}, el("code", {}, `cd "${b.path}"`), el("code", {}, cmd),
      el("button.btn", { type: "button", onclick: () => copy(`cd "${b.path}"\n${cmd}`) }, "Copy commands"), trainBtn),
    t === "mms" ? el("p.faint.small", {}, "Train here fits each language's MMS adapter on this machine's GPU, then scores it on the bundle's test split and the known-answer clips against MMS as released.") : null,
    log, res,
    el("details", {}, el("summary", {}, `Files (${b.files.length})`), el("table.mini", {}, el("tbody", {}, b.files.map((f) => el("tr", {}, el("td.id", {}, f.path),
      el("td.r.faint", {}, f.count ? `${fmt.n(f.count)} files, ${(f.bytes / 2 ** 20).toFixed(0)} MB` : f.bytes > 2 ** 20 ? `${(f.bytes / 2 ** 20).toFixed(1)} MB` : `${Math.max(1, Math.round(f.bytes / 1024))} KB`)))))),
    el("details", {}, el("summary", {}, "README"), el("pre.readme", {}, b.readme))));
  out.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
