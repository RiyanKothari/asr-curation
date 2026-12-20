// Indian scripts without a model: read any of them in Latin letters, or move a text from one Brahmic script to another.
// The nine Brahmic blocks share one layout (Unicode copied ISCII), so a letter's place in its block says what it is.

export const SCRIPTS = { devanagari: 0x0900, bengali: 0x0980, gurmukhi: 0x0A00, gujarati: 0x0A80, oriya: 0x0B00,
  tamil: 0x0B80, telugu: 0x0C00, kannada: 0x0C80, malayalam: 0x0D00 };
export const LANG_SCRIPT = { hi: "devanagari", mr: "devanagari", bn: "bengali", as: "bengali", pa: "gurmukhi", gu: "gujarati",
  or: "oriya", ta: "tamil", te: "telugu", kn: "kannada", ml: "malayalam", ur: "arabic", en: "latin" };
const UNI = { devanagari: "Devanagari", bengali: "Bengali", gurmukhi: "Gurmukhi", gujarati: "Gujarati", oriya: "Oriya",
  tamil: "Tamil", telugu: "Telugu", kannada: "Kannada", malayalam: "Malayalam" };
export const SCRIPT_NAME = { devanagari: "Devanagari", bengali: "Bengali", gurmukhi: "Gurmukhi", gujarati: "Gujarati",
  oriya: "Odia", tamil: "Tamil", telugu: "Telugu", kannada: "Kannada", malayalam: "Malayalam", arabic: "Urdu (Arabic)", latin: "Latin" };

function scriptOf(cp) {
  for (const [s, b] of Object.entries(SCRIPTS)) if (cp >= b && cp < b + 0x80) return s;
  if (cp >= 0x0600 && cp <= 0x06FF) return "arabic";
  if ((cp >= 0x41 && cp <= 0x5A) || (cp >= 0x61 && cp <= 0x7A)) return "latin";
  return null;
}
/** The script most of the letters are in, or null for a text with none. */
export function mainScript(text) {
  const n = {};
  for (const ch of text || "") { const s = scriptOf(ch.codePointAt(0)); if (s) n[s] = (n[s] || 0) + 1; }
  return Object.entries(n).sort((a, b) => b[1] - a[1])[0]?.[0] || null;
}

// offsets in the block → Latin. "ch/chh/sh" rather than ISO's "c/ch/ś": these are read by people, not parsed.
const VOWEL = { 0x05: "a", 0x06: "ā", 0x07: "i", 0x08: "ī", 0x09: "u", 0x0A: "ū", 0x0B: "ṛ", 0x0C: "ḷ", 0x0D: "e", 0x0E: "e",
  0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au", 0x60: "ṝ", 0x61: "ḹ" };
const SIGN = { 0x3E: "ā", 0x3F: "i", 0x40: "ī", 0x41: "u", 0x42: "ū", 0x43: "ṛ", 0x44: "ṝ", 0x45: "e", 0x46: "e", 0x47: "e",
  0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o", 0x4C: "au", 0x62: "ḷ", 0x63: "ḹ" };
const CONS = { 0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "ṅ", 0x1A: "ch", 0x1B: "chh", 0x1C: "j", 0x1D: "jh", 0x1E: "ñ",
  0x1F: "ṭ", 0x20: "ṭh", 0x21: "ḍ", 0x22: "ḍh", 0x23: "ṇ", 0x24: "t", 0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n",
  0x2A: "p", 0x2B: "ph", 0x2C: "b", 0x2D: "bh", 0x2E: "m", 0x2F: "y", 0x30: "r", 0x31: "r", 0x32: "l", 0x33: "ḷ", 0x34: "zh",
  0x35: "v", 0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h", 0x58: "q", 0x59: "x", 0x5A: "ġ", 0x5B: "z", 0x5C: "ṛ", 0x5D: "ṛh",
  0x5E: "f", 0x5F: "y" };
const NUKTA = { k: "q", kh: "x", g: "ġ", j: "z", "ḍ": "ṛ", "ḍh": "ṛh", ph: "f", y: "y", s: "sh", l: "ḷ" };   // Gurmukhi sha and lla are sa and la + nukta
const NASAL = new Set([0x01, 0x02, 0x70]);              // candrabindu, anusvara, Gurmukhi tippi
const DROP_FINAL_A = new Set(["devanagari", "gurmukhi", "gujarati", "bengali"]);   // Hindi-like words end in a consonant
const ML_CHILLU = { 0x7A: "ṇ", 0x7B: "n", 0x7C: "r", 0x7D: "l", 0x7E: "ḷ", 0x7F: "k" };

/** Any mix of Brahmic scripts in Latin letters (other characters kept as they are). */
export function romanise(text) {
  let out = "", word = [], wordScript = null;
  const flush = () => {
    if (!word.length) return;
    // a word's last inherent "a" is not said in Hindi, Punjabi, Gujarati or Bengali (dekha, not dekhaa; mujh, not mujha)
    const aks = word.filter((p) => p.kind === "c" || p.kind === "v").length;
    if (DROP_FINAL_A.has(wordScript) && aks > 1) for (let i = word.length - 1; i >= 0; i--) {
      if (word[i].kind === "c" && word[i].a) { word[i].a = false; break; }
      if (word[i].kind !== "n") break;
    }
    out += word.map((p) => p.kind === "c" ? p.t + (p.a ? "a" : "") : p.t).join("");
    word = []; wordScript = null;
  };
  let geminate = false;
  const chars = [...(text || "")];
  for (let i = 0; i < chars.length; i++) {
    const cp = chars[i].codePointAt(0), s = scriptOf(cp);
    if (!s || s === "latin" || s === "arabic") {
      if (cp === 0x0964) { flush(); out += "."; continue; }
      if (cp === 0x0965) { flush(); out += ".."; continue; }
      if (cp === 0x200C || cp === 0x200D) continue;
      flush(); out += chars[i]; continue;
    }
    const o = cp - SCRIPTS[s];
    wordScript = wordScript || s;
    const last = word[word.length - 1];
    if (o >= 0x66 && o <= 0x6F) { flush(); out += String(o - 0x66); continue; }
    if (s === "malayalam" && ML_CHILLU[o]) { word.push({ kind: "c", t: ML_CHILLU[o], a: false }); continue; }
    if (s === "bengali" && o === 0x4E) { word.push({ kind: "c", t: "t", a: false }); continue; }          // khanda ta
    if (s === "gurmukhi" && o === 0x71) { geminate = true; continue; }                                       // addak
    if (s === "gurmukhi" && (o === 0x72 || o === 0x73)) { word.push({ kind: "v", t: "" }); continue; }      // vowel bearers
    if (CONS[o] != null) {
      const t = CONS[o];
      word.push({ kind: "c", t: (geminate ? t[0] : "") + t, a: true }); geminate = false; continue;
    }
    if (o === 0x3C && last?.kind === "c") { last.t = NUKTA[last.t] || last.t; continue; }
    if (o === 0x4D && last?.kind === "c") { last.a = false; continue; }                                       // virama
    if (SIGN[o] && last?.kind === "c") { last.a = false; word.push({ kind: "v", t: SIGN[o] }); continue; }
    if (SIGN[o] && last?.kind === "v" && last.t === "") { last.t = SIGN[o]; continue; }                       // i = iri + i-sign
    if (VOWEL[o]) { word.push({ kind: "v", t: VOWEL[o] }); continue; }
    if (NASAL.has(o)) {
      // before p/b/m a nasal is "m", before another consonant "n", elsewhere it colours the vowel: ṁ
      const next = chars[i + 1] && scriptOf(chars[i + 1].codePointAt(0)) === s ? CONS[chars[i + 1].codePointAt(0) - SCRIPTS[s]] : null;
      word.push({ kind: "n", t: next ? (/^[pbm]/.test(next) ? "m" : "n") : "ṁ" }); continue;
    }
    if (o === 0x03) { word.push({ kind: "n", t: "ḥ" }); continue; }
    if (o === 0x3D) { word.push({ kind: "n", t: "'" }); continue; }
    if (o === 0x50) { word.push({ kind: "v", t: "om" }); continue; }
  }
  flush();
  return out;
}

/** The same text in another Brahmic script, letter by letter. Letters the target lacks stay as they were. */
export function convertScript(text, to) {
  const base = SCRIPTS[to];
  if (base == null) return text;
  const ok = new RegExp(`\\p{Script=${UNI[to]}}`, "u");
  const chars = [...(text || "")];
  let out = "";
  for (let i = 0; i < chars.length; i++) {
    const cp = chars[i].codePointAt(0), s = scriptOf(cp);
    if (!s || !SCRIPTS[s] || s === to) { out += chars[i]; continue; }
    let o = cp - SCRIPTS[s];
    if (s === "gurmukhi" && o === 0x70) o = 0x02;                        // tippi is an anusvara
    if (s === "gurmukhi" && o === 0x71) {                                // addak doubles the next consonant
      const n = chars[i + 1]; const no = n ? n.codePointAt(0) - SCRIPTS[s] : -1;
      if (CONS[no] != null) { const c = String.fromCodePoint(base + no); out += c + String.fromCodePoint(base + 0x4D); }
      continue;
    }
    if (s === "gurmukhi" && (o === 0x72 || o === 0x73)) {               // iri/ura + vowel sign → the independent vowel
      const n = chars[i + 1]; const so = n ? n.codePointAt(0) - SCRIPTS[s] : -1;
      const indep = { 0x3F: 0x07, 0x40: 0x08, 0x47: 0x0F, 0x48: 0x10, 0x41: 0x09, 0x42: 0x0A, 0x4B: 0x13, 0x4C: 0x14 }[so];
      if (indep) { out += String.fromCodePoint(base + indep); i++; continue; }
      o = o === 0x72 ? 0x07 : 0x09;
    }
    const c = String.fromCodePoint(base + o);
    out += ok.test(c) ? c : chars[i];
  }
  return out.normalize("NFC");
}
