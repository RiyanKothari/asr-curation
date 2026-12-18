# Where this pipeline stands against the field, from Gnani's side of the table

Gnani trains speech models for Indian-language call traffic: the Vachana STT and TTS models (one report: over 1 M hours
across 1,056 domains) and Inya VoiceOS, a 5 B voice-to-voice model (one report: 14 M hours of speech) with a 14 B
successor in development. At that scale the scarce thing is not audio. It is **audio you can prove is labelled right,
lawful to keep, and worth the GPU time**. Every row below is judged on that.

## What the field does well, and what it leaves out

| Who | Best at | Leaves out (for Gnani's use) |
|---|---|---|
| **NVIDIA NeMo Curator** (audio) | GPU-scale, resumable pipeline; ASR inference, WER/CER and speech-rate filters; newer releases add VAD, band, UTMOS/SIGMOS quality and speaker-separation stages | Judges a transcript by WER against a reference or its own ASR, so with no reference it is one model grading itself. Thresholds are set by hand and never measured. Nothing Indic-specific (scripts, spoken numbers, code-switching); no PII handling |
| **Emilia-Pipe** (Amphion) | In-the-wild audio to TTS data: source separation, pyannote diarization, 3–30 s VAD segments, Whisper ASR, DNSMOS ≥ 3.0 | Trusts Whisper's text with no check. Keeps about 29% of the raw speech. Six languages, none Indian |
| **AI4Bharat** (IndicVoices, Shrutilipi, Vistaar) | Indian-language breadth (22 languages, 16k speakers). Human maker / checker / superchecker QC with normalisation guidelines. Alignment-score thresholds for mined pairs. 59 domain benchmarks | QC is human: slow and costly per hour. The mined-data threshold is a single number with no per-segment reason. Benchmarks are mostly read and web speech, not calls |
| **Data vendors** (Appen, Shaip, Karya, Defined.ai, Scale AI) | People in every Indian language; timestamps, speaker turns, TextGrid / CTM / ELAN / JSON deliveries; collection at district scale | Quality is a sampled human audit the buyer cannot rerun. Nothing checks a delivery segment by segment against its audio, so a buyer cannot tell which 5% of a delivery is wrong |
| **Lhotse / NeMo dataloading** | Duration-bucketed, tarred, weighted multi-source training input | Assumes the labels are already good |
| **Cleanlab** (confident learning) | Ranks likely label errors from a model's out-of-sample probabilities | Built for classification labels, not transcripts |
| **Active-learning research** | Picks what to label by uncertainty, diversity and closeness to a target domain (MMR); a selected 5% can beat the full set on the target domain | Research code, not part of any curation tool |
| **Speech-quality predictors** (UTMOS, DNSMOS, SCOREQ) | A no-reference MOS per clip; SCOREQ is aimed at telephony / VoIP | Says nothing about the transcript |
| **Sarvam** (Saaras) | 1 M+ hours, a code-mix output mode, post-training aimed at long-tail errors | Its data pipeline is not public; nothing to reuse |

Sources: NeMo Curator audio docs (curation pipeline, quality filtering); Emilia (arXiv 2407.05361, 2501.15907);
IndicVoices (ACL Findings 2024), IndicVoices-R (arXiv 2409.05356), Vistaar (Interspeech 2023); vendor pages (Appen,
Shaip, Karya); NeMo Lhotse dataloading docs; Cleanlab audio label-error blog; Northcutt et al. 2021; active-learning
papers (arXiv 2006.11021, 2107.04289, 2603.05819); SCOREQ (PyPI); Sarvam Saaras pages; Business Today, Digit and AIM
reports on Gnani's Feb 2026 launches; DPDP Rules 2025 coverage (DLA Piper, Caller.Digital).

## What this pipeline already does that none of them do together

1. **A transcript is judged by an independent model on the audio, not by one model grading itself.** MMS forced
   alignment gives a whole-clip fit, the speech the text leaves out, and a score for every word. Agreement is measured
   against each language's own noise floor (v1).
2. **It measures its own accuracy.** Planted errors (214/222 caught), known-answer audio through simulated phone
   lines, FLEURS references, and, in v2, any verified uploaded transcript. Thresholds come with a measured error rate.
3. **It audits other people's labels.** A vendor delivery or a legacy corpus is checked segment by segment, each
   rejection with a named reason. On known-answer uploads: 26/26 wrong labels flagged, 10/10 right ones verified (v2).
4. **Indian-language specifics.** Prisma's wrong-language trap, script checks, spoken-number lexicons in 10 languages
   with inflected forms, numbers cross-checked between two Prisma versions, and a second reading in a transcript's
   stated language (v2).
5. **Training hygiene and the loop closed.** Benchmark hold-out, leak-free splits and duplicate removal; then a
   training harness that measures whether the curation helped. On an hour of Kannada it did not, measurably, and the
   docs say so (v2).

## Gaps taken from the field, and why each matters to Gnani

| Gap | Seen at | Why Gnani needs it | Built |
|---|---|---|---|
| **Personal numbers in call audio** (account, card, Aadhaar-style ID, OTP, phone) | No curation tool handles it. DPDP treats recordings and transcripts as personal data and recommends redacting unrelated identifiers | Call-centre training data is Gnani's core asset. A redacted corpus can be kept, shared with model teams and used for training. Redacting the transcript alone leaves the number audible | `redact` stage: spoken digit runs found in 10 languages, replaced in the text, and **silenced in the audio at the word times forced alignment gives** |
| **Perceptual quality per clip** | NeMo Curator (UTMOS / SIGMOS), Emilia (DNSMOS) | Vachana TTS and Inya VoiceOS learn to *speak* from the same audio. Clean, single-speaker, high-MOS clips are TTS-grade; noisy ones are still fine for ASR. One pass should yield both | `quality` stage: SCOREQ no-reference MOS (telephony-aware), plus a `tts_grade` flag |
| **Choosing what humans label next** | Active-learning research (uncertainty × diversity × target domain) | Review budget is the cost line. A minute of review should go where it changes the dataset most, not to the 100th clip of the same speaker | review queue ranked by uncertainty × speaker/language novelty, with redundant clips of one speaker spread out |
| **Bucketed training input** | Lhotse / NeMo | Gnani's trainers stream tarred, duration-bucketed data | NeMo tarred manifests with duration buckets and a Lhotse-readable layout |

## Verified

| Feature | How it was checked | Result |
|---|---|---|
| Redaction (`redact`) | `tools/make_pii_demo.py`: dictated identifiers (digit by digit, and in pairs), amounts, years, ranges, in 6 languages, Timbre speech through a phone line; `tools/check_redaction.py` sends each **redacted** clip back to Prisma | 8/8 digit by digit, 10/10 grouped (one keep-clip passed vacuously, see V2.md): identifiers masked and cut, Prisma no longer hears a single number word; amounts and ranges untouched; on the 82-file sample, 0 false cuts after reduplication and currency rules |
| Quality (`quality`) | DNSMOS reproduced from Microsoft's reference script (same windows, hops, calibration); a unit test checks that added noise lowers the background score | see the sample run, report section 5b |
| Review diversity | unit test: a speaker's 2nd and 3rd doubtful clips rank below another speaker's 1st | passes |
| NeMo tarred buckets | unit test: clips land in the right duration bucket and every manifest line names a file inside its tar | passes |
