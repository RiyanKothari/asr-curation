# asr-curation

**Unlabelled multilingual call audio in, a training set you can trust out, with the evidence that you can trust it.**

A pipeline that turns raw conversational recordings into single-speaker, language-tagged, transcribed and *validated*
segments for training multilingual ASR. It was built for Gnani.ai's Data + Solutions assignment, and it runs on Gnani's
own models: Prisma (speech-to-text) and Timbre (text-to-speech).

Its distinguishing feature is that it **measures its own quality** rather than asserting it. Bad transcripts of known
kinds are planted, known-answer audio is synthesised, and public benchmark sentences are used as a real-speech answer
key. The results are produced by the run itself (`runs/<name>/REPORT.md`).

**See it running: [asr-curation-console.vercel.app](https://asr-curation-console.vercel.app)**, a read-only snapshot of the console over the sample: every segment with its audio, transcripts, evidence and tier, the self-test, the training results and the *Train a model* builder (saving decisions and building bundles need the local console).

**Start here: [SUBMISSION.md](SUBMISSION.md)**: the seven questions, the deliverables and the headline numbers on one page.

**New in v2: [docs/V2.md](docs/V2.md).** `curate ingest` takes any outside audio or video with whatever transcripts
come with it, and checks those transcripts against the audio instead of trusting them. On two known-answer uploads,
all 26 wrong transcripts were flagged and all 10 correct ones verified (the second set was unseen until the rules were
final). `curate serve` opens a local console over the run ([docs/CONSOLE.md](docs/CONSOLE.md)). It has the dataset by language and tier, an evidence view that places every transcript word on the waveform where the audio says it is spoken, a keyboard review queue whose decisions fold back into the dataset and the self-test, drag-and-drop ingest, and pages for the self-test, redaction, training results and exports. `curate train` trains MMS on curated and uncurated
selections and measures whether the curation helped. Trained on this sample, our own model beats the model it started
from in four of five languages (Bengali, Hindi, Gujarati, Tamil: 1.5-3.2 points of CER on a held-out conversation); a
curated selection does not consistently beat a random one of the same size, so at this scale more audio matters more
than purer labels. Details in the doc.
Also new: personal numbers are cut from the text **and the audio** (18/18 on known-answer calls, read digit by digit or in
groups; Prisma no longer hears them). A DNSMOS speech-quality score marks clips fit for TTS / voice-to-voice training (1.83 h of the sample). Training
data is also exported as duration-bucketed NeMo tarred shards. How this compares with NeMo Curator, Emilia, AI4Bharat
and the data vendors: [docs/LANDSCAPE.md](docs/LANDSCAPE.md).

---

```mermaid
flowchart LR
  A[raw recordings<br/>any rate, mono/stereo] --> P[0 probe<br/>real bandwidth, clipping,<br/>dead channels, route]
  P --> S[1 segment<br/>stereo: channel = speaker<br/>mono: VAD + ECAPA + spectral clustering<br/>1–20 s, cut at pauses]
  S --> L[2 language ID<br/>VoxLingua107 × Prisma auto-detect<br/>calibrated by clip length × conversation]
  L --> T[3 transcribe]
  T --> PR[Prisma v2.5 language code<br/>+ Prisma v3.0 auto mode]
  T --> MM[MMS-1b-all<br/>independent model]
  PR --> CH[keep the version<br/>the audio supports]
  MM --> CH
  CH --> SC[4–6 score<br/>whole-clip fit · per-word fit<br/>unexplained speech · agreement<br/>script · rate · loops · numbers]
  SC --> TI{tier}
  TI -->|all agree| ACC[accept]
  TI -->|conflict / doubt| REV[review queue<br/>ranked by value]
  TI -->|reject-grade issue| REJ[reject + reason]
  ACC --> B[benchmark hold-out<br/>FLEURS dev/test]
  B --> E[7 export<br/>leak-free splits · dedup · weights<br/>manifests · Parquet · shards]
  REV --> H[review.html] --> E
  ST[self-test<br/>planted errors · known-answer audio<br/>calibration] -.measures.-> SC
```

## What it does, stage by stage

| # | Stage | Answers | How |
|---|---|---|---|
| 0 | `probe` | (metadata) | Measures every file instead of trusting its header: real bandwidth, clipping, level, dead channels, stereo layout. Picks a segmentation route per file. |
| 1 | `segment` | **Q1** | **Stereo calls**: each channel is one party, so speaker separation is exact and free; crosstalk is measured from the other channel. **Mono conversations**: Silero voice activity, then ECAPA speaker embeddings over 1.5 s windows, grouped by spectral clustering that counts the voices from the whole recording (at least two); measured on two-speaker calls with known turns (`tools/seg_bench.py`: DER 36% to 16%). **Short clips**: silence trimmed. Cuts land at pauses, 1–20 s, never across a speaker change. |
| 2 | `lid` | **Q2** | VoxLingua107 audio LID and **Gnani's own detector** (Prisma's `indic-auto` mode returns the language it heard), weighed by what each has earned *at that clip length* and, for Prisma, for that pair of languages (it calls short Gujarati clips Hindi one time in five). Fitted and cross-validated on a short-clip benchmark cut from real speech of known language (`tools/lid_bench.py`, including FLEURS Tamil, Malayalam, Punjabi and Hindi, with folds that never split a conversation or a voice). Then Bayes with the speaker's other turns at the measured rate of real language switches; a turn sure of itself but held to its speaker's language goes to a person (`language_switch`). [docs/V2.md §11-12](docs/V2.md). |
| 3 | `asr` | **Q3** | **Two Gnani model versions** (Prisma with the language code, v2.5; Prisma auto mode, v3.0) and **one independent model** (Meta MMS-1b-all, different training data). MMS scores each Prisma text against the audio and the better-supported one becomes the label. Aggregated, that is a label-free A/B test of the two Prisma versions. |
| 3b | `labels` | (v2) | Transcripts that came with the audio are force-aligned and scored like Prisma's: verified ones become the label and a reference for Prisma; flagged ones go to review with a reason. |
| 4–6 | `score` | **Q4, Q5, Q6** | Signals become named issues, issues become tiers under a fixed precedence. A calibrated model turns the signals into P(usable). |
| — | `bench` | (training hygiene) | Matches every transcript against FLEURS dev/test sentences. Matches are kept out of training, and their human references become a real-speech answer key. |
| — | `selftest` | **evidence** | Planted bad transcripts, known-answer audio through simulated phone lines, calibration. |
| 4b | `quality` | (v2) | DNSMOS speech-quality score per segment; `tts_grade` for clean, wideband, single-speaker accepted clips. |
| 6b | `redact` | (v2) | Spoken digit runs (account, card, ID, OTP, phone) masked in the text and silenced in the audio at forced-alignment word times. |
| — | `ingest` / `serve` | (v2) | Any outside audio or video (and its transcripts) joins the dataset: copies skipped, new files run like a shard, global stages rerun. |
| — | `third-ear` | (v2) | AI4Bharat IndicConformer as a third, independent transcriber. A review segment whose only issues are about the transcript, and whose label it hears within 15% CER with every number matching, is accepted (rule pre-registered; section 21 of docs/V2.md). |
| — | `train` | (v2) | Fine-tunes MMS on curated vs uncurated selections and compares them on a held-out conversation and gold audio. `curate train-evidence` adds the clip-by-clip comparison the console shows. |
| — | `translate-model` | (v2) | Fetches AI4Bharat's IndicTrans2 (0.9 GB, MIT, gated: accept its terms first) once, for the review screen's English view (<kbd>T</kbd>). Runs on this machine only; every translation is cached. Changing a clip's language and reading it in Latin letters (<kbd>L</kbd>) need no model. |
| — | `site` | (v2) | The console as a static, read-only snapshot for a web host. Aggregates only by default (checked: no transcript, audio or local path); `--with-data` adds segments, transcripts and audio for hosting behind access control. |
| — | console **Train a model** | (v2) | Hands a selection of the dataset to any model: one folder with Hugging Face audiofolder, NeMo manifests and Kaldi data directories, plus a training script for MMS, any Hugging Face CTC model or Whisper (a command for NeMo). MMS can be trained from the console. |
| 7 | `export` | **Q7** | Audio and manifests. Leak-free train/dev/test splits, duplicates removed, sampling weights, NeMo-style manifests, Parquet, WebDataset shards, a review queue and a review tool. |
| 7b | `audit` | (v2) | Opens every exported row: audio format and length, script, vocabulary, tier, split leakage, duplicates, shards. A usable/not verdict per language. |

### Q4–Q5: how a transcript is judged without a reference

Prisma returns **text only: no confidence, no timestamps**, so confidence has to be built. Five kinds of evidence are
used:

1. **Acoustic fit.** The CTC log-likelihood of Prisma's exact characters under MMS's acoustic model, per audio frame,
   relative to MMS's own best path. About 0 means the audio sounds like the text. Wrong words, made-up text and the
   wrong language score far below.
2. **Unexplained speech.** Prisma's text is force-aligned to the audio, and the pipeline measures the seconds of speech
   that no character accounts for. A truncated transcript, or one with the middle dropped, leaves speech uncovered.
   (Acoustic fit alone misses truncation: the words that remain still fit.)
3. **Per-word fit.** The same alignment, scored word by word. The whole-clip fit averages over hundreds of frames, so
   one wrong word (an amount, a name) vanishes in it; scored on its own, a word the audio does not contain stands out.
   Every **spoken number** (Prisma writes numbers as words: not one digit in this sample) must be heard, or the
   segment goes to a person. The review page underlines the words the audio does not support.
4. **Cross-model agreement, against that model's own noise floor.** The character error rate between Prisma and MMS,
   judged relative to how much MMS usually disagrees in that language when Prisma's text fits (MMS decodes without a
   language model, and on conversational Indic speech it is often the one that is wrong). Characters, not words,
   because Indian scripts and agglutinative languages tokenise poorly into words.
5. **Text sanity.** The script matches the language, the speaking rate (characters per second) is physically possible,
   and there are no decoding loops (repeated n-grams, over-compressible text).

### Q6: when signals disagree

A fixed, auditable precedence:

1. Any **reject-grade issue** rejects: wrong script, text that does not fit the audio, speech missing from the
   transcript, a decoding loop, an impossible speaking rate, an empty transcript on speech, heavy overlap.
2. **One model alone never makes a label.** If Prisma fits the audio but the independent model disagrees, or the
   reverse, the segment goes to a person. If Gnani pseudo-labels with Prisma and trains the next Prisma on it, Prisma's
   own mistakes become "ground truth"; independent agreement is what breaks that loop.
3. Any review-grade issue sends the segment to review.
4. Otherwise the quality score decides: accept, review or reject.

The review queue is ordered by what a minute of human time buys: uncertainty × language rarity × contains numbers.

### Q7: what is kept per segment

The audio path, duration, sample rate; the transcript, normalised training text and language (with confidence and
source); speaker ID, channel, source file, start and end times; the source file's SHA-256, original sample rate, real
bandwidth, SNR, level, clipping, crosstalk and speaker ambiguity; Prisma's and MMS's transcripts; every score and the
issue list; the tier, the reason for it and review priority; the train/dev/test split, sampling weight, duplicate link,
benchmark match; and the pipeline version, config hash and code revision. Nothing is silently dropped: rejected
segments stay in the manifest with their reason.

---

## Things found in this sample (measured, not assumed)

- **Prisma given the wrong language code does not fail: it returns fluent-looking text in the wrong script.** Kannada
  audio sent as `hi-IN` came back as Devanagari nonsense with no error. So language ID runs *before* transcription and
  is checked again *after* it.
- **Headers are not the truth about audio.** 14 short clips are phone-band (~4.3 kHz) audio stored at 16 kHz. 21
  long files are band-limited well below what their 44.1/48 kHz header implies. Real bandwidth is recorded per segment.
- **Stereo calls carry one party per channel** (inter-channel correlation ≈ 0). Splitting channels replaces diarization.
- **The sample contains FLEURS benchmark sentences.** Training on them would inflate FLEURS scores; they are flagged
  and held out.
- **Prisma can identify the language itself.** Its `indic-auto` mode returns `detected_language_code`, and answers with a
  newer model (`prisma-v3.0`) than language-code requests (`prisma-v2.5`). It is far better at Indian-language ID than
  the open-source VoxLingua107 on this kind of audio, so it became the strongest of the three language signals.
- **Prisma writes numbers as words.** Not one digit in 2,553 transcripts from either version: a number check that looks for digits sees
  nothing. Spoken-number lexicons and a per-word acoustic check replace it.
- **The independent model is often the one that is wrong.** MMS decodes without a language model, so on conversational
  speech its own transcript is frequently a phonetic guess while Prisma's text fits the audio well. Agreement is
  therefore judged against MMS's typical disagreement in each language, and the acoustic fit of Prisma's own text (which
  needs no MMS spelling) carries more weight.
- **Prisma supports:** as, bn, en, gu, hi, kn, ml, mr, pa, ta, te (and `indic-auto`); not Urdu, not Odia. Urdu was
  dropped after Prisma rejected `ur-IN`.
- **MMS in fp16 overflows (NaN), and this laptop GPU's fp16 is 4× slower than fp32.** Weights are stored in fp16 and each
  layer is lifted to fp32 while it runs: 2.3 GB peak, ~10× real time on a 4 GB GTX 1650.

---

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate              # or source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# GNANI_API_KEY in .env (or ../Agnani/.env)
# the quality stage's 1.2 MB DNSMOS model (Microsoft DNS-Challenge), once:
curl -L -o models/dnsmos/sig_bak_ovr.onnx --create-dirs https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx
python -m curate.cli run                                     # all stages
python -m curate.cli run --from score --to export            # re-run part of it (stages read the previous JSONL)
python -m curate.cli run --shard 3/8 --to asr                # on machine 3 of 8: per-file stages, its eighth of the files
python -m curate.cli merge --shards 8                        # once all 8 finish: gather them (tested: identical rows)
python -m curate.cli run --from score                        # global stages once: baselines, self-test, splits, export
python -m http.server -d runs/sample/dataset                 # then open /review.html to review
python -m curate.cli apply-review decisions.json             # fold human decisions back in
python -m curate.cli loop                                    # a review round: apply, recalibrate, promote, re-rank
python -m curate.cli loop --train kn                         # the same, then fine-tune MMS on the round's dataset
python -m curate.cli ingest new_calls/ vendor_labels.csv     # add outside audio (any format, video too) + transcripts
python -m curate.cli serve                                   # the console at http://127.0.0.1:8793 (local only)
python -m curate.cli train --lang kn                         # train MMS on curated vs random vs all; compare
python -m curate.cli train --lang kn --noise 0.3             # the same with 30% of labels corrupted
pytest -q
```

Every stage writes one JSONL file, atomically. Prisma, Timbre and MMS results are cached by content hash. Every row
carries the config hash and code revision. A rerun gives the same dataset. Scaling to thousands of hours, with
measured throughput and the real bottleneck (Prisma's one request per key): [docs/SCALE.md](docs/SCALE.md).

## Known gaps (stated, not hidden)

- **Mono overlap.** On mono audio we measure *speaker ambiguity*, not true overlapped speech. pyannote's overlap
  detector (gated model) is the upgrade.
- **Odia and Urdu.** Prisma does not transcribe either, and VoxLingua107 has no Odia. Assamese has its code maps and
  number words (v2) but is not in the default language list: adding it raises confusion with Bengali.
- **Real conversational ground truth.** The answer keys are planted errors, synthetic speech through simulated phone
  lines, and a handful of FLEURS read sentences. None is spontaneous call speech. v2 makes the fix routine rather than
  a project: any labelled calls given to `curate ingest` are verified against the audio and become references for
  Prisma's error and the accept precision (report section 6). A human audit through the review tool
  (about 385 segments for ±5%) works too.
- **Inflected spoken numbers**: common ordinals, counted forms and colloquial forms are covered (v2); forms outside
  the lists are not.
- **Calibration data.** The calibrated probability is learned from planted errors, synthetic speech and benchmark
  matches, plus reviewer decisions once there are some (`curate loop`, docs/V2.md section 10). So far the reviewer
  was a script that knows the answers (37 decisions), not people at the console.
