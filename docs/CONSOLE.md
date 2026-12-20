# The console

`curate serve` opens a local console over one run at `http://127.0.0.1:8793/` (or `--port`). It runs on the machine
that holds the data and is reachable from nowhere else. No page, font or script loads from the internet.

```
python -m curate.cli serve --config config.yaml
```

The sections sit in a sidebar. Hide it with the button beside the name or the <kbd>[</kbd> key (the choice is
remembered); on a narrow window it becomes a drawer that <kbd>Esc</kbd> or a click outside closes. Every table scrolls
inside its own region, so no page scrolls sideways.

A read-only copy for a web host: `python -m curate.cli site --out site` writes the console with every page answered
from files. By default it holds aggregates only, and the build fails if any transcript, Indic-script text, audio or
local path would go out. `--with-data` adds every segment, its transcript and its audio (Opus), for hosting behind
access control only.

| Section | What it is for |
|---|---|
| **Overview** | One sentence: how much is ready to train on, and how much waits for a person. Hours by language and tier, how far to trust the labels (self-test numbers), why segments were held back, which to review next, and pipeline speed on this machine. |
| **Segments** | Every segment, filtered by language, tier, reason, voice grade, redaction, supplied text, English words (code-mix), reviewed by a person, batch, or words in the transcript. |
| **Segment** | The evidence for one decision, laid out below. |
| **Review** | The queue, most valuable first, with keyboard controls: <kbd>A</kbd> accept (with your edit, if you made one), <kbd>R</kbd> reject, <kbd>U</kbd> undo, <kbd>E</kbd> edit, <kbd>1</kbd>-<kbd>4</kbd> put another version of the transcript (Prisma in the detected language, Prisma choosing the language, MMS, IndicConformer once `curate third-ear` has run) in the editor; each button shows its key, <kbd>J</kbd>/<kbd>K</kbd> next and previous, <kbd>Space</kbd> play. Decisions are saved as you go and folded into the dataset with one button. They also become calibration labels for the next self-test. **Language** above the editor corrects a clip the machine put in the wrong language: Accept then saves the clip under that language (its audio moves to that language's folder, and `language_machine` keeps what the machine said). A transcript in the wrong letters is refused, by the page and by the server, and one button rewrites it letter for letter into the right script (Gurmukhi to Devanagari, say). <kbd>L</kbd> shows every version in Latin letters, so a reviewer who does not read the script can still see that one version says *mujh* and another *mainūṁ*; it needs no model and works in the snapshot too. <kbd>T</kbd> adds what each version means in English, translated on this machine by AI4Bharat's IndicTrans2 (distilled 200M, MIT licence; `python -m curate.cli translate-model` fetches it once, after you accept its terms on Hugging Face). Each version is read by its own letters, so a Gurmukhi version of a clip labelled Hindi is still read as Punjabi; every translation is cached, so a clip is translated once. A version that translates to fluent English and one that translates to nonsense is often the quickest sign of which transcript is right. It is a machine translation: a guide to the meaning, never a second transcript. |
| **Add data** | Drop recordings, transcripts, folders or zips. They go through every stage and join the dataset under the same rules. |
| **Self-test** | The exam each run sits: planted errors caught by kind, known-answer clips by phone-line type, and a reliability chart of the quality estimate. Below it, the line above which the estimate may accept a review segment on its own, with the precision measured per kind of label, and the table of review rounds (`curate loop`): decisions, hours accepted, queue size, promotions and Brier per round. |
| **Redaction** | Every segment that had a personal number cut out, with where in the audio it was cut. |
| **Training** | Whether the curated data trained a better model, and how. Before and after CER per language with each change's significance; which kinds of error went down (missed, wrong or added characters); how many test clips got better, stayed the same or got worse; the clips training changed most, to listen to, with the words that differ from the label marked; and the fair tests (curated against random, against every tier, against the set before the third ear) with their intervals. Every run's raw table is at the bottom. |
| **Train a model** | Hand a selection of the dataset to a model. Choose languages, label tiers, the third ear's promotions, a minimum P(label right) and a cap per language; the summary shows hours, splits, and how often labels are off (measured on known-answer clips, and estimated for the selection). Choose a model: MMS adapters, any Hugging Face CTC model, Whisper, NeMo, ESPnet/Kaldi or Hugging Face datasets. Build writes one folder with every layout and the training script; for MMS, **Train here** trains it on this machine and shows the result with the same clip-by-clip evidence. |
| **How this is measured** | Under Overview (questions 2 and 6), Segments (1 and 3), Self-test (4 and 5) and Exports (7, with the usability audit): each assignment question, how the pipeline answers it, and the measurements behind the answer, read from the run's files on load, with what is still open. |
| **Audio sets** | Every set of audio the pipeline curates or is tested on: provenance, what it measures, the command that rebuilds it, its limits. Open one to play any clip with the truth, what each model said, and why it was right or wrong. Audio is served only for clips a set lists. |
| **Exports** | NeMo tarred buckets, voice-grade manifests and every file in the dataset folder. |

## The evidence strip

A segment page shows the clip's waveform. Each transcript word sits at the time MMS forced alignment says it is
spoken. Words the audio supports only weakly are underlined, and words it does not support at all are shaded red, both
on the word and on the stretch of waveform where it should be. Spans cut out for privacy are covered by a black bar.
Click a word to hear it. A reviewer sees in one glance where the transcript and the audio part ways, without reading
any scores.

Word times are computed on first view (MMS on the GPU, about a second) and cached in `cache/console_align/`.

## Design decisions, each with its reason

- **Mode: a working tool, not a showcase.** Reviewers spend hours in it, so familiar patterns (side nav, tables,
  keyboard shortcuts) earn their place. Delight is saved for the one moment that explains the product.
- **One focal motion.** When a segment opens, its words move from a line of text to their places on the timeline.
  This acts out forced alignment, which is what the pipeline does. Redacted spans get a black bar wiping across,
  acting out the cut. Every other transition is a 150–250 ms state change. One easing curve,
  `cubic-bezier(0.16, 1, 0.3, 1)`, is used everywhere. With reduced motion turned on, everything appears at its end
  state.
- **Light by default, with a dark theme that works.** Annotation happens in lit offices over long sessions. The toggle
  is remembered, and the device setting is used until the user chooses.
- **Ink on paper, one petrol accent.** The accent marks only actions and the current place. Green, amber and red mean
  accept, review and reject and nothing else, so colour carries information.
- **Instrument Sans, self-hosted.** It is a neutral sans with enough character to avoid the default look, legible at 13
  px, with tabular figures for the tables. Indic text uses the system's Indic faces (Nirmala UI on Windows, Noto
  elsewhere) at 19 px in transcripts, since that text is the work.
- **Monospace only for identifiers and times**, the two things a reviewer copies or compares character by character.
- **No stat cards.** The overview opens with a sentence that answers the question a lead asks ("how much is ready?").
  Then comes a table they can act on: click a language to see its segments.
- **Plain language for every decision.** Each tier reason has a sentence a new annotator understands ("The two
  recognisers disagree by more than usual for this language").

## Safety

- Bound to `127.0.0.1`. Requests with another `Host` (DNS rebinding) or a foreign `Origin` are refused.
- POSTs must be `application/json`, which a cross-site form or no-cors fetch cannot send.
- Static files are served only from the console folder and the dataset folder; path escapes return 404.
- Audio is served only by segment id, never by path; training clips only if an evidence file lists them.
- A bundle is written beside its final name and renamed when complete; a name that exists is refused, never overwritten.
- One GPU job at a time: Train here waits for an ingest to finish, and the other way round.
- Text from transcripts and file names is inserted as text, never as HTML.

## Checked

In the browser at 1440 × 900 and 375 × 812, in both themes:

- Every section renders.
- The review keys save, advance and undo.
- The redacted span shows over silent audio.
- No page scrolls sideways at phone width.

The guards were probed with curl:

- A form POST, a foreign origin and a rebinding host each get 403.
- `..` paths, encoded or not, get 404.
- Audio range requests get 206.

## Sharing the live console

The console listens on 127.0.0.1 only. To let others use the full console (decisions, apply, Add data, Train a model,
English), put `CURATE_PASSWORD=<12+ characters>` in `.env`, start `python -m curate.cli serve`, and open a tunnel to
its port, for example `cloudflared tunnel --url http://127.0.0.1:8793` (Cloudflare quick tunnel, no account; the
address changes on every start). With a password set, every request needs it (the browser asks once), a request whose
Origin is another site is refused, and the server still binds to this machine only. Uploads are transcribed with your
Gnani key, so share the password only with reviewers. Without a tunnel, the read-only snapshot (`curate site`) is the
always-on way to show the data.
