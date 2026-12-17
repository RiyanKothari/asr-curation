# Running it on thousands of hours

Everything here is measured on this sample (82 files, 5.51 h of audio, 4.69 h of speech in 2,954 segments) unless it
says *estimate*. The measured stage timings are in `runs/sample/throughput.json` and in the run report.

## How the work divides

| Stage | Needs | Unit of parallelism | Notes |
|---|---|---|---|
| probe, segment, lid, asr | one recording at a time | **the file** | speaker and recording priors stay inside a file, so files shard with no coordination |
| score, bench, selftest, export, report | the whole set | one machine | seconds to minutes: baselines, calibration, splits and dedup are global by nature |

```
machine k of N:  python -m curate.cli run --shard k/N --to asr
one machine:     python -m curate.cli merge --shards N
                 python -m curate.cli run --from score
```

`merge` was tested: two shards merged give rows identical to an unsharded run (`runs/shardtest`).

## What makes reruns cheap

- **Content-addressed caches.** Prisma and Timbre responses are keyed by the exact audio bytes and request; MMS results
  by audio, language, transcript and a cache version. Changing a threshold and rerunning costs seconds, not GPU-hours.
- **Atomic, resumable stages.** Every stage writes one JSONL file via write-then-rename. Transcription checkpoints every
  100 segments and resumes after a crash (the first full run died at 2,950 of 2,954 on an unsupported language code;
  that is why).
- **Traceability.** Every row carries the config hash, code revision and the source file's SHA-256.

## The bottleneck is Prisma, not the GPU

Prisma allows **one active request per API key**. Measured on 6,449 calls:

- server processing time: mean **0.22 s**, p90 0.40 s per segment;
- wall time per call from here: about **0.47 s** (2,954 auto-detect calls in about 1,390 s);
- so one key transcribes about **7,600 segments an hour**, about **12 hours of speech per hour** at this sample's
  5.7 s mean segment.

The pipeline makes two Prisma calls per segment (auto-detect for language, then the language-code transcript). Per
1,000 hours of speech that is about 1.26 million calls, about **165 key-hours**: one week on one key, or
under a day on 8 keys. Inside Gnani, the same requests go to the batch inference service directly and this limit
disappears.

**Halving it:** when the auto-detected language is the final language and the two texts would agree, the second call
adds little. A cheaper mode skips it and uses the auto-mode transcript (true CER on known-answer audio was
the same within noise when the language is right: 1.6% vs 1.2%). This trades the two-version A/B for half the calls.

## GPU

GPU_SECTION

## What a person still has to do

The review queue holds the segments where the evidence conflicts. At a typical 3–4 minutes of reviewer time per minute
of audio (*estimate*), the queue's size in hours sets the human budget. The queue is sorted by what a reviewer-minute
buys (uncertainty × language rarity × contains numbers), so a team can stop at any budget and have done the most
useful part first. Every verdict is fed back (`apply-review`) as a calibration label.
