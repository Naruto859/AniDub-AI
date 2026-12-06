# AniDub-AI - System Architecture

Open-source terminal CLI that dubs anime / video (Chinese, Japanese, English) into natural
Hindi while keeping the original BGM, SFX and non-speech sounds untouched.

Design rule of this project: **the VPS never runs a model.** The VPS is a controller plus a
queue. Every GPU-heavy step runs inside a Kaggle kernel.

---

## 1. Why the split exists

| Constraint on this box | Consequence for the design |
| --- | --- |
| ~7.9 GB RAM, shared with Hermes / Chrome / gateways | No torch, no demucs, no whisperx, no NeMo on the VPS |
| Kaggle free GPU = 2x Tesla T4 16GB or P100 16GB, 12h session cap, 20GB working disk | Everything heavy lives in `kaggle_worker/`, streamed in and out as a zip |
| Kaggle sessions die mid-run | Pipeline is stage-checkpointed and resumable per stage |
| Secrets must never ship in the repo | Keys live in `.env` / `config/kaggle_keys.csv`, both gitignored |

---

## 2. Components

```
anidub (VPS CLI)                        Kaggle kernel (GPU)
-----------------                       -------------------
anidub/cli.py        argparse front    kaggle_worker/run_pipeline.py
anidub/config.py     .env + key file   kaggle_worker/stage1_separate.py
anidub/kaggle_runner  push/poll/pull   kaggle_worker/stage2_diarize.py
anidub/utils.py      ffmpeg, I/O       kaggle_worker/stage3_overlap.py
                                        kaggle_worker/stage4_asr.py
                                        kaggle_worker/stage5_translate.py
                                        kaggle_worker/stage6_mix.py
```

### 2.1 VPS side

1. `anidub check` - verifies python, ffmpeg, kaggle credentials, `.env`, writable work dir.
2. `anidub dub --input ...` -
   - resolves the input (local file or direct URL, downloads URL to `work/<job>/input/`),
   - probes it with ffprobe and records duration / resolution / fps in `job.json`,
   - builds a Kaggle dataset bundle (`work/<job>/bundle/`) containing the source media,
     `kernel-metadata.json`, the worker code and a `job_config.json`,
   - pushes the kernel (CLI `kaggle kernels push`, or the REST push endpoint as fallback),
   - polls status, then downloads outputs and unzips them to `work/<job>/out/`.
3. `anidub status --job <id>` - prints stage-by-stage progress from `state.json`, and the live
   Kaggle kernel status when credentials are available.

### 2.2 Kaggle side

`run_pipeline.py` executes six stages in order. Each stage writes its own artifacts plus a
`checkpoints/stageN.json` marker. A rerun skips every stage whose marker exists and whose
inputs are unchanged (sha256 recorded in the marker), so a dead 12h session costs only the
unfinished stage.

---

## 3. The six stages

### Stage 1 - Extract and stem separation
- `ffmpeg` extracts 44.1 kHz stereo WAV.
- `demucs` (`htdemucs`, two-stem) produces `vocals.wav` and `no_vocals.wav`.
- **`no_vocals.wav` is never touched again.** It is the music + SFX bed used verbatim in
  stage 6, which is what makes BGM and SFX bit-identical to the source.

### Stage 2 - Diarization with overlap detection
- Primary: NVIDIA NeMo Sortformer (streaming diarization, no external VAD needed).
- Fallback: `pyannote/speaker-diarization-3.1`.
- Output `diarization.json`: turns `[{start, end, speaker}]` plus a computed
  `overlaps: [{start, end, speakers: [...]}]` list built by sweeping the turn list.
- Overlap detection is pure logic in `common.find_overlaps()` so it is unit-testable
  without any model.

### Stage 3 - Targeted overlap separation
- Runs a separation model **only on the flagged overlap windows**, never on the whole file
  (keeps the 16GB card honest).
- Primary: MossFormer2 via `speechbrain`; fallback: Sepformer / `asteroid`.
- Emits `overlap_tracks.json` mapping each overlap window to per-speaker WAVs.

### Stage 4 - ASR, alignment, voice references
- `whisperx` with `--language auto` (detects `zh`, `ja`, `en`) gives word-level timestamps.
- Each segment is attributed to a speaker by maximum temporal overlap with stage-2 turns.
- Per speaker, the cleanest 6-10 s solo (non-overlap) segment with the highest
  speech-to-noise heuristic is exported as `ref_speaker_XX.wav`.
- Output `segments.json`: `[{id, start, end, speaker, text, words, ref_clip}]`.

### Stage 5 - Hindi translation, emotion and non-speech tagging
One batched JSON call (configurable OpenAI-compatible endpoint) returns, per segment id:

```json
{"id": 12, "hindi": "...", "keep_original": false, "exaggeration": 0.5}
```

Rules enforced by the worker:
- `keep_original: true` for laughs, screams, grunts, gasps, crying, crowd noise. Those
  segments are never synthesized; the original vocal stays in the mix.
- `exaggeration` float: `0.3` calm, `0.5` normal, `0.85` shouting / battle / dramatic.
- Hindi text is stored as JSON data only. It never enters source code or logs (ASCII gate).

### Stage 6 - Voice cloning and final mix
- `Chatterbox-Multilingual` (`ResembleAI/chatterbox`, `hi` supported) synthesizes each
  non-skipped line conditioned on that speaker's reference clip plus `exaggeration`.
- Duration fit: `atempo` clamped to `[0.9, 1.25]`. Anything outside the clamp is accepted
  as-is rather than mangled (a slightly long line is better than a robotic one).
- Loudness: each dubbed line is normalized to the campaign target (default `-16 LUFS`),
  then mixed over `no_vocals.wav`; original vocal is attenuated by a ducking envelope that
  is **zeroed** inside `keep_original` segments so those stay at full original level.
- Video is copied, never re-encoded: `ffmpeg -i src.mp4 -i mix.wav -c:v copy -c:a aac`.

---

## 4. Data flow

```
VPS: input.mp4 --> work/<job>/bundle/ --[kaggle push]--> /kaggle/working/
                                                             |
                                    stage1..stage6 (checkpointed per stage)
                                                             |
VPS: work/<job>/out/final_hi.mp4 <--[kaggle output download]--+
```

`--out` writes the final file, and `work/<job>/state.json` records every stage result.

---

## 5. Failure model

| Failure | Behaviour |
| --- | --- |
| Kaggle key quota / 403 | rotate to next row of `config/kaggle_keys.csv`, then stop with a clear message |
| Kernel dies mid-run | rerun resumes at the first stage without a valid checkpoint |
| GPU OOM in stage 1 | fall back to `--segment` chunked demucs, then smaller batch |
| No LLM endpoint reachable | stage 5 fails closed: job stops, nothing is published half-dubbed |
| Segment count > budget | `--max-segments` guard truncates a test run instead of burning the session |

---

## 6. Out of scope (phase 2)

- Lip sync / face re-animation.
- Singing-voice translation.
- Subtitle (`.ass`) export with styling.
- Multi-GPU sharding of a single episode.
