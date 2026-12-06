# AniDub-AI

Terminal CLI that dubs anime (Chinese / Japanese / English) into natural **Hindi**, on a free
Kaggle GPU, while keeping the original **music, sound effects and non-speech sounds** untouched.

The machine you run the CLI on stays light: it never loads a model. It packages the episode,
pushes a Kaggle kernel, polls it, and pulls the finished MP4 back.

```
anidub dub --input episode01.mkv --lang auto --target hi --out ep01_hindi.mp4
```

## Why it keeps the original audio intact

Stage 1 splits the episode into `vocals` and `no_vocals` with Demucs. The `no_vocals` stem - all
music and SFX - is never processed again; it is mixed back verbatim in stage 6. Lines the LLM
tags as non-speech (`keep_original: true`) are never synthesized, so laughs, screams and battle
grunts stay in the original voice.

## Pipeline

| Stage | What happens | Output |
| --- | --- | --- |
| 1 | FFmpeg extract + Demucs `htdemucs` two-stem | `vocals.wav`, `no_vocals.wav` |
| 2 | NeMo Sortformer diarization (pyannote fallback) + overlap flags | `diarization.json` |
| 3 | MossFormer2 / Sepformer separation, only on overlap windows | `overlap_tracks.json` |
| 4 | WhisperX auto-language ASR, word alignment, speaker attribution, reference clips | `segments.json`, `ref_speaker_XX.wav` |
| 5 | Batched JSON LLM call: anime-style Hindi, `keep_original`, `exaggeration` | `lines.json` |
| 6 | Chatterbox-Multilingual cloning, atempo fit, duck, mix, `-c:v copy` mux | `final_hi.mp4` |

Every stage writes a checkpoint, so a killed Kaggle session resumes where it stopped.

## Quickstart

```bash
git clone <your-fork> AniDub-AI && cd AniDub-AI
python3 -m venv .venv && .venv/bin/pip install -r requirements-vps.txt && .venv/bin/pip install -e .
cp .env.example .env                    # then fill in the values
.venv/bin/anidub check                  # verify ffmpeg, kaggle CLI, .env
```

Kaggle credentials can be either env vars (`KAGGLE_USERNAME`, `KAGGLE_KEY`) or a rotation file:

```
config/kaggle_keys.csv      # username,api_key,tier   (gitignored, never commit)
```

Then run a job:

```bash
.venv/bin/anidub dub --input ./ep01.mkv --lang auto --out ep01_hindi.mp4
.venv/bin/anidub dub --input https://example.com/ep01.mp4 --lang ja --max-segments 20
.venv/bin/anidub dub --input ./ep01.mkv --dry-run --job ep01-smoke     # build bundle only
.venv/bin/anidub status --job 20261206-181331-ep01 --remote
```

## Configuration

`.env` (copy of `.env.example`):

| Key | Meaning |
| --- | --- |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | credentials, alternative to the CSV |
| `KAGGLE_KEY_FILE` | rotation CSV, `username,api_key,tier` |
| `KAGGLE_KERNEL_SLUG`, `KAGGLE_DATASET_SLUG`, `KAGGLE_OWNER` | Kaggle target names |
| `KAGGLE_ACCELERATOR` | `NvidiaTeslaT4` (x2) or `NvidiaP100` |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | any OpenAI-compatible chat endpoint |
| `LLM_API_MODE` | `chat_completions` (OpenAI) or `anthropic_messages` (Claude / gateway) |
| `LLM_BATCH_SEGMENTS` | segments per translation call (default 40) |
| `SOURCE_LANG` | `auto`, `zh`, `ja`, `en` |
| `TTS_MODEL` | `ResembleAI/chatterbox` |
| `ATEMPO_MIN`, `ATEMPO_MAX` | duration-fit clamp, default `0.9` - `1.25` |
| `TARGET_LUFS`, `DUCK_DB` | loudness target and original-vocal ducking |
| `MAX_SEGMENTS` | `0` = whole episode, `N` = smoke test on N lines |
| `PYANNOTE_TOKEN`, `HF_TOKEN` | optional, only if gated models are used |

The LLM API key travels inside the **private** Kaggle dataset for the run. If you prefer, pass it
as a Kaggle secret instead and leave `LLM_API_KEY` empty here.

## Repository layout

```
ARCHITECTURE.md  AGENTS.md  README.md  LICENSE  PROGRESS_ANIDUB.md  STATUS_REPORT.md
anidub/          cli.py config.py kaggle_runner.py utils.py
kaggle_worker/   common.py stage1..stage6 run_pipeline.py kernel-metadata.json
tests/           CLI, config, schema, overlap routing, ffmpeg command tests
config/          kaggle_keys.example.csv (real keys are gitignored)
docs/            CODING_STANDARDS.md
```

## Tests

```bash
.venv/bin/python -m pytest -q          # no network, no GPU, no model downloads
```

## Limitations

- Hindi output only; other targets are accepted by the CLI but not voiced.
- No lip sync, no singing translation, no subtitle export (phase 2).
- Kaggle free GPU: 12h session cap, 20GB scratch - a 24 minute episode with many speakers is the
  practical ceiling for one session; long jobs resume across sessions.
- Diarization falls back to pyannote when NeMo is unavailable, which needs `PYANNOTE_TOKEN`.

MIT licensed.
