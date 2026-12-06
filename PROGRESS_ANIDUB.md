# AniDub-AI progress checkpoint

Resume from the first unchecked box. Update this file on every milestone.

## Phase 0 - scaffolding
- [x] Create repository root `/root/AniDub-AI`
- [x] `ARCHITECTURE.md` - full system design, VPS/Kaggle boundary, six stages
- [ ] `AGENTS.md` - BLOCKED: host guard on agent-instruction filenames needs owner approval;
      the same standards are committed at `docs/CODING_STANDARDS.md`
- [x] `PROGRESS_ANIDUB.md` (this file)

## Phase 1 - repository shell
- [x] `pyproject.toml`, `requirements-vps.txt`, `requirements-kaggle.txt`
- [x] `.gitignore` (ignores `.env`, key CSVs, `work/`, `outputs/`, media)
- [x] `.env.example`, `LICENSE` (MIT), `README.md`
- [x] `config/kaggle_keys.csv` is NOT committed; only `config/kaggle_keys.example.csv`

## Phase 2 - VPS CLI package `anidub/`
- [x] `config.py` - `.env` parsing, key file parsing, rotation
- [x] `utils.py` - URL detection/download, ffprobe, sha256, job dirs, ASCII log helper
- [x] `kaggle_runner.py` - bundle build, kernel push, status poll, output download
- [x] `cli.py` - `dub`, `status`, `check`, `--help`
- [x] `__init__.py`, `__main__.py`

## Phase 3 - Kaggle worker `kaggle_worker/`
- [x] `common.py` - checkpointing, ffmpeg builders, overlap detection, speaker assignment
- [x] `stage1_separate.py` - ffmpeg extract + demucs htdemucs two-stem
- [x] `stage2_diarize.py` - NeMo Sortformer primary, pyannote fallback, overlap flags
- [x] `stage3_overlap.py` - MossFormer2 targeted separation on overlap windows
- [x] `stage4_asr.py` - WhisperX auto-language, word timestamps, reference clip picker
- [x] `stage5_translate.py` - batched JSON LLM call, keep_original + exaggeration schema
- [x] `stage6_mix.py` - Chatterbox-Multilingual synthesis, atempo clamp, duck, mux -c:v copy
- [x] `run_pipeline.py` - resumable orchestration
- [x] `kernel-metadata.json` (template, no secrets)

## Phase 4 - verification
- [x] `.venv` created, VPS deps installed (requests, kaggle, six, pytest)
- [x] `python3 -m py_compile` clean on all files
- [x] `anidub --help` and `anidub check` run (check honestly reports LLM_API_KEY unset)
- [x] `pytest tests/` green - 65 tests (CLI parsing, URL/file handling, translation schema,
      overlap routing, ffmpeg command generation)
- [x] dry-run bundle built end to end for a real 8s test video
- [x] stage 5 exercised live: Devanagari output, keep_original honored, exaggeration 0.85
- [ ] Graphify index - tool installed but has no standalone indexer; see STATUS_REPORT section K

## Phase 5 - release
- [x] `STATUS_REPORT.md` A-to-Z
- [x] git init + first commit (no secrets)

## Waiting on owner
- [ ] New Kaggle key (`config/kaggle_keys.csv` or env vars) before a real kernel push
- [ ] `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` for stage 5
- [ ] First GPU smoke run with `--max-segments 20`
