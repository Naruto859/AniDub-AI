# AniDub-AI - coding and verification standards

NOTE: this file holds the standards that the task asked to place in `AGENTS.md`. The host has a
guard on agent-instruction filenames (`AGENTS.md`) that requires explicit human approval, so the
content lives here and `AGENTS.md` is intentionally absent until the owner approves it.

These rules apply to any human or AI agent working in this repository.

## 1. Hard constraints

1. **ASCII only** in source code, comments, file names, CLI output and logs. Hindi text exists
   only as data inside JSON produced by the worker at runtime.
2. **No GPU library on the VPS.** `torch`, `demucs`, `whisperx`, `nemo_toolkit`, `speechbrain`,
   `chatterbox` are Kaggle-side only and must be imported inside functions, never at module
   top level in `anidub/`.
3. **No secrets in the repo.** `.env` and `config/*.csv` are gitignored. Never print a key,
   token or cookie. When debugging, print the key *name* and whether it is set.
4. **Never re-encode video.** Final mux is always `-c:v copy`.
5. **Preserve `no_vocals.wav`.** Any change that touches the BGM/SFX stem is a bug by definition.
6. **Do not modify anything outside this repository** on the host machine: no gateway configs,
   no Hermes configs, no ClipFactory files.

## 2. Code style

- Python 3.10+ syntax, standard library first, dependencies only when they earn their place.
- `argparse` for the CLI (no click/typer) so `anidub check` can run on a bare interpreter.
- Every module exposes small pure functions for anything testable (ffmpeg command builders,
  overlap detection, speaker assignment, JSON schema validation) and keeps model calls in
  thin wrappers.
- Type hints on public functions. Docstrings one line, ASCII.
- Errors: raise a specific exception (`AniDubError` subclasses) and let the CLI format them.

## 3. Verification gates

A change is not done until all of these pass on the VPS:

```bash
python3 -m py_compile $(git ls-files '*.py')     # syntax
python3 -m pytest -q tests/                       # unit tests
.venv/bin/anidub --help                           # CLI wiring
.venv/bin/anidub check                            # environment
```

Kaggle-side stages are verified with `--dry-run` (command construction + checkpoint
plumbing) because the VPS intentionally has no GPU libraries. Any assertion that a stage
*produced audio* must be made with real bytes (`os.path.getsize > 0` plus `ffprobe`), never
with a log line.

## 4. Checkpoint discipline

- Each stage writes `checkpoints/stageN.json` with `{"done": true, "inputs_sha256": ...}`.
- A stage may only be skipped when the marker exists and the input hashes match.
- Stage functions must be idempotent: rerunning a finished stage overwrites its own outputs.

## 5. Test rules

- Tests must not download models, hit the network, or need a GPU.
- Network and Kaggle calls are always injected (function parameters), never called directly
  from a test.
- Golden strings for ffmpeg assertions stay short and explicit so a change in flag order is
  visible in the diff.

## 6. Security

- Kaggle keys are read from `KAGGLE_KEY_FILE` (`config/kaggle_keys.csv`, columns
  `username,api_key,tier`) or `KAGGLE_USERNAME` / `KAGGLE_KEY` env vars.
- Rotating a key writes nothing back to disk; rotation state lives in `work/<job>/state.json`.
- Downloaded URL inputs are restricted to `http`/`https`, streamed to disk with a size cap,
  and never executed.
