# AniDub-AI Upgrade - Status Report

Date: 2026-12-08
Version: 0.2.0 (Lightning backend + 3-engine TTS + Web Studio)

## 1. What is live right now

- Dashboard: http://100.79.64.124:8797 (Tailscale only, systemd `anidub-web.service`)
- Health: GET /api/health -> {"ok": true}
- State: GET /api/state -> settings + schema + job + live backend note
- Test suite: 117 passed, 0 failed (`/root/AniDub-AI/.venv/bin/python -m pytest tests/`)
- Settings file: `config/settings.json` (chmod 600, validated, atomic writes)

## 2. Lightning AI backend (`anidub/lightning_runner.py`)

Implemented and unit tested:

- `LightningSession`: `studio.start(Machine.CPU)`, `studio.start(Machine.T4)`, upload/download,
  always closed in `finally`; `stop()` is idempotent.
- `IdleWatchdog`: background thread, default 120s (2 minutes), stops the studio when no
  heartbeat arrives. Verified three ways: fake clock, real thread (fires on its own),
  and heartbeat-keeps-alive (a working job survives well past the window).
- `lightning_setup()`: installs ffmpeg/demucs/faster-whisper/chatterbox-tts/voxcpm/omnivoice/
  pyannote/yt-dlp on a FREE CPU studio, uploads the worker scripts, verifies imports,
  and stops in `finally`. Zero GPU credits in setup by design.
- `run_remote_job()`: wakes T4, runs the six stages, downloads MP4/WAV, deletes studio temp media.
- `load_keys()`: `.env` primary plus `config/lightning_keys.csv` for extra accounts
  (gitignored, chmod 600, duplicate keys de-duplicated).

BLOCKER (account side, not code): the provided key authenticates but its owner has not
finished the Lightning signup, so the account has **no teamspace**:
`/v1/memberships` -> `{"memberships": [], "totalCount": "0"}`, `completedSignup: false`.
Any studio call therefore fails with `Couldn't resolve teamspace`. The CLI now reports this
as one clear line instead of a traceback, and the dashboard shows it verbatim:
"Finish the Lightning AI signup in a browser (accept terms) so a personal teamspace exists".
Until then jobs run on the proven Kaggle T4 backend automatically (backend=auto).

## 3. Three TTS engines + Compare All 3 (`kaggle_worker/stage6_mix.py`)

- `chatterbox` (ResembleAI/Chatterbox-Multilingual-hi) with `exaggeration`.
- `voxcpm2` (openbmb/VoxCPM2) with `cfg_weight`, timesteps and a mood instruction derived
  from the emotion setting.
- `omnivoice` (k2-fsa/OmniVoice) zero-shot clone.
- `all` renders the same lines through all three into separate folders, one MP4 per engine,
  and the dashboard plays them side by side in the Compare tab.
- Engine adapters take an injected model object, so routing is tested without a GPU.

## 4. Web dashboard (mobile-first, desktop-ready)

- Locked palette: dark #06110C / #171717 / #A31C1B / #6EE7B7, light #F7F6F2 / #FFFFFF /
  #0E261B / #A31C1B. One-tap Sun/Moon toggle, saved in localStorage, follows the system
  preference on first visit.
- First-glance flow: drop zone or URL, engine pills, one crimson Start Dubbing button,
  live GPU pill (Off / Starting / Running / Auto-Stop in Ns).
- Six-stage stepper, collapsible live logs with Copy logs and a full-log link.
- Advanced drawer holds emotion, cloning guidance, BGM ducking, max speed and auto-stop,
  each with one plain helper line.
- Bottom tab bar on mobile becomes a left sidebar at 900px+; 44px+ touch targets; no
  horizontal scroll at 390px (checked at 390px and 1280px, both themes).
- Cinematic details: border-beam on the active drop zone, spotlight hover on engine cards,
  shimmer sweep on the CTA, inline Lucide-style SVG icons, zero emojis in the UI.

## 5. In-dashboard AI settings assistant (`anidub/chat_assistant.py`)

- Talks to the local `particle` endpoint (http://127.0.0.1:8789/v1) with real function tools:
  `get_settings`, `update_settings`, `get_job_status`, `start_rerun`.
- Every write goes through the validated settings store, so an out-of-range value is rejected
  instead of landing in the pipeline.
- If the model answers without calling a tool, an audited rule table catches the phrases
  actually used ("voice robotic", "emotion badhao", "accent", "bgm kam karo") so the setting
  still changes and the change is reported back.
- Verified live: "voice robotic lag rahi hai, emotion badhao aur accent theek karo" ->
  exaggeration 0.5 -> 0.85, cfg_weight 0.5 -> 0.75, persisted to config/settings.json.

## 6. CLI

- `anidub dub --backend lightning|kaggle --tts chatterbox|voxcpm2|omnivoice|all`
- `anidub lightning-setup` (free CPU only), `anidub lightning-doctor [--probe-studio]`
- `anidub web --host --port`

## 7. Secrets and safety

- `.env` (chmod 600) holds the Lightning key; `config/lightning_keys.csv` (600) holds the
  multi-account list. Both are gitignored - verified with `git check-ignore`.
- No key is printed in logs; errors are truncated and ASCII-sanitised.
- No other service was touched: the dashboard runs on its own port 8797 with a 768M memory cap.

## 8. Known limitations

- Lightning GPU path cannot be exercised until the account has a teamspace (blocker above).
- VoxCPM2/OmniVoice synthesis is verified by adapter and routing tests, not by a real T4
  render yet; the first real render should be treated as a supervised run.
- The Kaggle backend is the automatic fallback and is unchanged in behaviour.
