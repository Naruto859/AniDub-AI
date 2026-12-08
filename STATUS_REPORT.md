# AniDub AI Studio redesign

Date: 2026-12-08
Deployment: http://100.79.64.124:8797 via `anidub-web.service` (Tailscale)

## Shipped

- Two cinema themes with a saved preference, system default, custom animated
  play and waveform monogram, and matching favicon.
- Phone layout with two columns of engines and bottom tabs; desktop layout
  with four engine columns, a workspace sidebar, and a live output monitor.
- Local and URL previews show available thumbnails, duration, and estimated
  GPU use and credits before starting. The Lightning estimate uses the
  configurable `ANIDUB_T4_CREDITS_PER_HOUR` planning rate.
- The six stages report activity and provider state, with a cancel control
  and copyable logs. The advanced drawer keeps the two minute idle default.
- The result player switches between Original and Hindi at the same timestamp.
  MP4, English SRT, speaker counts, and sample controls use worker artifacts.
  Compare plays the engine takes; AI Chat shows the settings that changed.
- Existing FastAPI routes and response keys are retained. Job metadata and
  comparison takes are additive; upload still returns `ok`, `path`, and `bytes`.

## Verification

- Restarted `anidub-web.service`; the dashboard and API health returned HTTP 200.
- Full pytest suite: 123 passed, 0 skipped with isolated Gradio test dependencies.
- Chrome: no page overflow at 360, 390, 430, 900, or 1280px in either theme.
  Axe reported zero violations across all four tabs at 390 and 1280px.
- Lowest audited text contrast: 4.57:1 light and 5.01:1 dark. White on
  Crimson: 7.67:1 (5.77:1 on hover). Keyboard tabs and theme persistence passed.
- A local fixture with playable media verified upload, URL previews, live
  states, cancel, copied logs, synced playback, downloads, speaker samples,
  all three takes, and chat updates. CLI help and environment checks passed.
- A public YouTube link returned its duration from the watch page metadata.
  Chrome screenshots are saved under `work/studio-qa/`.

## Provider limits

- Lightning currently reports no teamspace, so Auto uses Kaggle. Provider
  flows were exercised locally; no live GPU render or cancellation was run.
- Kaggle can cancel remotely when it supplies a session ID for the run.
  If unavailable, Studio displays the run link and lets the user stop it there.
- Some links block browser previews or metadata lookup. Those cards show
  what is available. Credit estimates are for planning and may differ from usage.
