# AniDub Studio UI polish checkpoint

Started: 2026-12-09
Baseline: 9188aa8
Scope: static frontend and the two reports requested in the brief.

## Phases

- [x] Phase 1: Removed the hero, card numbers, and subtitles; tightened the
  working controls and gave Compare, AI Chat, and History one compact header each.
- [x] Phase 2: Added the forest canvas, diagonal crimson lighting, glass
  surfaces, and top edge highlights. Retuned the light palette and theme fade.
- [x] Phase 3: Made Standby one row with a log toggle, revealed the six stages
  and telemetry during work, and gated the player on a finished MP4.
- [x] Phase 4: Added keyboard operable language pills, five filled faders,
  a Max Segments stepper, and a custom reduced motion switch.
- [x] Phase 5: Completed both browser passes, the full test suite, and live
  HTTP and API checks. The service is already serving the updated static files.
- [ ] Restart `anidub-web.service` when the current run is closed and its
  results have been saved, then recheck `/` and `/api/health`.

## First browser pass

- Playwright at 390 x 844: Start Dubbing ends at y=473 and the fixed nav
  begins at y=782 in both themes. Idle Pipeline is 56px high.
- First captures and reference comparison prompted a lower crimson light
  angle on phones, tighter advanced controls, and a stronger active stage.
- Pytest: 123 passed. First axe pass: 0 violations across 20 scenes.

## Final verification

- 123 pytest tests passed with no skips. JavaScript syntax, Python syntax,
  CLI checks, and ASCII checks passed.
- Axe found zero violations across 23 scenes. Chrome found no horizontal
  overflow from 320px through 1280px in either theme.
- Browser fixtures covered all eight settings, upload and URL preview, logs,
  start and cancel, both playback tracks, exported file bytes, speaker samples,
  Compare, AI Chat, and History. See `work/cinema-qa/ui-polish/final/`.
- Live `/` and `/api/health` returned HTTP 200. OpenAPI SHA-256 matched baseline:
  `ee9dd33ce28f584a0fd0580d9d11dbf453512248d79ed5f88559d2666ca7ecd9`.
- At 08:26 IST on December 9, the service was still tracking a queued Kaggle
  run. Its controller keeps job state in memory. Restarting now would stop
  result collection. Preserve the local edit in `config/settings.json`.
