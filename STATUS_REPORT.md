# AniDub AI Studio UI Polish

Date: 2026-12-09

Live: http://100.79.64.124:8797

## Changes

| Static files | Change |
| --- | --- |
| `index.html`, `studio.css`, `theme.js` | Removed the reel banner and numbered badges. Compacted the controls and tab headers, added forest glass and a diagonal crimson light cut, and refined the sage ivory theme. |
| `controls.js` | Added keyboard operable language pills, five filled faders, and a Max Segments stepper. All eight settings keys and values use the existing API. |
| `studio.js`, `playback.js` | Collapsed Standby to one row with a log toggle. Active runs show six stages, elapsed time, and GPU state. Finished renders reveal synced Original/Hindi playback, downloads, and speakers. |
| `source.js`, `spectrum.js` | Updated the frontend module cache tag. |

## Verification

- Pytest: 123 passed, 0 skipped. JavaScript and Python syntax, CLI help,
  environment, and ASCII checks passed.
- Playwright: no horizontal overflow at 320, 360, 390, 430, 768, 900, 1024,
  or 1280px in either theme. At 390 x 844, Start Dubbing ends at y=473,
  above the fixed nav at y=782. Idle Pipeline is 56px high.
- Axe: 0 violations in 23 scenes. Lowest measured text contrast was 5.08:1
  in dark and 4.58:1 in light. The reference and first browser pass prompted
  clearer lighting on mobile, larger status text, and a stronger active step.
- The Vercel review covered focus, hit areas, responsive layout, and motion.
  Impeccable's source scan flagged the specified fonts, the light wash, and
  loading sweeps. The sweeps carry no text and stop under reduced motion.
- Fixtures verified upload and URL previews, the settings payloads, start and
  cancel, logs, A/B sync and captions, both downloads, speaker samples,
  Compare, AI Chat, History, and both reduced motion preferences. The MP4 and
  SRT downloads matched the fixture bytes.
- `anidub-web.service` is active; `/` and `/api/health` returned HTTP 200,
  and health reported `ok: true`. The OpenAPI hash matches the baseline.
  Restart is pending: the service is tracking a queued Kaggle job in memory
  and is already serving the new frontend.

## Screenshots

Files are in `work/cinema-qa/ui-polish/final/`.

| View | Captures |
| --- | --- |
| Mobile, 390 x 844 | `mobile-dark.png`, `mobile-light.png` |
| Advanced Settings | `mobile-dark-advanced.png`, `mobile-light-advanced.png` |
| AI Chat | `mobile-dark-chat.png`, `mobile-light-chat.png` |
| Desktop, 1280 x 800 | `desktop-dark.png`, `desktop-light.png` |
| Pipeline and results | `processing-dark.png`, `processing-mobile.png`, `gpu-waking.png`, `finished-dark.png`, `finished-mobile.png`, `comparison-playback.png` |
| Reference and live check | `reference-comparison.png`, `live-studio-mobile.png` |
