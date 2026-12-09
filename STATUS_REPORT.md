# AniDub AI Studio final upgrades

Implementation: `1d9e856`

Dashboard: http://100.79.64.124:8797

## Changes

| Files | Changes |
| --- | --- |
| `anidub/web/app.py`, `anidub/jobs.py` | Added inline byte ranges, the Colab notebook download, run history for the current service session, and access to all retained log lines. Kept the existing download URLs and job response fields. |
| `index.html`, `studio.js`, `compute.js`, `source.js` | Added saved compute selection and a download-only Colab companion. Job requests still default to Auto. |
| `playback.js`, `history.js`, `logs.js` | Added inline streaming in Studio, Compare, and History and a shared logs sheet or drawer with per-run logs. |
| `studio.css`, `theme.js` | Added two parallel crimson beams, frosted ivory cards, stronger forest tones, and tighter mobile clearance. |
| `tests/test_studio_media.py` | Covered Range and HEAD responses, file containment, backend dispatch, Colab availability, and per-run logs and history. |

## Verification

- Pytest: 133 passed. Python and JavaScript syntax, ASCII, and CLI checks passed.
- Isolated FastAPI: inline stream and per-take HEAD requests returned `206` with `Accept-Ranges`, `Content-Range`, and correct lengths. All 14 previous OpenAPI methods were retained.
- Playwright: 32 scenes at 390 x 844 and 1440 x 900 across both themes, plus final palette rechecks. No console errors, horizontal overflow, or axe violations. Verified real seeking, Original/Hindi sync, MP4 and notebook downloads, provider dispatch, modal focus and dismissal, live log scroll and copy, and History playback.
- Screenshots and browser results: `work/cinema-qa/final-studio/final/`.

## Live service

- `/` and `/api/health` returned HTTP 200. `anidub-web.service` is active; the last 50 journal entries had zero errors. The updated frontend can open the logs sheet against the running API.
- Restart pending: the service still tracks a queued Kaggle job in memory. Restarting would stop its watcher before result collection. The new Python routes were verified in isolation and will go live after the restart.
