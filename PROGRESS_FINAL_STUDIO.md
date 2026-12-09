# AniDub AI Studio final upgrades

Baseline: `1e62377`. Preserve the local settings edit and the working Studio frame polish.

- [x] Read the coding standards, inspect the web app and static UI, and check the live job.
- [x] Add inline media routes and focused Range and path tests.
- [x] Add compute selection and the Colab companion and test job dispatch.
- [x] Replace inline logs with one accessible sheet or drawer.
- [x] Add streamed playback to Studio, Compare, and History.
- [x] Refine the two crimson beams, light palette, and mobile clearance.
- [x] Verify with pytest, HTTP checks, and Playwright in both themes and viewport sizes.
- [x] Commit the implementation (`1d9e856`) and record the results in `STATUS_REPORT.md`.
- [ ] Restart and verify the service when it can restart without losing an active run.

## Resume notes

- The live controller still holds a queued Kaggle job in memory. Check for a terminal state and let it collect the results before restarting the service.
- Existing static assets reload on demand. The new Python routes require a restart; code and HTTP checks used the isolated FastAPI app on loopback.
- Full pytest suite: 133 passed. Existing OpenAPI methods were retained. The isolated app returned `206` and the correct range headers on both inline routes.
- Playwright passed 32 scenes at 390 x 844 and 1440 x 900 across both themes. It checked real media seeks, log controls and updates, compute dispatch, Colab download, and per-run History.
- Final verification and deployment status: `STATUS_REPORT.md`. Captures: `work/cinema-qa/final-studio/final/`.
