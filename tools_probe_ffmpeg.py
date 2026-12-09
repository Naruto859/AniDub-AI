"""Probe: install ffmpeg inside a running studio and prove it works."""
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/AniDub-AI")
from anidub import lightning_runner as lr  # noqa: E402

keys = lr.load_keys(Path("/root/AniDub-AI/.env"), Path("/root/AniDub-AI/config/lightning_keys.csv"))
s = lr.LightningSession(keys[0]["api_key"], studio_name="anidub-studio",
                        teamspace="default-project",
                        teamspace_id="01j9jh0ftk0tmk690bdwvdv0js", idle_seconds=1800)
st = s._open()
for attempt in range(4):
    try:
        s.start("cpu")
        break
    except Exception as exc:  # noqa: BLE001
        print("start attempt %d: %s" % (attempt, str(exc)[:120]), flush=True)
        time.sleep(20)
print("status:", st.status, flush=True)
print("which:", str(s.run("which ffmpeg || echo NO_FFMPEG; which ffprobe || echo NO_FFPROBE", timeout=60)).strip(), flush=True)
out = s.run(
    "if ! command -v ffmpeg >/dev/null; then "
    "(sudo -n apt-get install -y -qq ffmpeg 2>&1 || apt-get install -y -qq ffmpeg 2>&1) | tail -2; fi; "
    "echo ---; which ffmpeg; ffmpeg -version 2>&1 | head -1", timeout=900)
print("install:", str(out).strip()[-500:], flush=True)
