"""Probe: wait for the studio, upload worker files, verify, stop."""
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/AniDub-AI")
from anidub import lightning_runner as lr  # noqa: E402

keys = lr.load_keys(Path("/root/AniDub-AI/.env"), Path("/root/AniDub-AI/config/lightning_keys.csv"))
s = lr.LightningSession(keys[0]["api_key"], studio_name="anidub-studio",
                        teamspace="default-project",
                        teamspace_id="01j9jh0ftk0tmk690bdwvdv0js", idle_seconds=900)
st = s._open()
for _ in range(30):
    try:
        if str(st.status).lower() == "running":
            break
    except Exception as exc:  # noqa: BLE001
        print("status err", str(exc)[:80])
    time.sleep(10)
print("status:", st.status)
s.upload_folder(Path("/root/AniDub-AI/kaggle_worker"), lr.REMOTE_WORKERS)
print("UPLOAD_OK")
print(s.run("ls %s" % lr.REMOTE_WORKERS, timeout=120))
st.stop()
print("stopped:", st.status)
