"""One-time: build the persistent python3.12 venv inside the Lightning studio."""
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/AniDub-AI")
from anidub import lightning_runner as lr  # noqa: E402

keys = lr.load_keys(Path("/root/AniDub-AI/.env"), Path("/root/AniDub-AI/config/lightning_keys.csv"))
s = lr.LightningSession(keys[0]["api_key"], studio_name="anidub-studio",
                        teamspace="default-project",
                        teamspace_id="01j9jh0ftk0tmk690bdwvdv0js", idle_seconds=2400)
st = s._open()
# The studio may already be awake on either machine; the venv lives on the
# persistent /teamspace disk, so whichever one is running is fine.
if str(st.status).lower() != "running":
    s.start("cpu")
for _ in range(30):
    if str(st.status).lower() == "running":
        break
    time.sleep(10)
print("status:", st.status, flush=True)
t0 = time.time()
out = s.run(lr.setup_command(), timeout=lr.SETUP_TIMEOUT_SECONDS)
print("setup took %.0fs" % (time.time() - t0), flush=True)
print("SETUP_MARKER:", "ANIDUB_SETUP_OK" in out, flush=True)
print(out[-1500:], flush=True)
ver = s.run(lr.verify_command(), timeout=900)
print("VERIFY_MARKER:", "ANIDUB_VERIFY_OK" in ver, flush=True)
print(ver[-800:], flush=True)
