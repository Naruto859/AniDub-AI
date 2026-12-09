"""Probe: how large a base64 command can run() carry in one call?"""
import base64
import os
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
for _ in range(24):
    if str(st.status).lower() == "running":
        break
    time.sleep(10)
print("status:", st.status, flush=True)

for size in (120_000, 240_000, 480_000):
    blob = os.urandom(size)
    b64 = base64.b64encode(blob).decode()
    dest = "/teamspace/studios/this_studio/anidub/chunk_%d.bin" % size
    t0 = time.time()
    try:
        s.run("printf '%%s' %s | base64 -d > %s" % (b64, dest), timeout=240)
        got = str(s.run("wc -c < %s" % dest, timeout=60)).strip().split()[-1]
        print("size %d -> remote %s bytes in %.1fs (cmd chars %d)"
              % (size, got, time.time() - t0, len(b64)), flush=True)
    except Exception as exc:  # noqa: BLE001
        print("size %d FAILED after %.1fs: %s" % (size, time.time() - t0, str(exc)[:120]), flush=True)
