"""Probe: does download_file work for a service-account key?"""
import sys
from pathlib import Path

sys.path.insert(0, "/root/AniDub-AI")
from anidub import lightning_runner as lr  # noqa: E402

keys = lr.load_keys(Path("/root/AniDub-AI/.env"), Path("/root/AniDub-AI/config/lightning_keys.csv"))
s = lr.LightningSession(keys[0]["api_key"], studio_name="anidub-studio",
                        teamspace="default-project",
                        teamspace_id="01j9jh0ftk0tmk690bdwvdv0js", idle_seconds=900)
dest = Path("/root/.hermes/cache/scratch/dl_common.py")
try:
    s.download_file(lr.REMOTE_WORKERS + "/common.py", dest)
    print("DOWNLOAD_OK bytes:", dest.stat().st_size)
except Exception as exc:  # noqa: BLE001
    print("DOWNLOAD_FAIL:", type(exc).__name__, str(exc)[:200])
    # try the shell route: cat the file and rebuild locally
    out = s.run("base64 -w0 %s" % (lr.REMOTE_WORKERS + "/common.py"), timeout=120)
    import base64
    raw = str(out).strip()
    try:
        data = base64.b64decode(raw)
        dest.write_bytes(data)
        print("SHELL_DOWNLOAD_OK bytes:", len(data))
    except Exception as exc2:  # noqa: BLE001
        print("SHELL_DOWNLOAD_FAIL:", str(exc2)[:120])
