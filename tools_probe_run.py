"""Probe: can the service-account key run shell commands inside the studio?"""
import base64
import sys
from pathlib import Path

sys.path.insert(0, "/root/AniDub-AI")
from anidub import lightning_runner as lr  # noqa: E402

keys = lr.load_keys(Path("/root/AniDub-AI/.env"), Path("/root/AniDub-AI/config/lightning_keys.csv"))
s = lr.LightningSession(keys[0]["api_key"], studio_name="anidub-studio",
                        teamspace="default-project",
                        teamspace_id="01j9jh0ftk0tmk690bdwvdv0js", idle_seconds=900)
st = s._open()
print("status:", st.status)
out = s.run("python -c 'print(2+2)'; echo SHELL_OK", timeout=120)
print("run ->", str(out).strip()[:200])
src = Path("/root/AniDub-AI/kaggle_worker/common.py").read_bytes()
b64 = base64.b64encode(src).decode()
dest = lr.REMOTE_WORKERS + "/common.py"
cmd = "mkdir -p %s; echo '%s' | base64 -d > %s; wc -c %s" % (
    lr.REMOTE_WORKERS, b64, dest, dest)
out2 = s.run(cmd, timeout=180)
print("write ->", str(out2).strip()[-200:])
out3 = s.run("cd %s && python -c 'import common; print(\"IMPORT_OK\")'" % lr.REMOTE_WORKERS, timeout=180)
print("import ->", str(out3).strip()[-200:])
