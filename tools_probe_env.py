"""Probe: which python does the studio shell use, and is demucs importable there?"""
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
s.start("t4")
print("status:", st.status, flush=True)
cmd = ("echo PY=$(command -v python); echo PY3=$(command -v python3); "
       "python -c 'import sys;print(\"EXE\", sys.executable, sys.version.split()[0])'; "
       "python -c 'import demucs, demucs.separate;print(\"DEMUCS_OK\", demucs.__version__)' 2>&1 | tail -2; "
       "python -m pip -V; ls -d /teamspace/studios/this_studio/.venv 2>/dev/null || echo NO_STUDIO_VENV")
print(str(s.run(cmd, timeout=180)).strip()[:1200], flush=True)
