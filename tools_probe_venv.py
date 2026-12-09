"""Probe: can we build a persistent python3.12 venv under /teamspace?"""
import sys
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
cmd = ("df -h /teamspace | tail -1; "
       "/usr/bin/python3.12 -m venv /teamspace/studios/this_studio/anidub/.venv 2>&1 | tail -3; "
       "echo VENV_RC=$?; "
       "if [ -x /teamspace/studios/this_studio/anidub/.venv/bin/python ]; then "
       "/teamspace/studios/this_studio/anidub/.venv/bin/python -V; "
       "/teamspace/studios/this_studio/anidub/.venv/bin/python -m pip -V; else echo NO_VENV_BIN; fi")
print(str(s.run(cmd, timeout=300)).strip()[:1200], flush=True)
