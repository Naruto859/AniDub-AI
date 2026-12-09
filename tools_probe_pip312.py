"""Probe: give the 3.12 venv a working pip and prove it installs."""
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
vp = "/teamspace/studios/this_studio/anidub/.venv/bin/python"
cmd = ("set +e; "
       "sudo -n apt-get install -y -qq python3.12-venv >/dev/null 2>&1 || apt-get install -y -qq python3.12-venv >/dev/null 2>&1; "
       "rm -rf /teamspace/studios/this_studio/anidub/.venv; "
       "/usr/bin/python3.12 -m venv /teamspace/studios/this_studio/anidub/.venv; "
       "VP=/teamspace/studios/this_studio/anidub/.venv/bin/python; "
       "$VP -V; $VP -m pip -V || $VP -m ensurepip --upgrade; "
       "$VP -m pip install -q --upgrade pip setuptools wheel 2>&1 | tail -2; "
       "$VP -m pip -V; "
       "$VP -m pip install -q 'packaging' 2>&1 | tail -2; $VP -c 'import packaging;print(\"PKG_OK\")'")
print(str(s.run(cmd, timeout=400)).strip()[:1500], flush=True)
