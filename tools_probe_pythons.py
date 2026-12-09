"""Probe: which python interpreters exist on the studio, and does one have torch wheels?"""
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
cmd = ("for p in python3.10 python3.11 python3.12 python3.13 python3.14 /usr/bin/python3; do "
       "if command -v $p >/dev/null 2>&1; then echo \"$p -> $($p -V 2>&1)\"; fi; done; "
       "echo '--- conda envs ---'; ls /home/zeus/miniconda3/envs 2>/dev/null; "
       "echo '--- torch check on 3.12 if present ---'; "
       "command -v python3.12 >/dev/null && python3.12 -c 'import torch;print(\"TORCH\",torch.__version__)' 2>&1 | tail -1")
print(str(s.run(cmd, timeout=240)).strip()[:1500], flush=True)
