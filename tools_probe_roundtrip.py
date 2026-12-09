"""Round-trip probe: push a real 3.5 MB video to the studio and pull it back."""
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/AniDub-AI")
from anidub import lightning_runner as lr  # noqa: E402

SRC = Path("/root/.hermes/cache/documents/native-inputs/3d4c18c73b9ed3883c5423199c2176ecaf6f6e3dd6f8fb283660732259178839/"
           "doc_48693e5d8e76_Rimuru_summons_a_powerful_demon___Funk_sigilo_slowed1080P_HD.mp4")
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

started = time.time()
s.upload_file(SRC, "/teamspace/studios/this_studio/anidub/roundtrip.mp4")
print("pushed in %.1fs" % (time.time() - started), flush=True)

dest = Path("/root/.hermes/cache/scratch/roundtrip_back.mp4")
started = time.time()
s.download_file("/teamspace/studios/this_studio/anidub/roundtrip.mp4", dest)
same = hashlib.sha256(SRC.read_bytes()).hexdigest() == hashlib.sha256(dest.read_bytes()).hexdigest()
print("pulled in %.1fs bytes=%d identical=%s" % (time.time() - started, dest.stat().st_size, same), flush=True)
