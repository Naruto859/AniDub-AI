"""Poll a pushed Kaggle kernel until it finishes, then pull the output and verify.

Runs detached from the agent turn so a long free-tier GPU queue never blocks
the conversation. Writes a small JSON status file the agent can read later.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/root/AniDub-AI")
KAGGLE = str(REPO / ".venv/bin/kaggle")
STATUS = REPO / "work/watch_status.json"
OUT_DIR = REPO / "work/watch_out"
DONE_STATES = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED")


def key_env():
    key = ""
    for line in (REPO / "config/kaggle_keys.csv").read_text().splitlines():
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if len(parts) >= 2:
            return {"KAGGLE_USERNAME": parts[0], "KAGGLE_KEY": parts[1],
                    "KAGGLE_API_TOKEN": parts[1]}
    raise SystemExit("no kaggle key found")


def run(cmd, env, timeout=180):
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def write_status(**kw):
    kw["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(kw, indent=1))


def main():
    ref = sys.argv[1] if len(sys.argv) > 1 else "sajaldas6474/anidub-worker"
    env = dict(os.environ)
    env.update(key_env())
    deadline = time.time() + 6 * 3600
    seen_live = False
    time.sleep(120)  # a fresh push reports the previous run's terminal state for a while
    while time.time() < deadline:
        code, out = run([KAGGLE, "kernels", "status", ref], env)
        text = out.strip().splitlines()[-1] if out.strip() else "?"
        state = "UNKNOWN"
        for token in DONE_STATES + ("RUNNING", "QUEUED"):
            if token in text.upper():
                state = token
                break
        write_status(kernel=ref, state=state, raw=text[:200])
        if state in ("RUNNING", "QUEUED"):
            seen_live = True
        if state in DONE_STATES and seen_live:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            code, out = run([KAGGLE, "kernels", "output", ref, "-p", str(OUT_DIR),
                             "--force"], env, timeout=300)
            files = sorted(p.name for p in OUT_DIR.rglob("*") if p.is_file())
            write_status(kernel=ref, state=state, raw=text[:200], output=out[-300:],
                         files=files)
            return
        time.sleep(300)
    write_status(kernel=ref, state="TIMEOUT", raw="gave up after 6h")


if __name__ == "__main__":
    main()
