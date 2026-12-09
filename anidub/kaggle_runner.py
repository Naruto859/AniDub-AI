"""Kaggle transport: bundle a job, push dataset + script kernel, poll, fetch outputs.

The VPS is a controller only. Nothing here imports torch or any model library.
Every remote call takes an explicit key so rotation is testable without the network.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, quote, urlsplit

import requests

from .config import Config, KaggleKey
from .utils import (AniDubError, ascii_safe, ensure_dir, human_bytes, log, read_json,
                    run, sha256_file, warn, write_json)

KAGGLE_API = "https://www.kaggle.com/api/v1"
KERNEL_STATUS_DONE = ("complete", "error", "cancelacknowledged", "cancelrequested")
KERNEL_ENUM = ("queued", "running", "complete", "error", "cancelrequested", "cancelacknowledged", "newscript")


class KaggleError(AniDubError):
    """Remote Kaggle failure."""


class KeyPool:
    """Ordered key rotation. Failures are tracked in memory only."""

    def __init__(self, keys: List[KaggleKey]):
        if not keys:
            raise KaggleError(
                "no Kaggle credentials: set KAGGLE_USERNAME/KAGGLE_KEY in .env "
                "or provide config/kaggle_keys.csv"
            )
        self.keys = list(keys)
        self.index = 0
        self.failed: List[str] = []

    def current(self) -> KaggleKey:
        return self.keys[self.index]

    def rotate(self, reason: str = "") -> Optional[KaggleKey]:
        if reason:
            self.failed.append("%s: %s" % (self.current().username, ascii_safe(reason)[:80]))
        self.index += 1
        if self.index >= len(self.keys):
            return None
        warn("rotating Kaggle key to %s" % self.current().username)
        return self.current()

    def __len__(self) -> int:
        return len(self.keys)


def kaggle_binary() -> Optional[str]:
    from .utils import which

    return which("kaggle")


def _cli_env(key: KaggleKey) -> Dict[str, str]:
    """Build a clean credential env for one Kaggle account.

    Kaggle CLI 2.x authenticates with an API token (``KGAT_...``) passed as
    ``KAGGLE_API_TOKEN``; the legacy username/password pair is ignored when a
    cached OAuth token exists in ``~/.kaggle/access_token``, which silently made
    every account look like the cached one. Tokens therefore get their own
    throwaway HOME so no stale credential can win.
    """
    env = dict(os.environ)
    token = (key.api_key or "").strip()
    if token.upper().startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"] = token
        env.pop("KAGGLE_USERNAME", None)
        env.pop("KAGGLE_KEY", None)
        sbx = os.path.join(os.path.expanduser("~"), ".anidub-kaggle", _safe_slug(key.username))
        os.makedirs(sbx, exist_ok=True)
        env["KAGGLE_CONFIG_DIR"] = os.path.join(sbx, ".kaggle")
        env["HOME"] = sbx
        os.makedirs(env["KAGGLE_CONFIG_DIR"], exist_ok=True)
    else:
        env["KAGGLE_USERNAME"] = key.username
        env["KAGGLE_KEY"] = token
        env.setdefault("KAGGLE_CONFIG_DIR", os.path.expanduser("~/.kaggle"))
    return env


def _safe_slug(name: str) -> str:
    keep = [ch if (ch.isalnum() or ch in "-_") else "-" for ch in (name or "account")]
    return "".join(keep).strip("-") or "account"


def _clean_cli_output(text: str) -> str:
    """Drop tqdm progress bars so errors stay readable."""
    keep = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped or "|" in stripped and "%" in stripped:
            continue
        if "it/s" in stripped or "B/s" in stripped:
            continue
        keep.append(stripped)
    return "\n".join(keep[-6:]) or (text or "").strip()[:200]


def _cli(args: List[str], key: KaggleKey, timeout: int = 900) -> subprocess.CompletedProcess:
    binary = kaggle_binary()
    if not binary:
        raise KaggleError(
            "kaggle CLI not found. Install it (pip install kaggle) or use the REST path."
        )
    proc = subprocess.run([binary] + args, capture_output=True, text=True,
                          timeout=timeout, env=_cli_env(key))
    if proc.returncode != 0:
        raise KaggleError(ascii_safe(_clean_cli_output(proc.stderr or proc.stdout))[:300])
    return proc


# ---------------------------------------------------------------------------
# bundle construction
# ---------------------------------------------------------------------------

def build_dataset_dir(job_dir: Path, media: Path, worker_dir: Path,
                      job_config: Dict[str, Any], owner: str, slug: str) -> Path:
    """Assemble the dataset that the kernel reads: worker code + media + config."""
    dataset_dir = ensure_dir(Path(job_dir) / "dataset")
    input_dir = ensure_dir(dataset_dir / "input")
    code_dir = ensure_dir(dataset_dir / "worker")

    target = input_dir / Path(media).name
    if not target.exists() or target.stat().st_size != Path(media).stat().st_size:
        with Path(media).open("rb") as src, target.open("wb") as dst:
            while True:
                block = src.read(1 << 20)
                if not block:
                    break
                dst.write(block)

    for item in sorted(Path(worker_dir).glob("*.py")):
        (code_dir / item.name).write_bytes(item.read_bytes())
    reqs = Path(worker_dir).parent / "requirements-kaggle.txt"
    if reqs.is_file():
        (code_dir / reqs.name).write_bytes(reqs.read_bytes())

    payload = dict(job_config)
    payload["media_filename"] = Path(media).name
    payload["media_sha256"] = sha256_file(target)
    payload["media_bytes"] = target.stat().st_size
    write_json(dataset_dir / "job_config.json", payload)

    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "AniDub job bundle",
            "id": "%s/%s" % (owner, slug),
            "licenses": [{"name": "CC0-1.0"}],
        }, indent=1),
        encoding="utf-8",
    )
    log("dataset bundle ready: %s (%s)" % (dataset_dir, human_bytes(_dir_size(dataset_dir))))
    return dataset_dir


def build_kernel_dir(job_dir: Path, owner: str, slug: str, dataset_slug: str,
                     accelerator: str, enable_internet: bool = True) -> Path:
    """Script kernel whose single code file bootstraps the worker from the dataset."""
    kernel_dir = ensure_dir(Path(job_dir) / "kernel")
    dataset_path = "/kaggle/input/%s" % dataset_slug
    entry = (
        '"""Generated by AniDub-AI. Do not edit: rebuilt on every push."""\n'
        "import json\n"
        "import subprocess\n"
        "import sys\n"
        "from pathlib import Path\n"
        "\n"
        "INPUT = Path('/kaggle/input')\n"
        "houses = sorted(INPUT.rglob('job_config.json')) if INPUT.is_dir() else []\n"
        "if not houses:\n"
        "    raise SystemExit('[bootstrap] job_config.json not found under /kaggle/input')\n"
        "DATASET = houses[0].parent\n"
        "WORKER = DATASET / 'worker'\n"
        "if not (WORKER / 'run_pipeline.py').is_file():\n"
        "    hits = sorted(p.parent for p in DATASET.rglob('run_pipeline.py'))\n"
        "    if not hits:\n"
        "        raise SystemExit('[bootstrap] run_pipeline.py not found under ' + str(DATASET))\n"
        "    WORKER = hits[0]\n"
        "print('[bootstrap] dataset=%s worker=%s' % (DATASET, WORKER), flush=True)\n"
        "REQS = WORKER / 'requirements-kaggle.txt'\n"
        "if not REQS.is_file():\n"
        "    found = sorted(DATASET.rglob('requirements-kaggle.txt'))\n"
        "    REQS = found[0] if found else REQS\n"
        "if REQS.is_file():\n"
        "    print('[bootstrap] installing %s' % REQS, flush=True)\n"
        "    base = [sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir',\n"
        "            '--disable-pip-version-check', '--no-input']\n"
        "    proc = subprocess.run(base + ['-r', str(REQS)])\n"
        "    print('[bootstrap] pip exit=%d' % proc.returncode, flush=True)\n"
        "    if proc.returncode != 0:\n"
        "        wanted = [ln.strip() for ln in REQS.read_text().splitlines()\n"
        "                  if ln.strip() and not ln.strip().startswith('#')]\n"
        "        for spec in wanted:\n"
        "            one = subprocess.run(base + [spec], capture_output=True)\n"
        "            print('[bootstrap] %s exit=%d' % (spec, one.returncode), flush=True)\n"
        "            if one.returncode != 0:\n"
        "                tail = (one.stderr or b'').decode('utf-8', 'replace').strip().splitlines()[-2:]\n"
        "                print('[bootstrap]   %s' % ' | '.join(tail), flush=True)\n"
        "    # One consistent CUDA 12 stack: chatterbox pins torch 2.6 and faster-whisper\n"
        "    # needs cuBLAS 12, which the image cu130 build does not ship.\n"
        "    stack = ['torch==2.6.0', 'torchvision==0.21.0', 'torchaudio==2.6.0']\n"
        "    fix = subprocess.run(base + stack + ['--index-url',\n"
        "                                       'https://download.pytorch.org/whl/cu124'])\n"
        "    print('[bootstrap] torch stack exit=%d' % fix.returncode, flush=True)\n"
        "else:\n"
        "    print('[bootstrap] no requirements file found; using image packages', flush=True)\n"
        "for name in ('torch', 'demucs', 'faster_whisper', 'chatterbox', 'librosa'):\n"
        "    try:\n"
        "        mod = __import__(name)\n"
        "        print('[bootstrap] %s ok %s' % (name, getattr(mod, '__version__', '?')), flush=True)\n"
        "    except Exception as exc:\n"
        "        print('[bootstrap] %s MISSING (%s)' % (name, exc), flush=True)\n"
        "try:\n"
        "    import torch\n"
        "    print('[bootstrap] cuda=%s device=%s' % (torch.cuda.is_available(),\n"
        "          torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'), flush=True)\n"
        "except Exception as exc:\n"
        "    print('[bootstrap] torch check failed: %s' % exc, flush=True)\n"
        "sys.path.insert(0, str(WORKER))\n"
        "\n"
        "import run_pipeline  # noqa: E402\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    cfg = json.loads((DATASET / 'job_config.json').read_text())\n"
        "    raise SystemExit(run_pipeline.main(str(DATASET), cfg))\n"
    )
    (kernel_dir / "main.py").write_text(entry, encoding="utf-8")
    use_gpu = accelerator.strip().lower() not in ("", "cpu", "none")
    meta = {
        "id": "%s/%s" % (owner, slug),
        "title": "AniDub worker",
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": use_gpu,
        "enable_internet": bool(enable_internet),
        "dataset_sources": ["%s/%s" % (owner, dataset_slug)],
        "competition_sources": [],
        "kernel_sources": [],
    }
    if use_gpu:
        meta["machine_shape"] = accelerator
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")
    return kernel_dir


def _dir_size(path: Path) -> int:
    total = 0
    for item in Path(path).rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


# ---------------------------------------------------------------------------
# pushes
# ---------------------------------------------------------------------------

def push_dataset(dataset_dir: Path, key: KaggleKey, update: bool = True) -> str:
    """Create the dataset on first push, then version it on every later push."""
    message = "anidub job %s" % time.strftime("%Y%m%d-%H%M%S")
    if update:
        try:
            proc = _cli(["datasets", "version", "-p", str(dataset_dir), "-m", message,
                         "--dir-mode", "zip"], key)
            return (proc.stdout or "").strip().splitlines()[-1] if proc.stdout else "ok"
        except KaggleError as exc:
            text = str(exc).lower()
            if not any(mark in text for mark in ("404", "403", "not found", "forbidden", "does not exist")):
                raise
            log("dataset version failed (%s); creating it instead" % str(exc)[:80])
    try:
        proc = _cli(["datasets", "create", "-p", str(dataset_dir), "--dir-mode", "zip"], key)
        return (proc.stdout or "").strip().splitlines()[-1] if proc.stdout else "ok"
    except KaggleError as exc:
        text = str(exc).lower()
        if any(mark in text for mark in ("already exist", "409", "conflict", "403", "forbidden")):
            log("dataset already on Kaggle with this exact content; reusing it "
                "(%s)" % str(exc)[:70])
            return "unchanged"
        raise


def push_kernel(kernel_dir: Path, key: KaggleKey) -> str:
    proc = _cli(["kernels", "push", "-p", str(kernel_dir)], key)
    return (proc.stdout or "").strip()


def kernel_status(owner: str, slug: str, key: KaggleKey) -> Dict[str, Any]:
    """Status via CLI when available, REST otherwise."""
    if kaggle_binary():
        try:
            proc = _cli(["kernels", "status", "%s/%s" % (owner, slug)], key)
            text = ascii_safe(proc.stdout).strip()
            lowered = text.lower()
            state = "unknown"
            for candidate in KERNEL_STATUS_DONE + ("running", "queued", "pending"):
                if candidate in lowered:
                    state = candidate
                    break
            return {"status": text or state, "state": state, "raw": text}
        except (KaggleError, subprocess.TimeoutExpired) as exc:
            warn("kaggle status via CLI failed: %s" % exc)
    return _rest_status(owner, slug, key)


def _rest_status(owner: str, slug: str, key: KaggleKey) -> Dict[str, Any]:
    import urllib.error
    import urllib.request

    url = "%s/kernels/%s/%s" % (KAGGLE_API, owner, slug)
    token = base64.b64encode(("%s:%s" % (key.username, key.api_key)).encode()).decode()
    request = urllib.request.Request(url, headers={"Authorization": "Basic " + token,
                                                   "User-Agent": "AniDub-AI/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise KaggleError("kaggle status HTTP %s" % exc.code) from exc
    except Exception as exc:  # noqa: BLE001
        raise KaggleError("kaggle status failed: %s" % ascii_safe(exc)[:120]) from exc
    status = data.get("status") or data.get("lastRunTime") or "unknown"
    state = "complete" if str(status).lower().startswith("complete") else str(status).lower()
    return {"status": status, "state": state, "raw": data}


def download_output(owner: str, slug: str, dest: Path, key: KaggleKey, studio: bool = False) -> Path:
    """Fetch kernel outputs into `dest` and return the directory."""
    ensure_dir(dest)
    if kaggle_binary():
        args = ["kernels", "output", "%s/%s" % (owner, slug), "-p", str(dest)]
        if studio:
            args.extend(["--page-size", "100", "--file-pattern", r"(?:^|/)final/"])
        _cli(args, key, timeout=3600)
        if studio:
            # Kaggle CLI can save the raw run log alongside the files.
            for path in dest.glob("*.log"):
                path.unlink()
        return dest
    raise KaggleError("kaggle CLI is required to download kernel output")


@dataclass(frozen=True)
class KernelRun:
    owner: str
    slug: str
    version: str = ""
    session_id: Optional[int] = None

    @classmethod
    def from_receipt(cls, receipt: dict) -> "KernelRun":
        output = str(receipt.get("kernel_push") or "")
        version = re.search(r"Kernel version (\d+) successfully", output, re.I)
        url = re.search(r"https://www\.kaggle\.com/[^\s]+", output)
        args = parse_qs(urlsplit(url[0]).query) if url else {}
        session = args.get("scriptSessionId", args.get("kernelSessionId", [""]))[0]
        return cls(receipt["owner"], receipt["kernel"], version[1] if version else "",
                   int(session) if session.isdecimal() else None)

    @property
    def handle(self) -> str:
        return self.slug + ("/" + self.version if self.version else "")

    @property
    def url(self) -> str:
        path = "https://www.kaggle.com/code/" + quote(self.owner, safe="") + "/" + quote(self.slug, safe="")
        return path + ("/versions/" + self.version if self.version else "")

    @property
    def status_args(self) -> dict:
        data = {"userName": self.owner, "kernelSlug": self.slug}
        if self.version:
            data["versionLabel"] = "v" + self.version
        return data


def _credentials(key: KaggleKey) -> dict:
    if key.api_key.upper().startswith("KGAT_"):
        return {"headers": {"Authorization": "Bearer " + key.api_key}}
    return {"auth": (key.username, key.api_key)}


def _kernel_rpc(method: str, data: dict, key: KaggleKey) -> dict:
    url = "https://api.kaggle.com/v1/kernels.KernelsApiService/" + method
    try:
        response = requests.post(url, json=data, timeout=(4, 6), **_credentials(key))
        response.raise_for_status()
        body = response.json()
    except (ValueError, requests.RequestException):
        raise KaggleError("Kaggle " + method + " was unavailable") from None
    if not isinstance(body, dict) or body.get("errorMessage") or str(body.get("code", "")).startswith(("4", "5")):
        raise KaggleError("Kaggle " + method + " did not confirm the request")
    return body


def web_run_status(run: KernelRun, key: KaggleKey) -> dict:
    try:
        data = _kernel_rpc("GetKernelSessionStatus", run.status_args, key)
    except KaggleError:
        try:
            result = _cli(["kernels", "status", run.owner + "/" + run.handle], key, timeout=8)
        except (KaggleError, subprocess.TimeoutExpired):
            return {"state": "unknown"}
        display = re.sub("[^a-z]", "", str(result.stdout).lower())
        status = next((name for name in KERNEL_ENUM if name in display), "unknown")
        return {"state": status}
    raw = str(data.get("status", "unknown")).lower()
    status = KERNEL_ENUM[int(raw)] if raw in ("0", "1", "2", "3", "4", "5", "6") else re.sub("[^a-z]", "", raw)
    return {"state": status.removeprefix("kernelworkerstatus"),
            "session_id": data.get("kernelSessionId") or data.get("sessionId")}


def cancel_run(run: KernelRun, key: KaggleKey, session_id: Optional[int] = None) -> None:
    """Cancel a known session; preserve the notebook and other versions."""
    identity = run.session_id or session_id
    if not run.version or not str(identity or "").isdecimal():
        raise KaggleError("Kaggle did not supply a cancellable session ID")
    _kernel_rpc("CancelKernelSession", {"kernelSessionId": int(identity)}, key)


def follow_logs(run: KernelRun, key: KaggleKey, stop: Event, emit: Callable[[str], None]) -> None:
    """Read the provider's live log while status and cancellation are polled separately."""
    if not run.version:
        return
    url = "https://api.kaggle.com/v1/kernels/logs/stream/%s/%s" % (
        quote(run.owner, safe=""), quote(run.slug, safe=""))
    credentials = _credentials(key)
    headers = {**credentials.pop("headers", {}), "Accept": "text/event-stream, */*"}
    consumed = 0
    while not stop.is_set():
        try:
            with requests.get(url, params={"versionLabel": "v" + run.version}, stream=True,
                              headers=headers, timeout=(5, 14), **credentials) as response:
                response.raise_for_status()
                if "text/event-stream" not in response.headers.get("Content-Type", ""):
                    if stop.wait(4):
                        return
                    continue
                index = 0
                for line in response.iter_lines(chunk_size=256):
                    if stop.is_set():
                        return
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"END_OF_LOG":
                        return
                    index += 1
                    if index <= consumed:
                        continue
                    consumed = index
                    try:
                        event = json.loads(data)
                    except (ValueError, UnicodeError):
                        continue
                    if isinstance(event, dict) and event.get("data"):
                        emit(event["data"])
        except requests.RequestException:
            pass
        stop.wait(4)


# ---------------------------------------------------------------------------
# job orchestration
# ---------------------------------------------------------------------------

_OWNER_CACHE: Dict[str, str] = {}


def key_owner(key: KaggleKey, timeout: int = 120) -> str:
    """Ask Kaggle which account this key belongs to.

    The username column in a keys CSV is only a label: a token can belong to a
    different account, and datasets can only be created under the real owner.
    """
    cached = _OWNER_CACHE.get(key.api_key)
    if cached:
        return cached
    try:
        proc = _cli(["datasets", "list", "-m", "--page-size", "1", "--csv"], key, timeout)
    except (KaggleError, subprocess.TimeoutExpired):
        return key.username
    rows = [row for row in (proc.stdout or "").splitlines() if row.strip()]
    if len(rows) >= 2:
        ref = rows[1].split(",")[0].strip()
        if "/" in ref:
            owner = ref.split("/")[0].strip()
            if owner:
                _OWNER_CACHE[key.api_key] = owner
                return owner
    return key.username


def submit_job(cfg: Config, job_dir: Path, media: Path, worker_dir: Path,
               job_config: Dict[str, Any], pool: Optional[KeyPool] = None,
               before_push: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Push dataset + kernel for one job. Returns a receipt dict."""
    pool = pool or KeyPool(cfg.keys)
    owner = (cfg.get("KAGGLE_OWNER") or "").strip() or key_owner(pool.current())
    slug = (cfg.get("KAGGLE_KERNEL_SLUG") or "anidub-worker").strip()
    dataset_slug = (cfg.get("KAGGLE_DATASET_SLUG") or "anidub-jobs").strip()
    accelerator = (cfg.get("KAGGLE_ACCELERATOR") or "NvidiaTeslaT4").strip()

    dataset_dir = build_dataset_dir(job_dir, media, worker_dir, job_config, owner, dataset_slug)
    kernel_dir = build_kernel_dir(job_dir, owner, slug, dataset_slug, accelerator)

    receipt: Dict[str, Any] = {"owner": owner, "kernel": slug, "dataset": dataset_slug,
                               "dataset_push": "", "kernel_push": "", "pushed_at": time.time()}
    while True:
        key = pool.current()
        try:
            if before_push:
                before_push()
            receipt["dataset_push"] = push_dataset(dataset_dir, key, update=True)
            if before_push:
                before_push()
            receipt["kernel_push"] = push_kernel(kernel_dir, key)
            break
        except (KaggleError, subprocess.TimeoutExpired) as exc:
            if pool.rotate(str(exc)) is None:
                raise KaggleError("all Kaggle keys failed; last error: %s" % ascii_safe(exc)[:200])
    write_json(Path(job_dir) / "receipt.json", receipt)
    log("pushed kernel %s/%s" % (owner, slug))
    return receipt


def wait_for_job(cfg: Config, owner: str, slug: str, pool: KeyPool,
                 poll_seconds: int = 60, deadline_seconds: Optional[int] = None) -> Dict[str, Any]:
    """Poll until the kernel reaches a terminal state or the deadline passes."""
    deadline = time.time() + (deadline_seconds if deadline_seconds is not None
                              else cfg.get_int("KAGGLE_TIMEOUT_SECONDS", 43200))
    queued_since: Optional[float] = None
    queue_notice_at = 900.0
    accelerator = (cfg.get("KAGGLE_ACCELERATOR") or "").strip() or "unspecified"
    while time.time() < deadline:
        try:
            status = kernel_status(owner, slug, pool.current())
        except KaggleError as exc:
            warn("status poll failed: %s" % exc)
            status = {"state": "unknown", "status": "poll-error"}
        state = str(status.get("state") or "unknown").lower()
        log("kernel state: %s" % state)
        if state.startswith("complete"):
            return status
        if state in ("error", "cancelacknowledged"):
            raise KaggleError("kernel finished in state %s" % state)
        # A kernel can sit queued for a day without ever failing, which looks exactly
        # like a broken pipeline. Say why once the wait stops being normal.
        if state.startswith("queued"):
            queued_since = queued_since or time.time()
            waited = time.time() - queued_since
            if waited >= queue_notice_at:
                warn("kernel still queued after %d min (accelerator=%s): Kaggle is either "
                     "out of free GPU capacity for this machine shape or the account has "
                     "used its weekly GPU quota, which resets on Saturday 00:00 UTC. A CPU "
                     "kernel in the same account starting normally confirms it is the GPU "
                     "queue and not the credentials or the dataset."
                     % (int(waited // 60), accelerator))
                queue_notice_at = waited + 900.0
        else:
            queued_since = None
            queue_notice_at = 900.0
        time.sleep(max(15, poll_seconds))
    raise KaggleError("kernel did not finish before the deadline")
