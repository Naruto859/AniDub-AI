"""Lightning AI GPU backend: free-CPU setup, T4 dubbing runs, and a hard idle auto-stop.

Design rules that the rest of the code depends on:

* The VPS stays lightweight. ``lightning_sdk`` is the only extra dependency here; no
  torch, no model weights, ever.
* Every Studio session is wrapped in ``try/finally`` so a crash still calls
  ``studio.stop()``. That guard is the last line of defence, not the first.
* While a session is open an :class:`IdleWatchdog` runs on a background thread. If no
  job heartbeats for the configured idle window (default 120s) it stops the Studio,
  so a forgotten tab can never burn GPU credits.
* All collaborators (studio factory, clock, sleeper) are injectable, which is how the
  auto-stop behaviour is tested without a Lightning account.
"""

from __future__ import annotations

import csv
import os
import shlex
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .utils import AniDubError, ascii_safe, ensure_dir, log, read_json, warn, write_json

DEFAULT_IDLE_SECONDS = 120
SETUP_TIMEOUT_SECONDS = 1800
JOB_TIMEOUT_SECONDS = 6 * 3600
STUDIO_READY_TIMEOUT = 900

WORKER_DIR = Path(__file__).resolve().parent.parent / "kaggle_worker"

# Packages installed on the FREE CPU studio. Pinned only where an unpinned release
# would change the cached model interface.
SETUP_PACKAGES: List[str] = [
    "ffmpeg-python",
    "demucs",
    "faster-whisper",
    "chatterbox-tts",
    "voxcpm",
    "omnivoice",
    "pyannote.audio",
    "yt-dlp",
    "torchaudio",
]

VERIFY_IMPORTS = [
    ("demucs", "import demucs"),
    ("faster_whisper", "import faster_whisper"),
    ("chatterbox", "from chatterbox.mtl_tts import ChatterboxMultilingualTTS"),
    ("torchaudio", "import torchaudio"),
]

REMOTE_ROOT = "/teamspace/studios/this_studio/anidub"
REMOTE_WORKERS = REMOTE_ROOT + "/workers"
REMOTE_JOBS = REMOTE_ROOT + "/jobs"


class LightningError(AniDubError):
    """A Lightning-side failure the operator has to act on."""


class LightningAccountError(LightningError):
    """The API key is valid but the account cannot create studios yet."""


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #

def load_keys(env_path: Path | str, csv_path: Path | str) -> List[Dict[str, str]]:
    """Return every usable Lightning key, primary first.

    ``.env`` holds the primary key; ``config/lightning_keys.csv`` allows extra
    accounts (``name,api_key`` per row). The CSV is gitignored and expected to be
    chmod 600, which is checked here so a world-readable key file is reported.
    """
    keys: List[Dict[str, str]] = []
    env_file = Path(env_path)
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            if line.startswith("LIGHTNING_API_KEY="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    keys.append({"name": "primary", "api_key": value})
                break
    extra = Path(csv_path)
    if extra.is_file():
        try:
            mode = extra.stat().st_mode & 0o777
            if mode & 0o077:
                warn("config/lightning_keys.csv should be chmod 600 (mode is %o)" % mode)
        except OSError:
            pass
        with extra.open(newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row.get("api_key") or "").strip()
                if key:
                    keys.append({"name": (row.get("name") or "extra").strip(), "api_key": key})
    seen = set()
    unique: List[Dict[str, str]] = []
    for entry in keys:
        if entry["api_key"] in seen:
            continue
        seen.add(entry["api_key"])
        unique.append(entry)
    if not unique:
        raise LightningAccountError(
            "no Lightning API key: set LIGHTNING_API_KEY in .env or add config/lightning_keys.csv")
    return unique


# --------------------------------------------------------------------------- #
# Idle watchdog
# --------------------------------------------------------------------------- #

class IdleWatchdog:
    """Stop a Studio after ``idle_seconds`` without a heartbeat.

    The watchdog is deliberately dumb: one thread, one timestamp, one callback. It
    fires at most once and is idempotent, so a normal ``stop()`` in the job's
    ``finally`` block and a watchdog fire never double-stop.
    """

    def __init__(self, stop_fn: Callable[[str], None], idle_seconds: int = DEFAULT_IDLE_SECONDS,
                 clock: Callable[[], float] = time.monotonic,
                 interval: float = 1.0, on_stop: Optional[Callable[[str], None]] = None):
        self._stop_fn = stop_fn
        self.idle_seconds = max(1, int(idle_seconds))
        self._clock = clock
        self._interval = max(0.01, float(interval))
        self._on_stop = on_stop
        self._last = self._clock()
        self._fired = False
        self._stopped = False
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    # -- state ------------------------------------------------------------- #
    def touch(self) -> None:
        """Record activity. Called on every job heartbeat (stage progress, log line)."""
        with self._lock:
            self._last = self._clock()

    def idle_for(self) -> float:
        with self._lock:
            return max(0.0, self._clock() - self._last)

    def seconds_left(self) -> int:
        return max(0, int(round(self.idle_seconds - self.idle_for())))

    @property
    def fired(self) -> bool:
        return self._fired

    # -- control ----------------------------------------------------------- #
    def check(self) -> bool:
        """Fire once if the idle window elapsed. Returns True when it fired."""
        with self._lock:
            if self._fired or self._stopped:
                return False
            if self._clock() - self._last < self.idle_seconds:
                return False
            self._fired = True
        reason = "idle for %ds" % self.idle_seconds
        try:
            self._stop_fn(reason)
        finally:
            if self._on_stop is not None:
                try:
                    self._on_stop(reason)
                except Exception:  # noqa: BLE001 - never let the callback kill the watchdog
                    pass
        return True

    def _loop(self) -> None:
        while not self._stopped:
            time.sleep(self._interval)
            if self._stopped:
                return
            self.check()

    def start(self) -> "IdleWatchdog":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="anidub-idle-watchdog",
                                            daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stopped = True
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5)


# --------------------------------------------------------------------------- #
# Studio session
# --------------------------------------------------------------------------- #

def _default_studio_factory(name: str, user: Optional[str], teamspace: Optional[str]):
    try:
        from lightning_sdk import Studio  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise LightningError("lightning-sdk is not installed in this venv: %s" % exc) from exc
    kwargs: Dict[str, Any] = {"name": name, "create_ok": True}
    if user:
        kwargs["user"] = user
    if teamspace:
        kwargs["teamspace"] = teamspace
    try:
        return Studio(**kwargs)
    except ValueError as exc:
        raise LightningAccountError(
            "this Lightning key cannot open a studio (%s). A service-account key only works "
            "after its owner finishes the signup in a browser, which creates the personal "
            "teamspace. Run `anidub lightning-doctor` for the exact state." % ascii_safe(exc)[:120]
        ) from exc


def _machine(kind: str):
    from lightning_sdk import Machine  # type: ignore
    return Machine.CPU if kind == "cpu" else Machine.T4


class LightningSession:
    """One Studio, one lifecycle, one guaranteed stop."""

    def __init__(self, api_key: str, studio_name: str = "anidub-studio",
                 user: Optional[str] = None, teamspace: Optional[str] = None,
                 idle_seconds: int = DEFAULT_IDLE_SECONDS,
                 studio_factory: Optional[Callable[..., Any]] = None,
                 machine_factory: Optional[Callable[[str], Any]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 heartbeat: Optional[Callable[[str], None]] = None):
        self.api_key = api_key
        self.studio_name = studio_name
        self.user = user
        self.teamspace = teamspace
        self.idle_seconds = max(1, int(idle_seconds))
        self._studio_factory = studio_factory or _default_studio_factory
        self._machine_factory = machine_factory or _machine
        self._clock = clock
        self._heartbeat = heartbeat or (lambda _m: None)
        self._studio: Any = None
        self._stop_lock = threading.Lock()
        self._cancelled = threading.Event()
        self._starting = threading.Event()
        self.watchdog: Optional[IdleWatchdog] = None
        self.stop_reason: str = ""

    # -- studio plumbing ---------------------------------------------------- #
    def _open(self) -> Any:
        if self._studio is None:
            os.environ["LIGHTNING_API_KEY"] = self.api_key
            self._studio = self._studio_factory(self.studio_name, self.user, self.teamspace)
        return self._studio

    def _stop_studio(self, reason: str) -> bool:
        with self._stop_lock:
            studio = self._studio
            if studio is None:
                return not self._starting.is_set()
            try:
                studio.stop()
            except Exception:  # noqa: BLE001
                try:
                    stopped = not self._starting.is_set() and str(studio.status).lower().split(".")[-1] == "stopped"
                except Exception:
                    stopped = False
                if not stopped:
                    warn("studio.stop() did not confirm shutdown during " + reason)
                    return False
            self.stop_reason = reason
            self._studio = None
            self._heartbeat("studio stopped (%s)" % reason)
            return True

    def request_cancel(self) -> None:
        self._cancelled.set()
        self._stop_studio("cancelled")

    def _check_cancelled(self) -> None:
        if self._cancelled.is_set():
            raise LightningError("cancelled")

    def start(self, kind: str = "cpu", ready_timeout: int = STUDIO_READY_TIMEOUT,
              sleeper: Callable[[float], None] = time.sleep) -> Any:
        """Start the Studio on ``kind`` (cpu|t4) and arm the idle watchdog."""
        self._starting.set()
        try:
            self._check_cancelled()
            studio = self._open()
            self._check_cancelled()
            self.stop_reason = ""
            studio.start(self._machine_factory(kind))
        finally:
            self._starting.clear()
        deadline = self._clock() + ready_timeout
        while self._clock() < deadline:
            self._check_cancelled()
            status = str(getattr(studio, "status", "") or "").lower()
            if "running" in status:
                break
            sleeper(5)
        else:
            raise LightningError("timed out waiting for the studio")
        self._check_cancelled()
        self.watchdog = IdleWatchdog(lambda reason: self._stop_studio(reason),
                                     idle_seconds=self.idle_seconds, clock=self._clock)
        self.watchdog.start()
        self._heartbeat("studio started on %s" % kind)
        return studio

    def touch(self) -> None:
        if self.watchdog is not None:
            self.watchdog.touch()

    def stop(self) -> bool:
        """Idempotently stop the Studio and report provider confirmation."""
        stopped = self._stop_studio("cancelled" if self._cancelled.is_set() else "job finished")
        if stopped and self.watchdog is not None:
            self.watchdog.stop()
            self.watchdog = None
        return stopped

    def __enter__(self) -> "LightningSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # -- helpers used by the CLI / runner ----------------------------------- #
    def run(self, command: str, timeout: int = JOB_TIMEOUT_SECONDS) -> str:
        return self.run_logged(command, timeout=timeout)

    def run_logged(self, command: str, timeout: int, on_output: Optional[Callable[[str], None]] = None) -> str:
        self._check_cancelled()
        self.touch()
        studio = self._open()
        try:
            studio_api = getattr(studio, "_studio_api", None)
            stream = getattr(studio_api, "run_studio_commands_and_yield", None)
            if stream is not None:
                lines = ""
                for output, exit_code in stream(studio.id, studio.teamspace.id, command,
                                                timeout=timeout, check_interval=1):
                    self._check_cancelled()
                    if output:
                        if on_output:
                            on_output(output)
                        self.touch()
                        lines = (lines + output)[-16000:]
                    if exit_code is not None and (not on_output or "ANIDUB_RUN_EXIT=" in lines):
                        return lines
                raise LightningError("studio command timed out")
            output = str(studio.run(command, timeout=timeout))
            if on_output:
                on_output(output)
            return output
        finally:
            self.touch()

    def upload_folder(self, local: Path, remote: str) -> None:
        self._check_cancelled()
        self.touch()
        self._open().upload_folder(str(local), remote)

    def upload_file(self, local: Path, remote: str) -> None:
        self._check_cancelled()
        self.touch()
        self._open().upload_file(str(local), remote)

    def download_file(self, remote: str, local: Path) -> None:
        self._check_cancelled()
        self.touch()
        ensure_dir(Path(local).parent)
        self._open().download_file(remote, str(local))


# --------------------------------------------------------------------------- #
# Setup + run
# --------------------------------------------------------------------------- #

def setup_command(packages: Optional[List[str]] = None) -> str:
    pkgs = " ".join(packages or SETUP_PACKAGES)
    return ("set -e; python -m pip install -q --upgrade pip; "
            "python -m pip install -q " + pkgs + "; "
            "mkdir -p %s %s %s; echo ANIDUB_SETUP_OK" % (REMOTE_ROOT, REMOTE_WORKERS, REMOTE_JOBS))


def verify_command(checks: Optional[List[tuple]] = None) -> str:
    lines = ["set -e"]
    for name, code in (checks or VERIFY_IMPORTS):
        lines.append('python -c "%s" && echo "OK %s"' % (code, name))
    lines.append("echo ANIDUB_VERIFY_OK")
    return "; ".join(lines)


def run_command(job_id: str, engine: str) -> str:
    location = REMOTE_JOBS + "/" + job_id
    return ("cd %s && ANIDUB_WORKDIR=%s python -u run_pipeline.py %s --tts %s; "
            "echo ANIDUB_RUN_EXIT=$?"
            % tuple(map(shlex.quote, (REMOTE_WORKERS, location + "/run", location, engine))))


def lightning_setup(session: LightningSession, workers: Optional[Path] = None,
                    keep_open: bool = False) -> Dict[str, Any]:
    """Prepare the free CPU studio: install, upload workers, verify imports."""
    worker_dir = Path(workers or WORKER_DIR)
    result: Dict[str, Any] = {"ok": False, "machine": "cpu", "steps": []}
    try:
        session.start("cpu", ready_timeout=STUDIO_READY_TIMEOUT)
        out = session.run(setup_command(), timeout=SETUP_TIMEOUT_SECONDS)
        result["steps"].append({"step": "install", "ok": "ANIDUB_SETUP_OK" in out})
        session.upload_folder(worker_dir, REMOTE_WORKERS)
        result["steps"].append({"step": "upload_workers", "ok": True})
        out = session.run(verify_command(), timeout=SETUP_TIMEOUT_SECONDS)
        result["steps"].append({"step": "verify_imports", "ok": "ANIDUB_VERIFY_OK" in out})
        result["ok"] = all(step["ok"] for step in result["steps"])
    finally:
        if not keep_open or not result["ok"]:
            session.stop()
    result["studio_stopped"] = not (keep_open and result["ok"])
    return result


def run_remote_job(session: LightningSession, job_id: str, engine: str,
                   timeout: int = JOB_TIMEOUT_SECONDS, *, keep_open: bool = False,
                   on_output: Optional[Callable[[str], None]] = None,
                   on_active: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Wake the T4 and run the six-stage pipeline for ``job_id``."""
    result: Dict[str, Any] = {"ok": False, "job_id": job_id, "engine": engine}
    try:
        session.start("t4")
        if on_active:
            on_active()
        command = run_command(job_id, engine)
        out = (session.run_logged(command, timeout, on_output)
               if on_output else session.run(command, timeout=timeout))
        result["output"] = ascii_safe(out)[-4000:]
        result["ok"] = "ANIDUB_RUN_EXIT=0" in out
    finally:
        if not keep_open or not result["ok"]:
            session.stop()
    return result


def account_report(api_key: str, http_get: Optional[Callable[[str, Dict[str, str]], Any]] = None
                   ) -> Dict[str, Any]:
    """Report whether the key can actually create studios.

    A valid key on an unfinished signup resolves to a user with no teamspace, and
    every Studio call then fails with a confusing ValueError. This turns that into a
    single clear verdict.
    """
    import requests  # local import keeps the module importable without network deps

    get = http_get or (lambda url, headers: requests.get(url, headers=headers, timeout=20))
    token = None
    try:
        from lightning_sdk.auth import service_account  # type: ignore
        os.environ["LIGHTNING_API_KEY"] = api_key
        token = service_account.token()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "stage": "token", "error": ascii_safe(exc)[:200],
                "hint": ("Lightning SDK is not usable in this venv: %s"
                         % ascii_safe(exc)[:120])}
    headers = {"Authorization": "Bearer " + (token or "")}
    report: Dict[str, Any] = {"ok": False}
    try:
        who = get("https://platform.lightning.ai/v1/auth/user", headers)
        body = who.json() if hasattr(who, "json") else {}
        report["username"] = body.get("username")
        report["signup_complete"] = bool((body.get("status") or {}).get("completedSignup"))
    except Exception as exc:  # noqa: BLE001
        report["user_error"] = ascii_safe(exc)[:200]
    try:
        mem = get("https://platform.lightning.ai/v1/memberships", headers)
        payload = mem.json() if hasattr(mem, "json") else {}
        report["teamspaces"] = [m.get("name") for m in (payload.get("memberships") or [])]
    except Exception as exc:  # noqa: BLE001
        report["membership_error"] = ascii_safe(exc)[:200]
    report["ok"] = bool(report.get("signup_complete")) and bool(report.get("teamspaces"))
    if not report["ok"]:
        report["hint"] = ("Finish the Lightning AI signup in a browser (accept terms) so a "
                          "personal teamspace exists, then re-run lightning-doctor.")
    return report
