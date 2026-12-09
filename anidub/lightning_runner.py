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

import contextlib
import csv
import os
import shlex
import shutil
import tempfile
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

# The Studio's default interpreter is a conda env (python 3.14) that lags the wheels
# torch/whisper/chatterbox need, and it lives outside /teamspace, so anything installed
# into it vanishes when the Studio wakes on different hardware (CPU setup -> T4 run).
# A venv on the persistent studio disk fixes both: real 3.12 wheels, and one install
# that survives the CPU -> GPU handoff.
REMOTE_VENV = REMOTE_ROOT + "/.venv"
REMOTE_PY = REMOTE_VENV + "/bin/python"
BASE_PYTHON = "/usr/bin/python3.12"

# Heavy but essential: the pipeline cannot start without these.
# numpy is installed FIRST and pinned: several of these packages cap numpy<2, and on
# python 3.12 an old numpy has no wheel, so pip falls back to an sdist whose build
# dies on "module 'pkgutil' has no attribute 'ImpImporter'" (setuptools' legacy
# pkg_resources). 1.26.4 is the last wheeled release that still satisfies numpy<2.
NUMPY_PIN = "numpy==1.26.4"

# torch comes from plain PyPI (the cu132 build works on this image); the NCCL symbol
# mismatch is healed right after the install, see setup_command.
# chatterbox-tts 0.1.7 hard-pins torch==2.6.0 / torchaudio==2.6.0 and numpy<2, so an
# unconstrained resolve upgrades torch to 2.15 and every engine import then breaks.
TORCH_PACKAGES = "torch==2.6.0 torchaudio==2.6.0"

REQUIRED_PACKAGES: List[str] = [
    "demucs",
    "faster-whisper",
    # 0.1.7 installs clean on py3.12; 0.1.3 pins pkuseg==0.0.25, whose C extension
    # cannot be built on 3.12 ("Failed building wheel for pkuseg"), so an unpinned
    # resolve silently walks backwards into a broken build.
    "chatterbox-tts==0.1.7",
    "librosa",
    "pydub",
    "soundfile",
    "scikit-learn",
]

# The three voice engines disagree about transformers: chatterbox and voxcpm import
# `huggingface_hub.is_offline_mode`, which transformers 5.x no longer provides, while
# omnivoice needs `HiggsAudioV2TokenizerModel`, which only transformers 5.3+ has.
# One interpreter therefore cannot host all three (measured, not assumed).
# chatterbox + voxcpm share this pinned set; omnivoice is deliberately absent.
TRANSFORMERS_PIN = '"transformers==4.46.3" "huggingface_hub==0.24.7" "tokenizers==0.20.3"'

# Optional packages: a failure here only removes one side-by-side take, it must not
# abort setup (and therefore the whole job).
OPTIONAL_PACKAGES: List[str] = [
    "voxcpm",
    "yt-dlp",
    "ffmpeg-python",
]
# Installed with --no-deps: voxcpm's own requirements pull numpy 2 / torch 2.15 and
# silently downgrade the pair chatterbox needs. pyannote.audio is absent on purpose -
# it demands torch>=2.8, which would break chatterbox the same way.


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

def teamspace_from_id(teamspace_id: str):
    """Build a Teamspace object straight from its project id.

    A service-account key gets HTTP 403 on the organization and user directory
    endpoints, so the SDK cannot translate an "owner/teamspace" name into an
    owner id and reports the teamspace as missing even when it exists. The
    projects API answers that same key, so resolving by id restores studio
    access without asking for a personal key.
    """
    from lightning_sdk import Teamspace  # type: ignore
    from lightning_sdk.api import TeamspaceApi  # type: ignore

    api = TeamspaceApi()
    project = api._get_teamspace_by_id(teamspace_id)
    ts = Teamspace.__new__(Teamspace)
    ts._teamspace_api = api
    ts._cloud_account_api = None
    ts._teamspace = project
    ts._owner = None
    return ts


UPLOAD_SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", ".git", ".pytest_cache"}
UPLOAD_SKIP_SUFFIXES = {".pyc", ".pyo", ".DS_Store", ".swp"}


def slim_upload_tree(local: Path) -> Path:
    """Copy only shippable files into a scratch dir before uploading to a studio.

    Lightning answers a bare 'Status code: 4' for entries it cannot take, and a
    local __pycache__ full of cpython-314 bytecode aborted every studio job before
    the pipeline started. Stripping bytecode caches and VCS scratch keeps the
    upload to source files only.
    """
    local = Path(local)
    stage = Path(tempfile.mkdtemp(prefix="anidub-upload-"))
    root = stage / local.name
    for path in local.rglob("*"):
        if any(part in UPLOAD_SKIP_DIRS for part in path.parts):
            continue
        if path.is_dir() or path.suffix in UPLOAD_SKIP_SUFFIXES:
            continue
        target = root / path.relative_to(local)
        ensure_dir(target.parent)
        shutil.copy2(path, target)
    return root


def _default_studio_factory(name: str, user: Optional[str], teamspace: Optional[str],
                            teamspace_id: Optional[str] = None):
    try:
        from lightning_sdk import Studio  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise LightningError("lightning-sdk is not installed in this venv: %s" % exc) from exc
    kwargs: Dict[str, Any] = {"name": name, "create_ok": True}
    if user:
        kwargs["user"] = user
    if teamspace_id:
        kwargs["teamspace"] = teamspace_from_id(teamspace_id)
    elif teamspace:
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
                 teamspace_id: Optional[str] = None,
                 idle_seconds: int = DEFAULT_IDLE_SECONDS,
                 studio_factory: Optional[Callable[..., Any]] = None,
                 machine_factory: Optional[Callable[[str], Any]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 heartbeat: Optional[Callable[[str], None]] = None):
        self.api_key = api_key
        self.studio_name = studio_name
        self.user = user
        self.teamspace = teamspace
        self.teamspace_id = teamspace_id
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
            self._studio = self._studio_factory(self.studio_name, self.user, self.teamspace,
                                                teamspace_id=self.teamspace_id)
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
            machine = self._machine_factory(kind)
            try:
                studio.start(machine)
            except Exception as exc:  # noqa: BLE001
                # Lightning refuses `start` when the Studio is already awake on another
                # machine ("already running on T4"). Switch instead of failing the job;
                # a previous run, a probe, or a crash can leave it awake.
                if "already running" in str(exc).lower() and hasattr(studio, "switch_machine"):
                    studio.switch_machine(machine)
                else:
                    # A stop() issued seconds earlier leaves the instance transitioning
                    # (STOPPING -> Pending); Lightning then answers every start with
                    # "failed to start (... STOPPING)" or "Cannot start a Studio that is
                    # not stopped ... is Pending". Wait out the transition and retry
                    # instead of failing the job.
                    last: Optional[BaseException] = exc
                    for attempt in range(5):
                        sleeper(15 * (attempt + 1))
                        try:
                            studio.start(machine)
                            last = None
                            break
                        except Exception as retry_exc:  # noqa: BLE001
                            last = retry_exc
                            if "already running" in str(retry_exc).lower() and \
                                    hasattr(studio, "switch_machine"):
                                try:
                                    studio.switch_machine(machine)
                                    last = None
                                    break
                                except Exception as switch_exc:  # noqa: BLE001
                                    last = switch_exc
                    if last is not None:
                        raise last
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
    @contextlib.contextmanager
    def _keepalive(self, interval: float = 30.0):
        """Hold the idle watchdog off while a blocking call produces no output.

        `pip install` and the base64 uploads can run for minutes in complete silence,
        and the watchdog reads silence as "nobody is using this GPU" and stops the
        Studio mid-transfer (observed: "studio stopped (idle for 120s)" during setup,
        then every following API call answers 403 because the machine is gone).
        """
        stop = threading.Event()

        def beat() -> None:
            while not stop.wait(interval):
                try:
                    self.touch()
                except Exception:  # noqa: BLE001 - a heartbeat must never raise
                    return

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=2)

    def run(self, command: str, timeout: int = JOB_TIMEOUT_SECONDS) -> str:
        return self.run_logged(command, timeout=timeout)

    def run_logged(self, command: str, timeout: int, on_output: Optional[Callable[[str], None]] = None,
                   keep_chars: Optional[int] = 16000) -> str:
        self._check_cancelled()
        self.touch()
        studio = self._open()
        with self._keepalive():
            return self._run_logged_locked(studio, command, timeout, on_output, keep_chars)

    def _run_logged_locked(self, studio: Any, command: str, timeout: int,
                           on_output: Optional[Callable[[str], None]],
                           keep_chars: Optional[int]) -> str:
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
                        lines = (lines + output)[-keep_chars:] if keep_chars else lines + output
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
        slim = slim_upload_tree(Path(local))
        try:
            with self._keepalive():
                try:
                    self._open().upload_folder(str(slim), remote)
                    return
                except Exception as exc:  # noqa: BLE001 - fall back to the shell path
                    log("lightning: native upload refused (%s), writing files over the shell"
                        % ascii_safe(exc)[:120])
                for path in sorted(slim.rglob("*")):
                    if path.is_file():
                        self._push_file(path, remote.rstrip("/") + "/"
                                        + path.relative_to(slim).as_posix())
        finally:
            shutil.rmtree(slim.parent, ignore_errors=True)

    def upload_file(self, local: Path, remote: str) -> None:
        self._check_cancelled()
        self.touch()
        with self._keepalive():
            try:
                self._open().upload_file(str(local), remote)
                return
            except Exception as exc:  # noqa: BLE001 - fall back to the shell path
                log("lightning: native file upload refused (%s), writing over the shell"
                    % ascii_safe(exc)[:120])
            self._push_file(Path(local), remote)

    def _push_file(self, local: Path, remote: str) -> None:
        """Write one local file into the studio through base64 over run().

        The blobs endpoint that Studio.upload_file uses declares no authorization
        rule for service-account credentials, so it answers 403 and no worker code
        ever reaches the studio. run() is allowed, so the same bytes are streamed
        in bounded base64 chunks and verified by size afterwards.
        """
        import base64

        data = Path(local).read_bytes()
        encoded = base64.b64encode(data).decode()
        self.run("mkdir -p %s" % shlex.quote(os.path.dirname(remote)), timeout=120)
        first = True
        for start in range(0, max(len(encoded), 1), 60000):
            piece = encoded[start:start + 60000]
            redir = ">" if first else ">>"
            self.run("printf '%%s' %s | base64 -d %s %s"
                     % (shlex.quote(piece), redir, shlex.quote(remote)), timeout=240)
            first = False
        size = str(self.run("wc -c < %s" % shlex.quote(remote), timeout=60)).strip().split()[-1]
        if not size.isdigit() or int(size) != len(data):
            raise LightningError("upload of %s came back as %s bytes, expected %d"
                                 % (remote, size, len(data)))

    def download_file(self, remote: str, local: Path) -> None:
        self._check_cancelled()
        self.touch()
        ensure_dir(Path(local).parent)
        try:
            self._open().download_file(remote, str(local))
            return
        except Exception as exc:  # noqa: BLE001 - fall back to the shell path
            log("lightning: native download refused (%s), reading over the shell"
                % ascii_safe(exc)[:120])
        self._pull_file(remote, Path(local))

    def _pull_file(self, remote: str, local: Path) -> None:
        """Read one studio file back through base64 over run().

        The blobs endpoint is closed to service-account credentials in both
        directions, so results are pulled in 4 MiB windows (each window's base64
        is read untruncated) and verified against the remote byte count.
        """
        import base64

        total = str(self.run("wc -c < %s" % shlex.quote(remote), timeout=60)).strip().split()
        if not total or not total[-1].isdigit():
            raise LightningError("cannot size remote file %s: %s" % (remote, total))
        size = int(total[-1])
        buffer = bytearray()
        # Each run() carries roughly 3 MiB of output, so a 2 MiB window keeps the
        # base64 payload under that ceiling; larger windows came back silently cut.
        step = 2 * 1024 * 1024
        offset = 0
        while offset < size:
            out = self.run_logged(
                "dd if=%s bs=1048576 skip=%d count=2 2>/dev/null | base64 -w0"
                % (shlex.quote(remote), offset // (1024 * 1024)),
                timeout=240, keep_chars=None)
            payload = "".join(ch for ch in str(out) if ch in
                              "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
            buffer.extend(base64.b64decode(payload + "=" * (-len(payload) % 4)))
            offset += step
        data = bytes(buffer[:size])
        Path(local).write_bytes(data)
        if len(data) != size:
            raise LightningError("download of %s came back as %d bytes, expected %d"
                                 % (remote, len(data), size))


# --------------------------------------------------------------------------- #
# Setup + run
# --------------------------------------------------------------------------- #

def setup_command(packages: Optional[List[str]] = None,
                  optional: Optional[List[str]] = None) -> str:
    """Install the pipeline into a persistent python3.12 venv on the studio disk."""
    required = " ".join(packages or REQUIRED_PACKAGES)
    extra = " ".join(optional if optional is not None else OPTIONAL_PACKAGES)
    steps = [
        # ffmpeg is missing from a fresh image and the first stage dies without it.
        "if ! command -v ffmpeg >/dev/null; then "
        "(sudo -n apt-get install -y -qq ffmpeg 2>/dev/null "
        "|| apt-get install -y -qq ffmpeg 2>/dev/null) || true; fi",
        # ensurepip is stripped from the system python, so venv needs this package first.
        "(sudo -n apt-get install -y -qq python3.12-venv 2>/dev/null "
        "|| apt-get install -y -qq python3.12-venv 2>/dev/null) || true",
        "mkdir -p %s %s %s" % (REMOTE_ROOT, REMOTE_WORKERS, REMOTE_JOBS),
        # Rebuild the venv only when it is missing or broken; a good one is reused so
        # later jobs start in seconds instead of reinstalling torch.
        "if [ ! -x %s ] || ! %s -m pip -V >/dev/null 2>&1; then "
        "rm -rf %s; %s -m venv %s || true; fi" % (REMOTE_PY, REMOTE_PY, REMOTE_VENV,
                                                 BASE_PYTHON, REMOTE_VENV),
        # setuptools is PINNED <81, never upgraded: setuptools>=81 dropped
        # pkg_resources, which perth needs (its PerthImplicitWatermarker degrades
        # to None and chatterbox's __init__ dies on 'NoneType' object is not
        # callable). Upgrading setuptools in place also leaves ~-prefixed
        # half-removed dist-infos behind on the studio filesystem, which aborts
        # the next pip run with "Could not restore .../~distutils_hack".
        "SITE=$(%s -c 'import sysconfig;print(sysconfig.get_paths()[\"purelib\"])'); "
        "rm -rf \"$SITE/~\"* 2>/dev/null; "
        "%s -m pip install -q --upgrade pip wheel; "
        "%s -m pip install -q 'setuptools<81'" % (REMOTE_PY, REMOTE_PY, REMOTE_PY),
        "%s -m pip install -q --prefer-binary %s" % (REMOTE_PY, NUMPY_PIN),
        # spacy-pkuseg (a chatterbox text dependency) builds a C extension whose
        # setup.py imports numpy; with pip's default build isolation numpy is absent
        # there and setup dies with "No module named 'numpy'". Build it against the
        # venv's own numpy instead.
        "%s -m pip install -q --no-build-isolation spacy-pkuseg "
        "|| echo ANIDUB_PKUSEG_FAILED" % REMOTE_PY,
        # --only-binary for the C-extension trio: without it pip decides to build
        # numpy from an sdist and dies on "module 'pkgutil' has no attribute
        # 'ImpImporter'" (old setuptools inside the build env on python 3.12).
        # --no-build-isolation as well: any remaining sdist in the tree (pkuseg and
        # friends) imports numpy from its setup.py, and an isolated build env has none.
        "%s -m pip install -q --prefer-binary --no-build-isolation "
        "--only-binary=numpy,scipy,ctranslate2 %s %s"
        % (REMOTE_PY, TORCH_PACKAGES, required),
        # torch's CUDA build can be newer than the NCCL shipped alongside it, which
        # surfaces only at import time as
        # "libtorch_cuda.so: undefined symbol: ncclCommResume" (that symbol exists from
        # NCCL 2.30). Heal it here, and fail setup if the import still breaks so the
        # dashboard never reports a green run that cannot even load torch.
        # Uninstall first: leaving two nccl versions side by side lets the loader pick
        # the older 2.21 library and the symbol stays undefined even after the upgrade.
        "%s -c 'import torch' >/dev/null 2>&1 || "
        "(%s -m pip uninstall -y -q nvidia-nccl-cu12; "
        "%s -m pip install -q 'nvidia-nccl-cu12>=2.30.4')"
        % (REMOTE_PY, REMOTE_PY, REMOTE_PY),
        "%s -c 'import torch' >/dev/null 2>&1" % REMOTE_PY,
        # chatterbox loads perth.PerthImplicitWatermarker in __init__ and calls it
        # unconditionally. perth degrades that symbol to None when its own import
        # fails, and it imports pkg_resources, which setuptools>=81 dropped - so both
        # halves are pinned here instead of shipping a passthrough shim that hides a
        # real audio-watermark step.
        "%s -m pip install -q --no-deps resemble-perth 'setuptools<81' "
        "|| echo ANIDUB_PERTH_FAILED" % REMOTE_PY,
        # voxcpm's data stack (datasets/arrow) refuses numpy 1.x: pyarrow>=15 imports
        # fine but raises "pyarrow requires NumPy 2.0 or newer" at load time, and
        # numpy 2 is exactly what chatterbox forbids. pyarrow 14 is the last series
        # that accepts numpy 1.26.
        "%s -m pip install -q --no-deps 'pyarrow==14.0.2' "
        "|| echo ANIDUB_PYARROW_FAILED" % REMOTE_PY,
        # triton compiles a small CUDA helper with -lcuda, and the image ships only
        # libcuda.so.1 (the versioned runtime). Without the unversioned symlink the
        # compile fails and every torch.compile path dies inside voxcpm.
        "sudo -n ln -sf /usr/lib/x86_64-linux-gnu/libcuda.so.1 "
        "/usr/lib/x86_64-linux-gnu/libcuda.so 2>/dev/null "
        "|| ln -sf /usr/lib/x86_64-linux-gnu/libcuda.so.1 "
        "/usr/lib/x86_64-linux-gnu/libcuda.so 2>/dev/null || true",
    ]
    # Optional engines are best-effort: one missing wheel must not kill the job.
    soft = ("%s -m pip install -q --no-deps %s || echo ANIDUB_OPTIONAL_INSTALL_FAILED"
            % (REMOTE_PY, extra))
    # Re-assert the transformers pair LAST: the optional engines pull transformers 5.x
    # back in, and every voice engine then dies on
    # "cannot import name 'is_offline_mode'".
    soft = ("%s; %s -m pip install -q --no-deps --force-reinstall %s; "
            "%s -m pip install -q 'huggingface_hub==0.24.7' 'transformers==4.46.3' "
            "|| echo ANIDUB_PIN_INSTALL_FAILED"
            % (soft, REMOTE_PY, TRANSFORMERS_PIN, REMOTE_PY))
    # The optional engines drag a different torch/nccl pair back in, so the heal has to
    # be the LAST word, not the middle one: otherwise setup reports green and the first
    # engine import dies on "undefined symbol: ncclCommResume".
    soft = ("%s; %s -c 'import torch' >/dev/null 2>&1 || "
            "(%s -m pip uninstall -y -q nvidia-nccl-cu12; "
            "%s -m pip install -q 'nvidia-nccl-cu12>=2.30.4'); "
            "%s -c 'import torch' >/dev/null 2>&1 || "
            "{ echo ANIDUB_SETUP_FAILED; exit 1; }; "
            # Version gate: an env that "works" but carries numpy 2 / torch 2.15 makes
            # chatterbox refuse to load at synthesis time, which is far more expensive
            # to discover than here.
            "%s -c \"import numpy,torch;"
            "assert numpy.__version__.startswith('1.'),numpy.__version__;"
            "assert torch.__version__.startswith('2.6'),torch.__version__\" "
            "|| { echo ANIDUB_SETUP_FAILED; exit 1; }"
            % (soft, REMOTE_PY, REMOTE_PY, REMOTE_PY, REMOTE_PY, REMOTE_PY))
    # The studio shell ignores `set -e` (a failed pip install was still followed by
    # ANIDUB_SETUP_OK), so every step gates on its own exit code.
    hard = ["{%s; } || { echo ANIDUB_SETUP_FAILED; exit 1; }" % step for step in steps]
    return "; ".join(hard + [soft]) + "; echo ANIDUB_SETUP_OK"


def verify_command(checks: Optional[List[tuple]] = None) -> str:
    """Refuse to report success unless every import really loads."""
    parts = []
    for name, code in (checks or VERIFY_IMPORTS):
        parts.append('{%s -c "%s" && echo "OK %s"; } '
                     '|| { echo "MISSING %s"; exit 1; }' % (REMOTE_PY, code, name, name))
    return "; ".join(parts) + "; echo ANIDUB_VERIFY_OK"


def run_command(job_id: str, engine: str) -> str:
    location = REMOTE_JOBS + "/" + job_id
    # TORCHDYNAMO_DISABLE: voxcpm routes generation through torch.compile, and the
    # triton CUDA helper cannot always compile on this image; eager mode renders the
    # same audio without that dependency.
    return ("cd %s && TORCHDYNAMO_DISABLE=1 ANIDUB_WORKDIR=%s %s -u run_pipeline.py %s --tts %s; "
            "echo ANIDUB_RUN_EXIT=$?"
            % (shlex.quote(REMOTE_WORKERS), shlex.quote(location + "/run"),
               shlex.quote(REMOTE_PY), shlex.quote(location), shlex.quote(engine)))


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


def account_report(api_key: str, http_get: Optional[Callable[[str, Dict[str, str]], Any]] = None,
                   teamspace_id: Optional[str] = None) -> Dict[str, Any]:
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
    status: Dict[str, Any] = {}
    try:
        who = get("https://platform.lightning.ai/v1/auth/user", headers)
        body = who.json() if hasattr(who, "json") else {}
        status = body.get("status") or {}
        report["username"] = body.get("username")
        report["signup_complete"] = bool(status.get("completedSignup"))
        report["verified"] = bool(status.get("verified"))
        report["auth_provider"] = str(status.get("authProvider") or "")
        report["email_present"] = bool((body.get("email") or "").strip())
        report["terms_accepted"] = bool(body.get("agreeToTermsAndConditions"))
    except Exception as exc:  # noqa: BLE001
        report["user_error"] = ascii_safe(exc)[:200]
    try:
        mem = get("https://platform.lightning.ai/v1/memberships", headers)
        payload = mem.json() if hasattr(mem, "json") else {}
        rows = payload.get("memberships") or []
        report["teamspaces"] = [m.get("name") for m in rows]
        report["teamspace_ids"] = [m.get("projectId") for m in rows]
        report["teamspace_owners"] = [m.get("ownerType") for m in rows]
        report["org_owned_teamspace"] = any(
            str(m.get("ownerType") or "").lower() == "organization" for m in rows)
        # Lightning keeps credits per teamspace/project. Zero balance means every
        # start call answers "insufficient balance to start the cloud space" no
        # matter how healthy the key is, so the runner cannot promise work.
        try:
            report["balance"] = min(int(m.get("balance") or 0) for m in rows)
        except Exception:  # noqa: BLE001 - a missing field must not kill the report
            report["balance"] = 0
        report["next_free_credits"] = next(
            (m.get("nextFreeCreditsGrant") for m in rows if m.get("nextFreeCreditsGrant")), None)
    except Exception as exc:  # noqa: BLE001
        report["membership_error"] = ascii_safe(exc)[:200]
    try:
        orgs = get("https://platform.lightning.ai/v1/orgs", headers)
        payload = orgs.json() if hasattr(orgs, "json") else {}
        report["orgs"] = [str(o.get("name") or "") for o in (payload.get("organizations") or [])]
    except Exception as exc:  # noqa: BLE001
        report["orgs_error"] = ascii_safe(exc)[:200]
    # A reachable teamspace is the real capability marker. completedSignup stays
    # false forever on service-account identities even when the project works, so
    # gating on it reported a healthy account as unavailable.
    has_teamspace = bool(report.get("teamspaces"))
    needs_id = bool(report.get("org_owned_teamspace")) and not teamspace_id
    report["teamspace_id_configured"] = bool(teamspace_id)
    if has_teamspace and not needs_id and int(report.get("balance") or 0) <= 0:
        # The key, teamspace and studio are all fine; Lightning itself refuses to
        # boot any instance until the teamspace holds credits.
        report["ok"] = False
        report["reason"] = "no_credits"
        grant = report.get("next_free_credits") or "the next free credit grant"
        report["hint"] = (
            "The teamspace '%s' has zero balance, so Lightning returns 'insufficient "
            "balance to start the cloud space' on every start call. Top up at "
            "lightning.ai, or wait for the free credit grant on %s. Auto will use "
            "Kaggle until then." % ((report.get("teamspaces") or ["unknown"])[0], grant))
        return report
    report["ok"] = has_teamspace and not needs_id
    if report["ok"]:
        report["reason"] = "ready"
        return report
    if needs_id:
        report["reason"] = "org_teamspace_needs_id"
        report["hint"] = (
            "Teamspace(s) %s are owned by an organization. A service-account key gets "
            "HTTP 403 on the organization directory, so the SDK cannot resolve the "
            "teamspace by name. Set LIGHTNING_TEAMSPACE_ID to the project id (%s) in "
            ".env and the backend will resolve it by id instead."
            % (", ".join([t for t in (report.get("teamspaces") or []) if t]) or "unknown",
               (report.get("teamspace_ids") or ["unknown"])[0]))
        return report
    report["reason"], report["hint"] = _unready_reason(report)
    return report


def _unready_reason(report: Dict[str, Any]) -> tuple:
    """Name the exact blocker instead of one generic signup sentence.

    Three states look identical from the outside but need different actions, and
    guessing wrong wastes a day: a service-account key with no organization, a
    personal account that never accepted the terms, and an org member without a
    teamspace.
    """
    user = report.get("username") or "unknown"
    orgs = report.get("orgs") or []
    provider = (report.get("auth_provider") or "").lower()
    if provider == "service_account" and not orgs:
        return ("service_account_without_org",
                "This key belongs to the Lightning service account '%s', which has no "
                "organization and therefore no teamspace. Create a personal API key while "
                "signed in to lightning.ai (Profile > API keys) and set LIGHTNING_API_KEY "
                "to that key." % user)
    if not report.get("email_present") or not report.get("terms_accepted"):
        return ("signup_incomplete",
                "The Lightning account '%s' has not accepted the terms in a browser, so no "
                "personal teamspace exists yet. Open lightning.ai once, finish the signup, "
                "then re-run lightning-doctor." % user)
    if not orgs:
        return ("no_organization",
                "The Lightning account '%s' is not a member of any organization. Create or "
                "join an organization, or use a personal API key from the dashboard." % user)
    return ("no_teamspace",
            "This key can reach organization(s) %s but no teamspace was returned. Pass a "
            "valid teamspace name, for example LIGHTNING_TEAMSPACE=default-project."
            % (", ".join([o for o in orgs if o]) or "unknown"))
