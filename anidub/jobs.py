"""Job manager for the AniDub-AI web dashboard.

One worker thread per job, an append-only log ring, and a six-stage progress model so
the UI can render the stepper without polling each stage individually.

The Lightning session is created lazily and always closed in a ``finally`` block, and
the idle watchdog is the same object the CLI uses, so a browser tab that disappears
mid-job still cannot leave a GPU running.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import lightning_runner
from .settings_store import ENGINES, SettingsStore
from .utils import ascii_safe, ensure_dir, log, new_job_id, write_json

STAGE_NAMES = ("Music Split", "Speakers", "Overlap", "Transcribe", "Hindi", "Voice Clone")
STAGE_KEYS = ("stage1", "stage2", "stage3", "stage4", "stage5", "stage6")
LOG_LIMIT = 400


_READY_CACHE: Dict[str, Any] = {"at": 0.0, "ok": False, "detail": "unknown"}


def lightning_ready(env_path: Path, keys_csv: Path, ttl: int = 600) -> Dict[str, Any]:
    """Cached answer to 'can this key actually start a studio right now'.

    A key whose owner has not finished the Lightning signup resolves to no teamspace,
    and every studio call then fails with a confusing ValueError. Checking once per
    10 minutes keeps job start fast and the UI honest.
    """
    now = time.time()
    if now - float(_READY_CACHE.get("at") or 0) < ttl:
        return _READY_CACHE
    result: Dict[str, Any] = {"at": now, "ok": False, "detail": "no key"}
    try:
        keys = lightning_runner.load_keys(env_path, keys_csv)
        report = lightning_runner.account_report(keys[0]["api_key"])
        result = {"at": now, "ok": bool(report.get("ok")),
                  "detail": (report.get("hint") or "ready") if not report.get("ok") else "ready"}
    except Exception as exc:  # noqa: BLE001 - offline is a normal state for the UI
        result = {"at": now, "ok": False, "detail": ascii_safe(exc)[:160]}
    _READY_CACHE.update(result)
    return _READY_CACHE


class Job:
    def __init__(self, job_id: str, source: str, settings: Dict[str, Any]):
        self.id = job_id
        self.source = source
        self.settings = dict(settings)
        self.status = "queued"
        self.stage_index = 0
        self.stage_key = STAGE_KEYS[0]
        self.started_at = time.time()
        self.finished_at: Optional[float] = None
        self.error: str = ""
        self.logs: List[str] = []
        self.outputs: List[Dict[str, Any]] = []
        self.watchdog_seconds_left: Optional[int] = None
        self.backend = ""
        self._lock = threading.Lock()

    def add_log(self, line: str) -> None:
        stamp = time.strftime("%H:%M:%S", time.localtime())
        with self._lock:
            self.logs.append("[%s] %s" % (stamp, ascii_safe(line)))
            if len(self.logs) > LOG_LIMIT:
                del self.logs[: len(self.logs) - LOG_LIMIT]

    def advance(self, index: int, key: str) -> None:
        with self._lock:
            self.stage_index = max(0, min(len(STAGE_KEYS) - 1, index))
            self.stage_key = key

    def as_dict(self) -> Dict[str, Any]:
        with self._lock:
            logs = list(self.logs)
        return {
            "id": self.id,
            "source": self.source,
            "status": self.status,
            "stage_index": self.stage_index,
            "stage_key": self.stage_key,
            "stage_name": STAGE_NAMES[self.stage_index],
            "stages": [{"key": k, "name": n, "state": self._stage_state(i)}
                       for i, (k, n) in enumerate(zip(STAGE_KEYS, STAGE_NAMES))],
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "seconds": round((self.finished_at or time.time()) - self.started_at, 1),
            "error": self.error,
            "outputs": self.outputs,
            "backend": self.backend,
            "auto_stop_seconds_left": self.watchdog_seconds_left,
            "settings": self.settings,
            "logs": logs[-120:],
        }

    def _stage_state(self, index: int) -> str:
        if self.status == "failed" and index == self.stage_index:
            return "failed"
        if index < self.stage_index:
            return "done"
        if index == self.stage_index:
            return "done" if self.status == "done" else "active"
        return "pending"


class JobManager:
    """Owns jobs, the worker thread, and the optional Lightning session."""

    def __init__(self, store: SettingsStore, work_root: Path,
                 session_factory: Optional[Callable[..., Any]] = None,
                 runner: Optional[Callable[..., Dict[str, Any]]] = None,
                 env_path: Optional[Path] = None, keys_csv: Optional[Path] = None):
        self.store = store
        self.work_root = ensure_dir(Path(work_root))
        self._session_factory = session_factory
        self._runner = runner
        self.env_path = env_path or (Path(__file__).resolve().parent.parent / ".env")
        self.keys_csv = keys_csv or (Path(__file__).resolve().parent.parent
                                     / "config" / "lightning_keys.csv")
        self.jobs: Dict[str, Job] = {}
        self.order: List[str] = []
        self._thread: Optional[threading.Thread] = None
        self._cancel = threading.Event()
        self.lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------- #
    def latest(self) -> Optional[Job]:
        for job_id in reversed(self.order):
            job = self.jobs.get(job_id)
            if job is not None:
                return job
        return None

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def busy(self) -> bool:
        job = self.latest()
        return bool(job and job.status in ("queued", "running"))

    # -- job creation ------------------------------------------------------- #
    def create(self, source: str, settings: Optional[Dict[str, Any]] = None,
               backend: str = "lightning") -> Job:
        if self.busy():
            raise RuntimeError("a job is already running")
        merged = self.store.load()
        if settings:
            merged.update(settings)
        job_id = new_job_id(Path(source).name or "job")
        job = Job(job_id, source, merged)
        if backend in ("auto", ""):
            ready = lightning_ready(self.env_path, self.keys_csv)
            backend = "lightning" if ready.get("ok") else "kaggle"
        job.backend = backend
        with self.lock:
            self.jobs[job_id] = job
            self.order.append(job_id)
        self._cancel.clear()
        self._thread = threading.Thread(target=self._work, args=(job, backend), daemon=True,
                                        name="anidub-job-%s" % job_id)
        self._thread.start()
        return job

    def cancel(self) -> bool:
        self._cancel.set()
        return True

    # -- worker ------------------------------------------------------------- #
    def _session(self, job: Job):
        settings = job.settings
        keys = lightning_runner.load_keys(self.env_path, self.keys_csv)
        primary = keys[0]
        idle_seconds = int(settings.get("auto_stop_minutes", 2)) * 60
        factory = self._session_factory or lightning_runner.LightningSession
        session = factory(primary["api_key"], idle_seconds=idle_seconds,
                          heartbeat=lambda message: job.add_log(message))
        return session

    def _estimate_outputs(self, job: Job) -> List[Dict[str, Any]]:
        engine = str(job.settings.get("tts_engine") or "chatterbox")
        names = tuple(e for e in ENGINES if e != "all") if engine == "all" else (engine,)
        return [{"engine": name,
                 "video": "/api/jobs/%s/file/%s.mp4" % (job.id, name),
                 "audio": "/api/jobs/%s/file/%s.wav" % (job.id, name)} for name in names]

    def _work(self, job: Job, backend: str) -> None:
        job.status = "running"
        job.add_log("job %s started (backend=%s, engine=%s)"
                    % (job.id, backend, job.settings.get("tts_engine")))
        job_dir = ensure_dir(self.work_root / job.id)
        write_json(job_dir / "job_config.json", job.settings)
        runner = self._runner
        try:
            if runner is not None:
                result = runner(job, job_dir)
            elif backend == "dry":
                result = self._dry_run(job, job_dir)
            elif backend == "kaggle":
                result = self._kaggle_run(job, job_dir)
            else:
                result = self._lightning_run(job, job_dir)
            job.outputs = list(result.get("outputs") or [])
            if not job.outputs and result.get("output"):
                job.outputs = [{"engine": job.settings.get("tts_engine"), "video": result["output"]}]
            job.status = "done"
            job.stage_index = len(STAGE_KEYS) - 1
            job.stage_key = STAGE_KEYS[-1]
            job.add_log("job finished: %d output(s)" % len(job.outputs))
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI as a failed job
            job.status = "failed"
            job.error = ascii_safe(exc)[:400]
            job.add_log("FAILED: " + job.error)
        finally:
            job.finished_at = time.time()
            write_json(job_dir / "status.json", job.as_dict())

    def _dry_run(self, job: Job, job_dir: Path) -> Dict[str, Any]:
        """Exercise the full job lifecycle with no GPU: used by tests and the demo mode."""
        for index, (key, name) in enumerate(zip(STAGE_KEYS, STAGE_NAMES)):
            if self._cancel.is_set():
                raise RuntimeError("cancelled")
            job.advance(index, key)
            job.add_log("%s done" % name)
            time.sleep(0.05)
        return {"outputs": self._estimate_outputs(job), "output": str(job_dir / "final_hi.mp4")}

    def _kaggle_run(self, job: Job, job_dir: Path) -> Dict[str, Any]:
        """Drive the proven Kaggle backend as a child process, streaming its log."""
        repo = Path(__file__).resolve().parent.parent
        out_mp4 = ensure_dir(job_dir / "final") / ("%s.mp4" % (job.settings.get("tts_engine")
                                                              or "chatterbox"))
        cmd = [sys.executable, "-m", "anidub", "dub", "--input", job.source,
               "--backend", "kaggle", "--tts", str(job.settings.get("tts_engine") or "chatterbox"),
               "--out", str(out_mp4)]
        job.add_log("kaggle: " + " ".join(cmd[1:]))
        proc = subprocess.Popen(cmd, cwd=str(repo), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        stage_hints = (("stage1", 0), ("stage2", 1), ("stage3", 2), ("stage4", 3),
                       ("stage5", 4), ("stage6", 5))
        assert proc.stdout is not None
        for line in proc.stdout:
            text = ascii_safe(line.rstrip())
            if not text:
                continue
            job.add_log(text)
            lowered = text.lower()
            for key, index in stage_hints:
                if key in lowered:
                    job.advance(index, key)
                    break
        code = proc.wait()
        if code != 0:
            raise RuntimeError("kaggle backend exited with %d" % code)
        if not out_mp4.is_file():
            raise RuntimeError("kaggle backend finished but produced no mp4")
        return {"outputs": [{"engine": job.settings.get("tts_engine"),
                             "video": "/api/jobs/%s/file/%s.mp4" % (job.id, out_mp4.name)}],
                "output": str(out_mp4)}

    def _lightning_run(self, job: Job, job_dir: Path) -> Dict[str, Any]:
        """Upload, run remotely on a T4, download outputs, then always stop the studio."""
        session = self._session(job)
        job.watchdog_seconds_left = int(job.settings.get("auto_stop_minutes", 2)) * 60
        try:
            job.add_log("lightning: preparing free-CPU studio")
            setup = lightning_runner.lightning_setup(session)
            job.add_log("lightning: setup ok=%s" % setup.get("ok"))
            job.advance(0, "stage1")
            job.add_log("lightning: waking T4 and running the pipeline")
            run = lightning_runner.run_remote_job(session, job.id,
                                                  str(job.settings.get("tts_engine") or "chatterbox"))
            job.advance(len(STAGE_KEYS) - 1, STAGE_KEYS[-1])
            if not run.get("ok"):
                raise lightning_runner.LightningError(
                    "remote pipeline failed: %s" % ascii_safe(run.get("output"))[-300:])
            outputs = self._estimate_outputs(job)
            for item in outputs:
                engine = item["engine"]
                for ext in ("mp4", "wav"):
                    try:
                        session.download_file(
                            "%s/jobs/%s/final/%s.%s" % (lightning_runner.REMOTE_ROOT, job.id, engine, ext),
                            ensure_dir(job_dir / "final") / ("%s.%s" % (engine, ext)))
                    except Exception as exc:  # noqa: BLE001 - a missing wav must not fail the job
                        job.add_log("download skipped %s.%s: %s" % (engine, ext, ascii_safe(exc)[:120]))
            return {"outputs": outputs}
        finally:
            session.stop()
            job.watchdog_seconds_left = 0
            job.add_log("lightning: studio stopped")
