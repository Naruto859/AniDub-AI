"""Job manager for the AniDub-AI web dashboard.

One worker thread per job, an append-only log ring, and a six-stage progress model so
the UI can render the stepper without polling each stage individually.

The Lightning session is created lazily and always closed in a ``finally`` block, and
the idle watchdog is the same object the CLI uses, so a browser tab that disappears
mid-job still cannot leave a GPU running.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

from . import kaggle_runner, lightning_runner
from .cli import WORKER_DIR, pipeline_config
from .config import Config, KaggleKey, load_config
from .media import VIDEO_TYPES, download_youtube, local_video, original_preview, put_file, youtube_id
from .settings_store import ENGINES, SettingsStore, validate
from .utils import AniDubError, ascii_safe, download_url, ensure_dir, is_url, new_job_id, read_json, write_json

STAGE_NAMES = ("Music Split", "Speakers", "Overlap", "Transcribe", "Hindi", "Voice Clone")
STAGE_KEYS = ("stage1", "stage2", "stage3", "stage4", "stage5", "stage6")
LOG_LIMIT = 400
STAGE_LOG = re.compile(r"\[anidub:(stage[1-6]) ")
SAMPLE_FILE = re.compile(r"speaker-[0-9]+\.wav\Z")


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
        try:
            env_values = load_config(env_path).values
        except Exception:  # noqa: BLE001 - a bad env file must not decide the verdict
            env_values = {}
        ts_id = (env_values.get("LIGHTNING_TEAMSPACE_ID") or "").strip() or None
        report = lightning_runner.account_report(keys[0]["api_key"], teamspace_id=ts_id)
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
        self.takes: List[Dict[str, Any]] = []
        self.watchdog_seconds_left: Optional[int] = None
        self.backend = ""
        self.gpu_state = "preparing"
        self.gpu_state_since = self.started_at
        self.original_video: Optional[str] = None
        self.duration_seconds: Optional[float] = None
        self.speakers: List[Dict[str, Any]] = []
        self.subtitles: Optional[str] = None
        self.cancel_requested = threading.Event()
        self.cancel_error = ""
        self.remote_url = ""
        self.session: Any = None
        self._lock = threading.Lock()

    def add_log(self, line: str) -> None:
        stamp = time.strftime("%H:%M:%S", time.localtime())
        with self._lock:
            self.logs.append("[%s] %s" % (stamp, ascii_safe(re.sub(r'[^\x00-\x7F]+', ' ', str(line)))))
            if len(self.logs) > LOG_LIMIT:
                del self.logs[: len(self.logs) - LOG_LIMIT]

    def advance(self, index: int, key: str) -> None:
        with self._lock:
            self.stage_index = max(self.stage_index, min(len(STAGE_KEYS) - 1, index))
            if index < self.stage_index:
                return
            self.stage_key = key

    def gpu(self, state: str) -> None:
        if self.gpu_state != state:
            self.gpu_state = state
            self.gpu_state_since = time.time()

    def ingest(self, raw: str) -> None:
        for line in str(raw).splitlines():
            if not line.strip():
                continue
            self.add_log(line[:1200])
            match = STAGE_LOG.search(line)
            if match:
                if self.backend == "kaggle" and self.gpu_state in ("preparing", "queued", "waking"):
                    self.gpu("active")
                self.advance(STAGE_KEYS.index(match[1]), match[1])

    def check_cancelled(self) -> None:
        if self.cancel_requested.is_set():
            raise JobCancelled("cancelled")

    def file_url(self, name: str) -> str:
        return "/api/jobs/%s/file/%s" % (self.id, name)

    def log_lines(self) -> List[str]:
        """Copy all retained lines without blocking new log writes during rendering."""
        with self._lock:
            return list(self.logs)

    def as_dict(self) -> Dict[str, Any]:
        logs = self.log_lines()
        watchdog = getattr(self.session, "watchdog", None)
        stop_seconds = watchdog.seconds_left() if watchdog else self.watchdog_seconds_left
        source_name = urlsplit(self.source).hostname if is_url(self.source) else Path(self.source).name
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
            "takes": self.takes,
            "backend": self.backend,
            "auto_stop_seconds_left": stop_seconds,
            "settings": self.settings,
            "logs": logs[-120:],
            "label": re.sub(r'[^\x00-\x7F]+', ' ', str(source_name or "")),
            "gpu_state": self.gpu_state,
            "gpu_state_since": self.gpu_state_since,
            "original_video": self.original_video,
            "duration_seconds": self.duration_seconds,
            "speakers": self.speakers,
            "subtitles": self.subtitles,
            "cancel_requested": self.cancel_requested.is_set(),
            "cancelled": self.status == "failed" and self.error == "cancelled",
            "cancel_error": self.cancel_error,
            "remote_url": self.remote_url,
        }

    def _stage_state(self, index: int) -> str:
        if self.status == "failed" and index == self.stage_index:
            return "failed"
        if index < self.stage_index:
            return "done"
        if index == self.stage_index:
            return "done" if self.status == "done" else "active"
        return "pending"


class JobCancelled(AniDubError):
    """The current job was stopped."""


class JobManager:
    """Owns jobs, the worker thread, and the optional Lightning session."""

    def __init__(self, store: SettingsStore, work_root: Path,
                 session_factory: Optional[Callable[..., Any]] = None,
                 runner: Optional[Callable[..., Dict[str, Any]]] = None,
                 env_path: Optional[Path] = None, keys_csv: Optional[Path] = None,
                 upload_root: Optional[Path] = None):
        self.store = store
        self.work_root = ensure_dir(Path(work_root))
        self.upload_root = upload_root
        self._session_factory = session_factory
        self._runner = runner
        self.env_path = env_path or (Path(__file__).resolve().parent.parent / ".env")
        self.keys_csv = keys_csv or (Path(__file__).resolve().parent.parent
                                     / "config" / "lightning_keys.csv")
        self.jobs: Dict[str, Job] = {}
        self.order: List[str] = []
        self._thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------- #
    def latest(self) -> Optional[Job]:
        return self.jobs.get(self.order[-1]) if self.order else None

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def recent(self, offset: int, limit: int) -> List[Job]:
        """Return a newest first snapshot of jobs in the current service session."""
        with self.lock:
            end = max(0, len(self.order) - offset)
            ids = self.order[max(0, end - limit):end]
            return [self.jobs[job_id] for job_id in reversed(ids)]

    def busy(self) -> bool:
        job = self.latest()
        return bool(job and job.status in ("queued", "running"))

    # -- job creation ------------------------------------------------------- #
    def create(self, source: str, settings: Optional[Dict[str, Any]] = None,
               backend: str = "lightning") -> Job:
        merged = self.store.load()
        if settings:
            merged.update(validate(settings))
        if is_url(source):
            try:
                valid = bool(urlsplit(source).hostname)
            except ValueError:
                valid = False
            if not valid:
                raise RuntimeError("source URL must include a valid host")
        if backend in ("auto", ""):
            ready = lightning_ready(self.env_path, self.keys_csv)
            backend = "lightning" if ready.get("ok") else "kaggle"
        with self.lock:
            if self.busy():
                raise RuntimeError("a job is already running")
            hint = "video-url" if is_url(source) else Path(source).name or "job"
            base_id = new_job_id(hint)
            job_id = base_id
            index = 1
            while job_id in self.jobs or (self.work_root / job_id).exists():
                index += 1
                job_id = "%s-%d" % (base_id, index)
            job = Job(job_id, source, merged)
            job.backend = backend
            self.jobs[job_id] = job
            self.order.append(job_id)
        self._thread = threading.Thread(target=self._work, args=(job, backend), daemon=True,
                                        name="anidub-job-%s" % job_id)
        self._thread.start()
        return job

    def cancel(self, job_id: Optional[str] = None) -> bool:
        with self.lock:
            job = self.latest()
            if job_id and (job is None or job.id != job_id):
                return False
            if not job or job.status not in ("queued", "running") or job.cancel_requested.is_set():
                return True
            job.cancel_error = ""
            job.cancel_requested.set()
            session = job.session
        if session is not None:
            threading.Thread(target=session.request_cancel, name="anidub-stop-gpu", daemon=True).start()
        return True

    # -- worker ------------------------------------------------------------- #
    def _session(self, job: Job):
        settings = job.settings
        keys = lightning_runner.load_keys(self.env_path, self.keys_csv)
        primary = keys[0]
        idle_seconds = int(settings.get("auto_stop_minutes", 2)) * 60
        factory = self._session_factory or lightning_runner.LightningSession
        def heartbeat(message: str) -> None:
            job.add_log(message)
            if message.startswith("studio stopped"):
                job.gpu("off")

        # The studio, teamspace and user names come from .env so a working account can
        # be pointed at its real studio without editing code.
        try:
            env_values = load_config(self.env_path).values
        except Exception:  # noqa: BLE001 - a bad env file must not decide the backend
            env_values = {}
        studio_name = (settings.get("lightning_studio")
                       or env_values.get("LIGHTNING_STUDIO") or "anidub-studio")
        teamspace = (settings.get("lightning_teamspace")
                     or env_values.get("LIGHTNING_TEAMSPACE") or "").strip() or None
        # An org-owned teamspace cannot be resolved by name with a service-account
        # key (its org directory calls return 403), so the project id is the only
        # handle the SDK accepts. Empty means "resolve by name as before".
        teamspace_id = (settings.get("lightning_teamspace_id")
                        or env_values.get("LIGHTNING_TEAMSPACE_ID") or "").strip() or None
        lightning_user = (env_values.get("LIGHTNING_USER") or "").strip() or None
        session = factory(primary["api_key"], studio_name=str(studio_name),
                          user=lightning_user, teamspace=teamspace,
                          teamspace_id=teamspace_id,
                          idle_seconds=idle_seconds, heartbeat=heartbeat)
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
        job_dir = self.work_root / job.id
        runner = self._runner
        try:
            write_json(job_dir / "job_config.json", job.settings)
            job.check_cancelled()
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
            with self.lock:
                job.check_cancelled()
                job.stage_index = len(STAGE_KEYS) - 1
                job.stage_key = STAGE_KEYS[-1]
                job.finished_at = time.time()
                job.add_log("job finished: %d output(s)" % len(job.outputs))
                job.status = "done"
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI as a failed job
            job.error = "cancelled" if isinstance(exc, JobCancelled) else ascii_safe(
                re.sub(r'[^\x00-\x7F]+', ' ', str(exc)))[:400]
            job.add_log("FAILED: " + job.error)
            job.finished_at = time.time()
            job.status = "failed"
        finally:
            job.cancel_requested.clear()
            if job.gpu_state != "unconfirmed":
                job.gpu("off")
            write_json(job_dir / "status.json", job.as_dict())

    def _dry_run(self, job: Job, job_dir: Path) -> Dict[str, Any]:
        """Exercise the full job lifecycle with no GPU: used by tests and the demo mode."""
        for index, (key, name) in enumerate(zip(STAGE_KEYS, STAGE_NAMES)):
            job.check_cancelled()
            job.advance(index, key)
            job.add_log("%s done" % name)
            time.sleep(0.05)
        return {"outputs": self._estimate_outputs(job), "output": str(job_dir / "final_hi.mp4")}

    def _prepare(self, job: Job, job_dir: Path) -> tuple[Path, Path]:
        job.add_log("preparing source video")
        source = job.source
        remote = is_url(source)
        if remote:
            key = youtube_id(source)
            suffix = Path(urlsplit(source).path).suffix.lower()
            suffix = suffix if suffix in VIDEO_TYPES else ".mp4"
            candidate = ensure_dir(job_dir / "input") / ("source" + (".mp4" if key else suffix))
            if key:
                media = download_youtube(key, candidate)
            else:
                media = download_url(source, candidate, check_cancelled=job.check_cancelled)
        else:
            media = Path(source).expanduser().resolve()
        job.check_cancelled()
        if not media.is_file():
            raise RuntimeError("Source video could not be found.")
        info = local_video(media)
        if not info.get("has_video") or not info.get("has_audio"):
            raise RuntimeError("Choose a playable video with an audio track.")
        job.duration_seconds = info["duration_seconds"]
        final = ensure_dir(job_dir / "final")
        suffix = media.suffix.lower()
        if suffix in VIDEO_TYPES and (remote or (self.upload_root and media.is_relative_to(self.upload_root))):
            original = original_preview(media, final, info)
            job.original_video = job.file_url(original.name)
        job.add_log("source ready (%s seconds)" % (job.duration_seconds or "unknown"))
        return media, final

    def _worker_config(self, job: Job) -> tuple[Config, dict]:
        cfg = load_config(self.env_path)
        settings = job.settings
        config = pipeline_config(cfg, settings, settings["source_lang"], "hi",
                                 settings["tts_engine"], settings["max_segments"], "final_hi.mp4")
        config["studio_exports"] = True
        return cfg, config

    def _collect(self, job: Job, incoming: Path, final: Path) -> Dict[str, Any]:
        engine = job.settings["tts_engine"]
        engines = [name for name in ENGINES if name != "all"] if engine == "all" else [engine]

        def save(name: str, rename: str) -> bool:
            source = incoming / name
            if source.is_file() and source.stat().st_size > 0:
                put_file(source, final / rename)
                return True
            return False

        outputs = []
        for name in engines:
            prefix = name + "_" if engine == "all" else ""
            video_name, audio_name = name + ".mp4", name + ".wav"
            if not save(prefix + "final_hi.mp4", video_name):
                # In a comparison run an engine that failed to install has no take;
                # that is a missing column in the comparison, not a failed job.
                if engine == "all" and outputs:
                    job.add_log("no take from %s (engine unavailable)" % name)
                    continue
                raise RuntimeError("No rendered MP4 was returned for %s." % name)
            take = {"engine": name, "video": job.file_url(video_name)}
            if save(prefix + "mix.wav", audio_name):
                take["audio"] = job.file_url(audio_name)
            outputs.append(take)

        if engine == "all" and outputs:
            # Retain the comparison download URL used by the original dashboard, and
            # point it at the first engine that actually produced a take.
            first = outputs[0]["engine"] + ".mp4"
            if (final / first).is_file():
                put_file(final / first, final / "all.mp4")
        if save("english.srt", "english.srt"):
            job.subtitles = job.file_url("english.srt")
        manifest = read_json(incoming / "speakers.json")
        if isinstance(manifest, list):
            speakers = []
            for entry in manifest:
                if not isinstance(entry, dict) or type(entry.get("segment_count")) is not int:
                    continue
                speaker = {"label": "Speaker %d" % (len(speakers) + 1),
                           "segment_count": entry["segment_count"]}
                sample = entry.get("sample")
                if isinstance(sample, str) and SAMPLE_FILE.fullmatch(sample) and save(sample, sample):
                    speaker["sample_url"] = job.file_url(sample)
                speakers.append(speaker)
            job.speakers = speakers
        if job.backend == "kaggle":
            if engine == "all":
                job.takes = outputs
                return {"outputs": [{"engine": "all", "video": job.file_url("all.mp4")}]}
            return {"outputs": [{"engine": engine, "video": outputs[0]["video"]}]}
        return {"outputs": outputs}

    def _kaggle_run(self, job: Job, job_dir: Path) -> Dict[str, Any]:
        """Submit and observe an exact Kaggle version through the existing transport."""
        media, final = self._prepare(job, job_dir)
        cfg, config = self._worker_config(job)
        pool = kaggle_runner.KeyPool(cfg.keys)
        job.add_log("kaggle: preparing the job bundle")
        receipt = kaggle_runner.submit_job(cfg, job_dir, media, WORKER_DIR, config, pool=pool,
                                          before_push=job.check_cancelled)
        target = kaggle_runner.KernelRun.from_receipt(receipt)
        job.remote_url = target.url
        key = pool.current()
        job.gpu("queued")
        job.add_log("kaggle: awaiting a worker")
        ended = threading.Event()
        observer = threading.Thread(target=kaggle_runner.follow_logs,
                                    args=(target, key, ended, job.ingest), daemon=True)
        observer.start()
        try:
            self._wait_for_kaggle(job, target, key, cfg.get_int("KAGGLE_TIMEOUT_SECONDS", 43200))
        finally:
            ended.set()
            observer.join(timeout=2)
        job.check_cancelled()
        job.gpu("collecting")
        job.add_log("kaggle: collecting video and exports")
        out = kaggle_runner.download_output(target.owner, target.handle, job_dir / "out", key, studio=True)
        rendered = next((item.parent for item in out.rglob("*final_hi.mp4") if item.is_file()), None)
        if not rendered:
            raise RuntimeError("Kaggle finished but no rendered MP4 was returned.")
        return self._collect(job, rendered, final)

    def _wait_for_kaggle(self, job: Job, target: kaggle_runner.KernelRun, key: KaggleKey, timeout: int) -> None:
        deadline = time.monotonic() + timeout
        previous = ""
        stop_sent = False
        while time.monotonic() < deadline:
            status = kaggle_runner.web_run_status(target, key)
            state = status.get("state") or "unknown"
            if state != previous:
                job.add_log("kaggle: " + state)
                previous = state
            if state.startswith("complete"):
                if job.cancel_requested.is_set():
                    job.add_log("kaggle: the run finished before cancellation")
                    job.cancel_requested.clear()
                return
            if state in ("cancelled", "cancelacknowledged"):
                if job.cancel_requested.is_set() or stop_sent:
                    raise JobCancelled("cancelled")
                raise RuntimeError("Kaggle cancelled this run.")
            if state in ("error", "failed"):
                raise RuntimeError("Kaggle reported a job error. Open the log for details.")
            if state == "running" and not stop_sent:
                job.gpu("active")
            if job.cancel_requested.is_set() and not stop_sent:
                try:
                    kaggle_runner.cancel_run(target, key, status.get("session_id"))
                    stop_sent = True
                    job.gpu("stopping")
                    job.add_log("kaggle: requested provider cancellation")
                except kaggle_runner.KaggleError:
                    job.cancel_error = "Kaggle did not confirm cancellation. Open Kaggle to stop this run."
                    job.add_log(job.cancel_error)
                    job.cancel_requested.clear()
            if stop_sent:
                time.sleep(3)
            else:
                job.cancel_requested.wait(7)
        raise RuntimeError("Kaggle did not finish before the job deadline.")

    def _lightning_run(self, job: Job, job_dir: Path) -> Dict[str, Any]:
        """Upload, render on T4, collect the assets, and always stop the studio."""
        media, final = self._prepare(job, job_dir)
        _, config = self._worker_config(job)
        config["media_filename"] = "source" + media.suffix.lower()
        worker_settings = job_dir / "worker_config.json"
        remote = lightning_runner.REMOTE_JOBS + "/" + job.id
        session = self._session(job)
        job.session = session
        try:
            job.check_cancelled()
            job.add_log("lightning: preparing free-CPU studio")
            setup = lightning_runner.lightning_setup(session, keep_open=True)
            if not setup.get("ok"):
                raise lightning_runner.LightningError("The free CPU studio could not prepare its dependencies.")
            job.add_log("lightning: uploading video and settings")
            with open(worker_settings, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as handle:
                json.dump(config, handle, ensure_ascii=True)
            session.run("mkdir -p " + shlex.quote(remote + "/input"))
            session.upload_file(media, remote + "/input/" + config["media_filename"])
            session.upload_file(worker_settings, remote + "/job_config.json")
            worker_settings.unlink(missing_ok=True)
            if session.stop() is False:
                raise lightning_runner.LightningError("Could not stop the CPU studio before switching to T4.")
            job.check_cancelled()
            job.gpu("waking")
            job.add_log("lightning: waking T4")
            run = lightning_runner.run_remote_job(session, job.id, job.settings["tts_engine"],
                                                  keep_open=True, on_active=lambda: job.gpu("active"),
                                                  on_output=job.ingest)
            if not run.get("ok"):
                raise lightning_runner.LightningError("The remote pipeline failed. Open Live logs for details.")
            job.check_cancelled()
            job.gpu("idle")
            job.add_log("lightning: collecting video and exports")
            result = self._download_lightning(job, job_dir, final, session, remote)
            try:
                session.run("rm -rf -- " + shlex.quote(remote), timeout=90)
            except (RuntimeError, OSError):
                job.add_log("temporary files could not be removed from the studio")
            return result
        finally:
            worker_settings.unlink(missing_ok=True)
            if session.stop() is False:
                # Report it, but never convert a finished job into a failure: the
                # studio's shutdown endpoint returns an unsettled state often enough
                # that this gate was killing jobs that had already produced video,
                # and it also hid the real setup error behind a shutdown complaint.
                job.gpu("unconfirmed")
                job.add_log("Lightning did not confirm studio shutdown; check the studio list.")
            job.session = None
            job.watchdog_seconds_left = 0
            if job.cancel_requested.is_set():
                raise JobCancelled("cancelled") from None

    def _download_lightning(self, job: Job, job_dir: Path, final: Path, session, remote: str) -> dict:
        incoming = ensure_dir(job_dir / "out")
        remote_final = remote + "/run/final/"
        engine = job.settings["tts_engine"]
        prefixes = [key + "_" for key in ENGINES if key != "all"] if engine == "all" else [""]

        def fetch(name: str, required: bool = False) -> None:
            job.check_cancelled()
            try:
                session.download_file(remote_final + name, incoming / name)
            except Exception:
                (incoming / name).unlink(missing_ok=True)
                if required:
                    raise RuntimeError("Could not download %s." % name) from None
                job.add_log("optional export unavailable: " + name)

        # A comparison run asks for every engine, but an engine that could not load
        # simply has no take. Demanding all of them turned a finished render into a
        # failed job ("Could not download voxcpm2_final_hi.mp4"), so a take is required
        # only while nothing has been collected yet. job.outputs is only rebuilt by
        # _collect() at the very end, so the "did this fetch land?" check must count
        # successful downloads locally - checking job.outputs here is always stale and
        # makes every engine look required.
        collected = 0
        for prefix in prefixes:
            try:
                session.download_file(remote_final + prefix + "final_hi.mp4",
                                      incoming / (prefix + "final_hi.mp4"))
                collected += 1
            except Exception:
                (incoming / (prefix + "final_hi.mp4")).unlink(missing_ok=True)
                if collected == 0 and prefix == prefixes[-1]:
                    raise RuntimeError("Could not download %sfinal_hi.mp4." % prefix) from None
                job.add_log("no take for engine %s (render failed or skipped)" % prefix.strip("_"))
            try:
                session.download_file(remote_final + prefix + "mix.wav",
                                      incoming / (prefix + "mix.wav"))
            except Exception:
                (incoming / (prefix + "mix.wav")).unlink(missing_ok=True)
        fetch("english.srt")
        fetch("speakers.json")
        speakers = read_json(incoming / "speakers.json")
        if isinstance(speakers, list):
            for entry in speakers:
                sample = entry.get("sample") if isinstance(entry, dict) else None
                if isinstance(sample, str) and SAMPLE_FILE.fullmatch(sample):
                    fetch(sample)
        return self._collect(job, incoming, final)
