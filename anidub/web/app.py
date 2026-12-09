"""AniDub-AI web dashboard: FastAPI app served on the VPS Tailscale interface.

Routes are intentionally small and flat so the single-page frontend can poll one
``/api/state`` endpoint instead of juggling six. Everything that touches settings goes
through :class:`anidub.settings_store.SettingsStore`; everything that touches a GPU goes
through :class:`anidub.jobs.JobManager`.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from ..chat_assistant import ChatAssistant, ChatError
from ..jobs import JobManager
from .. import jobs as jobmod
from ..media import VIDEO_TYPES, YOUTUBE_ID, file_type, local_video, thumbnail, youtube_duration
from ..settings_store import ENGINES, SettingsError, SettingsStore
from ..utils import ascii_safe

# app.py lives at <repo>/anidub/web/app.py, so the repo root is three levels up.
REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
COLAB_NOTEBOOK = REPO_ROOT / "colab" / "AniDub_AI_Colab.ipynb"
COLAB_ROUTE = "/api/colab/notebook"
DATA_DIR = Path(os.environ.get("ANIDUB_DATA", str(REPO_ROOT / "work")))
SETTINGS_PATH = Path(os.environ.get("ANIDUB_SETTINGS", str(REPO_ROOT / "config" / "settings.json")))
UPLOAD_DIR = DATA_DIR / "uploads"
MAX_UPLOAD_BYTES = 8 * 1024 ** 3
OUTPUT_COMPONENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_. -]*\Z")
STREAM_TYPES = {**VIDEO_TYPES, ".wav": "audio/wav"}
JOB_BACKENDS = ("auto", "lightning", "kaggle", "dry")
HISTORY_FIELDS = ("id", "label", "status", "seconds", "error", "cancelled", "settings",
                  "backend", "outputs", "takes", "subtitles")


def job_output_path(work_root: Path, job_id: str, name: str) -> Path:
    """Resolve an ordinary output file under the known job's final directory."""
    if not OUTPUT_COMPONENT.fullmatch(job_id) or not OUTPUT_COMPONENT.fullmatch(name):
        raise HTTPException(404, "file not ready")
    candidate = work_root.resolve() / job_id / "final" / name
    try:
        if candidate.resolve(strict=True) == candidate and candidate.is_file():
            return candidate
    except (OSError, RuntimeError, ValueError):
        pass
    raise HTTPException(404, "file not ready")


def inline_output(work_root: Path, job_id: str, name: str) -> FileResponse:
    """Use Starlette file streaming for GET and HEAD byte ranges."""
    media_type = STREAM_TYPES.get(Path(name).suffix.lower())
    if not media_type:
        raise HTTPException(404, "no playable output")
    path = job_output_path(work_root, job_id, name)
    return FileResponse(path, media_type=media_type, filename=path.name,
                        content_disposition_type="inline", headers={"X-Content-Type-Options": "nosniff"})


def t4_credit_rate(env: Dict[str, str]) -> float:
    # A public T4 planning rate. Operators can supply their account rate.
    try:
        rate = float(os.environ.get("ANIDUB_T4_CREDITS_PER_HOUR")
                     or env.get("ANIDUB_T4_CREDITS_PER_HOUR") or "0.55")
    except ValueError:
        return 0.55
    return rate if math.isfinite(rate) and rate >= 0 else 0.55


def read_env(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def create_app(store: Optional[SettingsStore] = None,
               manager: Optional[JobManager] = None,
               assistant: Optional[ChatAssistant] = None,
               env: Optional[Dict[str, str]] = None) -> FastAPI:
    env_map = env if env is not None else read_env(REPO_ROOT / ".env")
    backend = (os.environ.get("ANIDUB_BACKEND") if env is None else None) or env_map.get("ANIDUB_BACKEND") or "auto"
    store = store or SettingsStore(SETTINGS_PATH)
    manager = manager or JobManager(store, DATA_DIR / "jobs")
    manager.work_root.mkdir(parents=True, exist_ok=True)
    upload_dir = (manager.upload_root if manager.upload_root is not None else UPLOAD_DIR).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    manager.upload_root = upload_dir
    preview_slots = threading.BoundedSemaphore(3)
    chat_lock = threading.Lock()

    def status_payload() -> Dict[str, Any]:
        job = manager.latest()
        return job.as_dict() if job else {"status": "idle"}

    if assistant is None:
        assistant = ChatAssistant(
            store,
            base_url=(env_map.get("ANIDUB_CHAT_BASE_URL") or env_map.get("LLM_BASE_URL")
                      or "http://127.0.0.1:8789/v1"),
            api_key=env_map.get("ANIDUB_CHAT_API_KEY") or env_map.get("LLM_API_KEY") or "",
            model=env_map.get("ANIDUB_CHAT_MODEL") or "particle",
            status_fn=status_payload,
            rerun_fn=lambda: {"id": manager.create(manager.latest().source if manager.latest() else "",
                                                   backend="lightning").id},
        )

    # Lightning readiness is a network question; never make a page load wait on it.
    lightning_state: Dict[str, Any] = {"ready": False, "detail": "checking"}

    def refresh_lightning(ttl: int = 600) -> None:
        while True:
            try:
                ready = jobmod.lightning_ready(manager.env_path, manager.keys_csv, ttl=ttl)
                lightning_state.update({"ready": bool(ready.get("ok")),
                                        "detail": ready.get("detail")})
            except Exception:  # noqa: BLE001 - the dashboard must survive a probe failure
                lightning_state.update({"ready": False, "detail": "check failed"})
            time.sleep(300 if not lightning_state.get("ready") else 900)

    threading.Thread(target=refresh_lightning, name="lightning-readiness", daemon=True).start()

    app = FastAPI(title="AniDub-AI Studio", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"ok": True, "service": "anidub-web", "engines": list(ENGINES),
                "job": (manager.latest().status if manager.latest() else "idle")}

    @app.get("/api/state")
    def state() -> Dict[str, Any]:
        described = store.describe()
        return {"settings": described["values"], "schema": described["schema"],
                "job": status_payload(),
                "lightning": dict(lightning_state),
                "engines": list(ENGINES),
                "backend": backend,
                "studio_features": {"inline_streams": True, "run_history": True, "full_logs": True,
                                    "colab_notebook_url": COLAB_ROUTE if COLAB_NOTEBOOK.is_file() else None},
                "t4_credits_per_hour": t4_credit_rate(env_map)}

    @app.post("/api/settings")
    async def update_settings(request: Request) -> Dict[str, Any]:
        try:
            patch = await request.json()
        except Exception:  # noqa: BLE001
            raise HTTPException(400, "expected a JSON object") from None
        try:
            merged = store.save(patch or {})
        except SettingsError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"ok": True, "settings": merged}

    @app.post("/api/jobs")
    async def start_job(request: Request) -> Dict[str, Any]:
        try:
            payload = (await request.json() if await request.body() else {}) or {}
        except ValueError:
            raise HTTPException(400, "expected a JSON object") from None
        if not isinstance(payload, dict):
            raise HTTPException(400, "expected a JSON object")
        source = str(payload.get("source") or "").strip()
        if not source:
            raise HTTPException(400, "source is required (local path or video URL)")
        settings = payload.get("settings") or None
        requested_backend = payload.get("backend")
        if requested_backend in (None, ""):
            requested_backend = "auto"
        if requested_backend not in JOB_BACKENDS:
            raise HTTPException(400, "Choose Auto, Lightning AI, or Kaggle. Use the notebook for Google Colab.")
        try:
            job = await run_in_threadpool(manager.create, source, settings=settings, backend=requested_backend)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        except SettingsError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"ok": True, "job": job.as_dict()}

    @app.get("/api/jobs")
    def job_history(offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100)) -> Dict[str, Any]:
        recent = manager.recent(offset, limit + 1)
        return {"jobs": [{key: entry[key] for key in HISTORY_FIELDS}
                         for entry in (job.as_dict() for job in recent[:limit])],
                "next_offset": offset + limit if len(recent) > limit else None}

    @app.get("/api/jobs/latest")
    def latest_job() -> Dict[str, Any]:
        return status_payload()

    @app.get("/api/jobs/{job_id}")
    def job_detail(job_id: str) -> Dict[str, Any]:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown job")
        return job.as_dict()

    @app.get("/api/jobs/{job_id}/logs", response_class=PlainTextResponse)
    def job_logs(job_id: str, full: bool = False) -> str:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown job")
        lines = job.log_lines()
        return "\n".join(lines if full else lines[-120:])

    @app.post("/api/jobs/cancel")
    def cancel_job(job_id: Optional[str] = None) -> Dict[str, Any]:
        return {"ok": manager.cancel(job_id)}

    @app.get("/api/jobs/{job_id}/file/{name}")
    def job_file(job_id: str, name: str) -> FileResponse:
        if manager.get(job_id) is None:
            raise HTTPException(404, "unknown job")
        candidate = job_output_path(manager.work_root, job_id, name)
        return FileResponse(candidate, media_type=file_type(name), filename=name,
                            content_disposition_type="inline" if name.startswith("original.") else "attachment",
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.head("/api/jobs/{job_id}/stream/{name}", include_in_schema=False)
    @app.get("/api/jobs/{job_id}/stream/{name}", response_class=FileResponse)
    def job_take_stream(job_id: str, name: str) -> FileResponse:
        job = manager.get(job_id)
        if job is None or job.status != "done":
            raise HTTPException(404, "no playable output")
        return inline_output(manager.work_root, job_id, name)

    @app.head("/api/jobs/{job_id}/stream", include_in_schema=False)
    @app.get("/api/jobs/{job_id}/stream", response_class=FileResponse)
    def job_stream(job_id: str) -> FileResponse:
        job = manager.get(job_id)
        if job is not None and job.status == "done":
            prefix = job.file_url("")
            for take in (*job.takes, *job.outputs):
                url = take.get("video") or ""
                if url.startswith(prefix):
                    return inline_output(manager.work_root, job_id, url[len(prefix):])
        raise HTTPException(404, "no playable output")

    @app.get(COLAB_ROUTE, response_class=FileResponse)
    def colab_notebook() -> FileResponse:
        if not COLAB_NOTEBOOK.is_file():
            raise HTTPException(404, "Colab notebook is unavailable")
        return FileResponse(COLAB_NOTEBOOK, media_type="application/x-ipynb+json", filename=COLAB_NOTEBOOK.name,
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/api/media/preview")
    def media_preview(youtube_id: str) -> Dict[str, Any]:
        if not YOUTUBE_ID.fullmatch(youtube_id):
            raise HTTPException(400, "Use one valid YouTube video ID.")
        if not preview_slots.acquire(blocking=False):
            raise HTTPException(503, "Video previews are busy. Try again shortly.")
        try:
            return {"duration_seconds": youtube_duration(youtube_id)}
        finally:
            preview_slots.release()

    @app.get("/api/media/thumbnail/{upload_id}")
    def media_thumbnail(upload_id: str):
        if not re.fullmatch(r"[a-f0-9]{32}", upload_id):
            raise HTTPException(404, "no thumbnail")
        path = upload_dir / upload_id / "preview.jpg"
        if not path.is_file():
            raise HTTPException(404, "no thumbnail")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/chat")
    async def chat(request: Request) -> Dict[str, Any]:
        payload = await request.json()
        message = str((payload or {}).get("message") or "").strip()
        if not message:
            raise HTTPException(400, "message is required")
        def reply():
            with chat_lock:
                return assistant.ask(message)

        try:
            return await run_in_threadpool(reply)
        except ChatError as exc:
            raise HTTPException(502, str(exc)) from None

    @app.post("/api/upload")
    async def upload(request: Request) -> Dict[str, Any]:
        raw = re.sub(r'[^\x00-\x7F]+', ' ', str(request.headers.get("x-filename") or "video.mp4"))
        name = ascii_safe(raw.replace("\\", "/").rsplit("/", 1)[-1]).strip()
        if name in ("", ".", ".."):
            name = "video.mp4"
        stem, suffix = os.path.splitext(name)
        name = stem[:72] + suffix[:8]
        upload_id = uuid4().hex
        folder = upload_dir / upload_id
        target = folder / "source" / name
        target.parent.mkdir(parents=True)
        count = 0
        try:
            with target.open("xb") as handle:
                async for chunk in request.stream():
                    count += len(chunk)
                    if count > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "Video exceeds the 8 GB upload limit.")
                    if chunk:
                        await run_in_threadpool(handle.write, chunk)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        info = await run_in_threadpool(local_video, target)
        if info.get("has_video") and await run_in_threadpool(
                thumbnail, target, folder / "preview.jpg", info.get("duration_seconds")):
            info["thumbnail_url"] = "/api/media/thumbnail/" + upload_id
        return {"ok": True, "path": str(target), "bytes": count, **info}

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.exception_handler(Exception)
    async def unhandled(_request: Request, exc: Exception):
        return JSONResponse({"ok": False, "error": ascii_safe(exc)[:300]}, status_code=500)

    return app


def disk_free_gb(path: Path = DATA_DIR) -> float:
    usage = shutil.disk_usage(str(path))
    return round(usage.free / (1024 ** 3), 1)


app = create_app()
