"""AniDub-AI web dashboard: FastAPI app served on the VPS Tailscale interface.

Routes are intentionally small and flat so the single-page frontend can poll one
``/api/state`` endpoint instead of juggling six. Everything that touches settings goes
through :class:`anidub.settings_store.SettingsStore`; everything that touches a GPU goes
through :class:`anidub.jobs.JobManager`.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from ..chat_assistant import ChatAssistant, ChatError
from ..jobs import JobManager
from .. import jobs as jobmod
from ..settings_store import ENGINES, SettingsError, SettingsStore
from ..utils import ascii_safe

# app.py lives at <repo>/anidub/web/app.py, so the repo root is three levels up.
REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DATA_DIR = Path(os.environ.get("ANIDUB_DATA", str(REPO_ROOT / "work")))
SETTINGS_PATH = Path(os.environ.get("ANIDUB_SETTINGS", str(REPO_ROOT / "config" / "settings.json")))
UPLOAD_DIR = DATA_DIR / "uploads"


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
    store = store or SettingsStore(SETTINGS_PATH)
    manager = manager or JobManager(store, DATA_DIR / "jobs")
    manager.work_root.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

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
                "backend": env_map.get("ANIDUB_BACKEND") or "auto"}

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
        payload = await request.json() if await request.body() else {}
        source = str((payload or {}).get("source") or "").strip()
        if not source:
            raise HTTPException(400, "source is required (local path or video URL)")
        settings = (payload or {}).get("settings") or None
        backend = str((payload or {}).get("backend") or env_map.get("ANIDUB_BACKEND") or "auto")
        try:
            job = manager.create(source, settings=settings, backend=backend)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        except SettingsError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"ok": True, "job": job.as_dict()}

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
    def job_logs(job_id: str) -> str:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown job")
        return "\n".join(job.as_dict()["logs"])

    @app.post("/api/jobs/cancel")
    def cancel_job() -> Dict[str, Any]:
        return {"ok": manager.cancel()}

    @app.get("/api/jobs/{job_id}/file/{name}")
    def job_file(job_id: str, name: str):
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown job")
        safe = Path(name).name
        candidate = manager.work_root / job_id / "final" / safe
        if not candidate.is_file():
            raise HTTPException(404, "file not ready")
        media = "video/mp4" if safe.endswith(".mp4") else "audio/wav"
        return FileResponse(str(candidate), media_type=media, filename=safe)

    @app.post("/api/chat")
    async def chat(request: Request) -> Dict[str, Any]:
        payload = await request.json()
        message = str((payload or {}).get("message") or "").strip()
        if not message:
            raise HTTPException(400, "message is required")
        try:
            return assistant.ask(message)
        except ChatError as exc:
            raise HTTPException(502, str(exc)) from None

    @app.post("/api/upload")
    async def upload(request: Request) -> Dict[str, Any]:
        body = await request.body()
        name = ascii_safe(request.headers.get("x-filename") or "video.mp4")[:80]
        target = UPLOAD_DIR / name
        target.write_bytes(body)
        return {"ok": True, "path": str(target), "bytes": len(body)}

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
