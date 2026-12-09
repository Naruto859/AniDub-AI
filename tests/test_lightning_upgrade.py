"""Tests for the Lightning backend, idle auto-stop, 3-engine routing, AI chat and web API."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "kaggle_worker"))

from anidub import lightning_runner as lr  # noqa: E402
from anidub import jobs as jobmod  # noqa: E402
from anidub.chat_assistant import ChatAssistant  # noqa: E402
from anidub.settings_store import ENGINES, SettingsError, SettingsStore  # noqa: E402


# --------------------------------------------------------------------------- #
# Fake clock + fake studio
# --------------------------------------------------------------------------- #

class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeStudio:
    def __init__(self, start_status="Running", fail_run=False):
        self.status = start_status
        self.started_on = []
        self.stop_calls = 0
        self.commands = []
        self.fail_run = fail_run
        self.uploads = []

    def start(self, machine):
        self.started_on.append(str(machine))
        self.status = "Running"

    def stop(self):
        self.stop_calls += 1
        self.status = "Stopped"

    def run(self, command, timeout=None):
        self.commands.append(command)
        if self.fail_run:
            raise RuntimeError("remote boom")
        return "ANIDUB_SETUP_OK\nOK demucs\nANIDUB_VERIFY_OK\nANIDUB_RUN_EXIT=0"

    def upload_folder(self, local, remote):
        self.uploads.append((str(local), remote))

    def upload_file(self, local, remote):
        self.uploads.append((str(local), remote))

    def download_file(self, remote, local):
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        Path(local).write_bytes(b"x")


def make_session(studio, clock, idle_seconds=120, stopped=None):
    session = lr.LightningSession(
        "key", idle_seconds=idle_seconds, studio_factory=lambda *a, **k: studio,
        machine_factory=lambda kind: "MACHINE_" + kind.upper(), clock=clock,
        heartbeat=lambda m: (stopped.append(m) if stopped is not None else None))
    return session


# --------------------------------------------------------------------------- #
# Idle watchdog
# --------------------------------------------------------------------------- #

def test_watchdog_fires_after_idle_window():
    clock = FakeClock()
    calls = []
    dog = lr.IdleWatchdog(lambda reason: calls.append(reason), idle_seconds=120, clock=clock)
    assert dog.seconds_left() == 120
    clock.advance(119)
    assert dog.check() is False
    clock.advance(1)
    assert dog.check() is True
    assert calls == ["idle for 120s"]
    assert dog.seconds_left() == 0


def test_watchdog_touch_resets_the_window():
    clock = FakeClock()
    calls = []
    dog = lr.IdleWatchdog(lambda reason: calls.append(reason), idle_seconds=120, clock=clock)
    clock.advance(100)
    dog.touch()
    clock.advance(100)
    assert dog.check() is False
    clock.advance(20)
    assert dog.check() is True
    assert len(calls) == 1


def test_watchdog_fires_only_once():
    clock = FakeClock()
    calls = []
    dog = lr.IdleWatchdog(lambda reason: calls.append(reason), idle_seconds=5, clock=clock)
    clock.advance(10)
    assert dog.check() is True
    assert dog.check() is False
    assert len(calls) == 1


def test_session_stop_is_idempotent_and_stops_studio():
    clock = FakeClock()
    studio = FakeStudio()
    session = make_session(studio, clock)
    session.start("cpu")
    session.stop()
    session.stop()
    assert studio.stop_calls == 1
    assert studio.started_on == ["MACHINE_CPU"]


def test_session_stops_studio_when_watchdog_expires():
    clock = FakeClock()
    studio = FakeStudio()
    session = make_session(studio, clock, idle_seconds=120)
    session.start("t4")
    assert studio.stop_calls == 0
    clock.advance(121)
    assert session.watchdog.check() is True
    assert studio.stop_calls == 1
    assert session.stop_reason == "idle for 120s"


def test_setup_always_stops_even_when_run_fails():
    clock = FakeClock()
    studio = FakeStudio(fail_run=True)
    session = make_session(studio, clock)
    with pytest.raises(RuntimeError):
        lr.lightning_setup(session)
    assert studio.stop_calls == 1


def test_setup_uses_cpu_machine_only():
    clock = FakeClock()
    studio = FakeStudio()
    session = make_session(studio, clock)
    result = lr.lightning_setup(session)
    assert result["ok"] is True
    assert studio.started_on == ["MACHINE_CPU"]
    assert studio.stop_calls == 1
    assert any(step["step"] == "verify_imports" and step["ok"] for step in result["steps"])


def test_run_remote_job_uses_t4_and_stops():
    clock = FakeClock()
    studio = FakeStudio()
    session = make_session(studio, clock)
    result = lr.run_remote_job(session, "job1", "all")
    assert result["ok"] is True
    assert studio.started_on == ["MACHINE_T4"]
    assert studio.stop_calls == 1
    assert "--tts all" in studio.commands[-1]


def test_watchdog_thread_fires_in_real_time():
    """The threaded path (the one used in production) stops on its own, no fake clock."""
    studio = FakeStudio()
    session = lr.LightningSession("key", idle_seconds=2, studio_factory=lambda *a, **k: studio,
                                  machine_factory=lambda kind: "MACHINE_" + kind.upper(),
                                  heartbeat=lambda m: None)
    session.start("t4")
    assert studio.stop_calls == 0
    deadline = time.time() + 12
    while time.time() < deadline and studio.stop_calls == 0:
        time.sleep(0.2)
    session.stop()
    assert studio.stop_calls == 1, "watchdog never stopped the studio"
    assert session.stop_reason.startswith("idle for")


def test_heartbeat_keeps_a_long_job_alive():
    """A job that keeps touching the session must survive well past the idle window."""
    studio = FakeStudio()
    session = lr.LightningSession("key", idle_seconds=2, studio_factory=lambda *a, **k: studio,
                                  machine_factory=lambda kind: "MACHINE_" + kind.upper(),
                                  heartbeat=lambda m: None)
    session.start("t4")
    for _ in range(8):
        session.touch()
        time.sleep(0.4)
    assert studio.stop_calls == 0
    session.stop()
    assert studio.stop_calls == 1


def test_setup_command_installs_every_engine():
    command = lr.setup_command()
    for package in ("chatterbox-tts", "voxcpm", "faster-whisper", "demucs"):
        assert package in command
    # omnivoice is NOT installable beside the other two: it needs transformers 5.3+
    # (HiggsAudioV2TokenizerModel) while chatterbox/voxcpm import
    # huggingface_hub.is_offline_mode, which transformers 5 removed. Measured on the
    # studio, so the setup deliberately leaves it out instead of shipping a command
    # that always fails.
    assert "omnivoice" not in command
    assert "transformers==4.46.3" in command


def test_load_keys_reads_env_and_csv(tmp_path):
    env = tmp_path / ".env"
    env.write_text('LIGHTNING_API_KEY=abc123\n')
    csv = tmp_path / "keys.csv"
    csv.write_text("name,api_key\nfriend,xyz789\n")
    keys = lr.load_keys(env, csv)
    assert keys[0] == {"name": "primary", "api_key": "abc123"}
    assert keys[1]["api_key"] == "xyz789"


def test_load_keys_raises_without_any_key(tmp_path):
    with pytest.raises(lr.LightningAccountError):
        lr.load_keys(tmp_path / ".env", tmp_path / "none.csv")


# --------------------------------------------------------------------------- #
# Settings store
# --------------------------------------------------------------------------- #

def test_settings_roundtrip_and_validation(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    merged = store.save({"tts_engine": "voxcpm2", "exaggeration": 0.8,
                         "auto_stop_minutes": 5})
    assert merged["tts_engine"] == "voxcpm2"
    assert store.load()["auto_stop_minutes"] == 5
    with pytest.raises(SettingsError):
        store.save({"tts_engine": "nope"})
    with pytest.raises(SettingsError):
        store.save({"auto_stop_minutes": 999})


def test_settings_reject_unknown_key(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    with pytest.raises(SettingsError):
        store.save({"drop_tables": 1})


# --------------------------------------------------------------------------- #
# Chat assistant
# --------------------------------------------------------------------------- #

class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload


def test_chat_applies_tool_call_and_persists(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    calls = {"n": 0}

    def fake_post(url, json=None, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse({"choices": [{"message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {
                    "name": "update_settings",
                    "arguments": '{"exaggeration": 0.9, "tts_engine": "omnivoice"}'}}]}}]})
        return FakeResponse({"choices": [{"message": {
            "role": "assistant", "content": "Emotion badha diya aur OmniVoice select kiya."}}]})

    assistant = ChatAssistant(store, "http://x/v1", "", "particle", post=fake_post)
    result = assistant.ask("voice robotic hai, emotion badhao")
    assert result["changed"] == {"exaggeration": 0.9, "tts_engine": "omnivoice"}
    assert store.load()["tts_engine"] == "omnivoice"
    assert "OmniVoice" in result["reply"]


def test_chat_falls_back_when_endpoint_is_down(tmp_path):
    store = SettingsStore(tmp_path / "s.json")

    def boom(*args, **kwargs):
        raise RuntimeError("connection refused")

    assistant = ChatAssistant(store, "http://x/v1", "", "particle", post=boom)
    result = assistant.ask("voice robotic lag rahi hai")
    assert result["source"] == "fallback"
    assert result["changed"]["exaggeration"] == 0.85
    assert store.load()["exaggeration"] == 0.85


def test_chat_start_rerun_requires_callback(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    assistant = ChatAssistant(store, "http://x/v1", "", "particle",
                              post=lambda *a, **k: FakeResponse({"choices": []}))
    result = assistant._run_tool("start_rerun", {})
    assert result["ok"] is False


# --------------------------------------------------------------------------- #
# Job manager (dry backend: full lifecycle without a GPU)
# --------------------------------------------------------------------------- #

def test_job_manager_dry_run_completes(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    store.save({"tts_engine": "all"})
    manager = jobmod.JobManager(store, tmp_path / "jobs")
    job = manager.create("input.mp4", backend="dry")
    for _ in range(200):
        if job.status in ("done", "failed"):
            break
        time.sleep(0.02)
    assert job.status == "done", job.error
    assert len(job.outputs) == 3
    assert {item["engine"] for item in job.outputs} == {"chatterbox", "voxcpm2", "omnivoice"}
    assert manager.busy() is False


def test_job_manager_rejects_second_concurrent_job(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    manager = jobmod.JobManager(store, tmp_path / "jobs")
    manager.create("a.mp4", backend="dry")
    with pytest.raises(RuntimeError):
        manager.create("b.mp4", backend="dry")


def test_job_manager_surfaces_runner_failure(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    manager = jobmod.JobManager(store, tmp_path / "jobs",
                                runner=lambda job, job_dir: (_ for _ in ()).throw(
                                    RuntimeError("gpu exploded")))
    job = manager.create("a.mp4")
    for _ in range(200):
        if job.status in ("done", "failed"):
            break
        time.sleep(0.02)
    assert job.status == "failed"
    assert "gpu exploded" in job.error


# --------------------------------------------------------------------------- #
# Web API
# --------------------------------------------------------------------------- #

@pytest.fixture()
def client(tmp_path):
    from fastapi.testclient import TestClient
    from anidub.web.app import create_app

    store = SettingsStore(tmp_path / "settings.json")
    manager = jobmod.JobManager(store, tmp_path / "jobs")
    app = create_app(store=store, manager=manager, env={})
    return TestClient(app), store, manager


def test_health_and_state(client):
    http, store, _manager = client
    assert http.get("/api/health").json()["ok"] is True
    state = http.get("/api/state").json()
    assert state["settings"]["tts_engine"] in ENGINES
    assert "auto_stop_minutes" in state["schema"]
    assert state["engines"] == list(ENGINES)


def test_settings_endpoint_rejects_bad_value(client):
    http, store, _manager = client
    assert http.post("/api/settings", json={"auto_stop_minutes": 500}).status_code == 400
    ok = http.post("/api/settings", json={"bgm_duck_db": -24})
    assert ok.status_code == 200
    assert store.load()["bgm_duck_db"] == -24


def test_job_start_requires_source(client):
    http, _store, _manager = client
    assert http.post("/api/jobs", json={}).status_code == 400


def test_job_lifecycle_over_http(client):
    http, _store, manager = client
    started = http.post("/api/jobs", json={"source": "clip.mp4", "backend": "dry"})
    assert started.status_code == 200
    job_id = started.json()["job"]["id"]
    latest = {}
    for _ in range(200):
        latest = http.get("/api/jobs/latest").json()
        if latest.get("status") in ("done", "failed"):
            break
        time.sleep(0.02)
    assert latest["status"] == "done"
    assert http.get("/api/jobs/%s/logs" % job_id).status_code == 200
    assert http.get("/api/state").json()["job"]["id"] == job_id


def test_index_served(client):
    http, _store, _manager = client
    body = http.get("/").text
    assert "AniDub AI" in body
    assert "Start Dubbing" in body
    assert "data-theme" in body


def test_upload_endpoint_writes_file(client, tmp_path):
    http, _store, _manager = client
    response = http.post("/api/upload", content=b"fakebytes",
                         headers={"x-filename": "clip.mp4"})
    assert response.status_code == 200
    assert response.json()["bytes"] == len(b"fakebytes")
