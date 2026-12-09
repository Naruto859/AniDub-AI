"""Studio API contracts and provider handoffs without a live GPU."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from anidub import jobs, kaggle_runner, lightning_runner, media
from anidub.config import KaggleKey
from anidub.settings_store import SettingsStore, default_settings
from anidub.web import app as web
from studio_exports import write_speakers, write_subtitles


def studio_client(tmp_path, monkeypatch, render=None):
    monkeypatch.setattr(jobs, "lightning_ready", lambda *a, **k: {"ok": False, "detail": "fixture"})
    store = SettingsStore(tmp_path / "settings.json")
    manager = jobs.JobManager(store, tmp_path / "jobs", runner=render,
                              upload_root=tmp_path / "uploads")
    return TestClient(web.create_app(store=store, manager=manager, env={})), manager


def test_upload_metadata_and_intact_original_range(tmp_path, monkeypatch):
    source_bytes = b"mock media bytes"
    info = {"has_video": True, "has_audio": True, "duration_seconds": 83.5,
            "video_codec": "h264", "audio_codec": "aac"}
    monkeypatch.setattr(web, "local_video", lambda _path: info)
    monkeypatch.setattr(jobs, "local_video", lambda _path: info)

    def write_thumb(_source, target, _duration):
        target.write_bytes(b"jpeg")
        return True

    monkeypatch.setattr(web, "thumbnail", write_thumb)
    monkeypatch.setattr(web, "youtube_duration", lambda _key: 83.5)

    def render(job, root):
        _, final = manager._prepare(job, root)
        render_file = final / "chatterbox.mp4"
        render_file.write_bytes(b"dub output")
        return {"outputs": [{"engine": "chatterbox", "video": job.file_url(render_file.name)}]}

    client, manager = studio_client(tmp_path, monkeypatch, render)
    headers = {"x-filename": "../test.mp4"}
    first = client.post("/api/upload", content=source_bytes, headers=headers).json()
    second = client.post("/api/upload", content=b"replacement", headers=headers).json()
    assert first["ok"] and first["bytes"] == len(source_bytes)
    assert first["duration_seconds"] == 83.5 and first["path"] != second["path"]
    assert Path(first["path"]).is_relative_to(tmp_path / "uploads")
    assert client.get(first["thumbnail_url"]).headers["content-type"] == "image/jpeg"
    assert client.get("/api/media/preview", params={"youtube_id": "not a video"}).status_code == 400
    assert client.get("/api/media/preview", params={"youtube_id": "dQw4w9WgXcQ"}).json() == {
        "duration_seconds": 83.5}

    sent = client.post("/api/jobs", json={"source": first["path"], "backend": "dry",
                                         "settings": {"source_lang": "ja", "max_segments": 4}})
    assert sent.status_code == 200
    manager._thread.join(timeout=3)
    latest = client.get("/api/jobs/latest").json()
    assert latest["status"] == "done"
    assert latest["duration_seconds"] == 83.5 and latest["settings"]["max_segments"] == 4
    original = client.get(latest["original_video"], headers={"Range": "bytes=0-3"})
    assert original.status_code == 206 and original.content == source_bytes[:4]
    assert original.headers["content-disposition"].startswith("inline")
    assert client.get(latest["outputs"][0]["video"]).content == b"dub output"


def completed_studio_job(manager):
    job = jobs.Job("studio-test", "clip.mp4", default_settings())
    job.status = "done"
    job.takes = [{"engine": "chatterbox", "video": job.file_url("chatterbox.mp4"),
                  "audio": job.file_url("chatterbox.wav")},
                 {"engine": "voxcpm2", "video": job.file_url("voxcpm2.mp4")}]
    manager.jobs[job.id] = job
    manager.order.append(job.id)
    final = manager.work_root / job.id / "final"
    final.mkdir(parents=True)
    (final / "chatterbox.mp4").write_bytes(bytes(range(256)) * 8)
    (final / "voxcpm2.mp4").write_bytes(b"alternate take")
    (final / "chatterbox.wav").write_bytes(b"audio track")
    (final / "english.srt").write_bytes(b"subtitles")
    return job, final


def test_studio_stream_supports_full_and_partial_get_and_head(tmp_path, monkeypatch):
    client, manager = studio_client(tmp_path, monkeypatch)
    job, final = completed_studio_job(manager)
    route = "/api/jobs/" + job.id + "/stream"
    media_bytes = (final / "chatterbox.mp4").read_bytes()
    whole = client.get(route)
    assert whole.status_code == 200 and whole.content == media_bytes
    assert whole.headers["content-type"] == "video/mp4"
    assert whole.headers["accept-ranges"] == "bytes"
    assert whole.headers["content-disposition"].startswith("inline")
    assert whole.headers["content-length"] == "2048"
    for method in (client.get, client.head):
        partial = method(route, headers={"Range": "bytes=0-1023"})
        assert partial.status_code == 206
        assert partial.headers["content-type"] == "video/mp4"
        assert partial.headers["accept-ranges"] == "bytes"
        assert partial.headers["content-range"] == "bytes 0-1023/2048"
        assert partial.headers["content-length"] == "1024"
        assert partial.content == (media_bytes[:1024] if method == client.get else b"")
    suffix = client.get(route + "/voxcpm2.mp4", headers={"Range": "bytes=-4"})
    assert suffix.status_code == 206 and suffix.content == b"take"
    outside = client.get(route, headers={"Range": "bytes=4096-"})
    assert outside.status_code == 416 and outside.headers["content-range"] == "bytes */2048"
    assert client.get(route + "/chatterbox.wav").headers["content-type"] == "audio/wav"
    download = client.get(job.takes[0]["video"])
    assert download.headers["content-disposition"].startswith("attachment")
    assert download.content == media_bytes


def test_studio_stream_restricts_paths_to_real_files_in_final(tmp_path, monkeypatch):
    client, manager = studio_client(tmp_path, monkeypatch)
    job, final = completed_studio_job(manager)
    prefix = "/api/jobs/" + job.id
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"not an output")
    (final / "link.mp4").symlink_to(outside)
    for route in ("stream", "file"):
        for name in ("%2e%2e%2foutside.mp4", "..%5coutside.mp4", "link.mp4", "missing.mp4"):
            assert client.get(f"{prefix}/{route}/{name}").status_code == 404
    assert client.get(prefix + "/stream/english.srt").status_code == 404
    assert client.get("/api/jobs/unknown/stream/chatterbox.mp4").status_code == 404
    job.status = "running"
    assert client.get(prefix + "/stream").status_code == 404
    assert client.head(prefix + "/stream/chatterbox.mp4").status_code == 404
    job.status = "done"
    final.rename(final.parent / "moved")
    final.symlink_to(final.parent / "moved", target_is_directory=True)
    assert client.get(prefix + "/stream/chatterbox.mp4").status_code == 404


@pytest.mark.parametrize(("selection", "ready", "resolved"), [
    ({}, False, "kaggle"), ({}, True, "lightning"), ({"backend": "auto"}, False, "kaggle"),
    ({"backend": "lightning"}, False, "lightning"), ({"backend": "kaggle"}, True, "kaggle"),
    ({"backend": "dry"}, True, "dry"),
])
def test_studio_backend_selection(tmp_path, monkeypatch, selection, ready, resolved):
    client, manager = studio_client(tmp_path, monkeypatch, render=lambda *_: {})
    monkeypatch.setattr(jobs, "lightning_ready", lambda *a, **k: {"ok": ready, "detail": "fixture"})
    response = client.post("/api/jobs", json={"source": "clip.mp4", **selection})
    assert response.status_code == 200
    assert response.json()["job"]["backend"] == resolved
    manager._thread.join(timeout=3)


def test_colab_companion_is_download_only(tmp_path, monkeypatch):
    client, manager = studio_client(tmp_path, monkeypatch)
    route = client.get("/api/state").json()["studio_features"]["colab_notebook_url"]
    assert route == "/api/colab/notebook"
    notebook = client.get(route)
    assert notebook.status_code == 200
    assert notebook.headers["content-disposition"] == 'attachment; filename="AniDub_AI_Colab.ipynb"'
    assert notebook.content == web.COLAB_NOTEBOOK.read_bytes()
    for invalid in ("colab", "other", {"name": "auto"}):
        assert client.post("/api/jobs", json={"source": "clip.mp4", "backend": invalid}).status_code == 400
        assert manager.latest() is None
    monkeypatch.setattr(web, "COLAB_NOTEBOOK", tmp_path / "absent.ipynb")
    assert client.get(route).status_code == 404
    assert client.get("/api/state").json()["studio_features"]["colab_notebook_url"] is None


def test_studio_history_paginates_and_retains_per_run_logs(tmp_path, monkeypatch):
    client, manager = studio_client(tmp_path, monkeypatch)
    older, _ = completed_studio_job(manager)
    latest = jobs.Job("newer", "newer.mp4", default_settings())
    manager.jobs[latest.id] = latest
    manager.order.append(latest.id)
    for index in range(150):
        older.add_log(f"line {index}")
    first = client.get("/api/jobs?limit=1").json()
    assert [entry["id"] for entry in first["jobs"]] == [latest.id]
    second = client.get("/api/jobs", params={"offset": first["next_offset"], "limit": 1}).json()
    assert [entry["id"] for entry in second["jobs"]] == [older.id]
    assert second["next_offset"] is None and "logs" not in second["jobs"][0]
    assert second["jobs"][0]["takes"] == older.takes
    logs = f"/api/jobs/{older.id}/logs"
    assert len(client.get(logs).text.splitlines()) == 120
    full = client.get(logs + "?full=true").text.splitlines()
    assert len(full) == 150 and full[0].endswith("line 0") and full[-1].endswith("line 149")


def test_youtube_duration_reads_only_numeric_watch_metadata(monkeypatch):
    class WatchPage:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def iter_content(self, _):
            yield b'<meta name="title" content="A title"><meta itemprop="du'
            yield b'ration" content="PT1H2M3S">'

    calls = []

    def watch(url, **options):
        assert options["stream"] and not options["allow_redirects"]
        calls.append(url)
        return WatchPage()

    def no_fallback(*_args, **_kwargs):
        pytest.fail("The extractor is unnecessary when the watch page has a duration")

    monkeypatch.setattr(media.requests, "get", watch)
    monkeypatch.setattr(media.subprocess, "run", no_fallback)
    assert media.youtube_duration("not a single video") is None
    assert media.youtube_duration("AaBbCcDd123") == 3723
    assert calls == ["https://www.youtube.com/watch?v=AaBbCcDd123"]


def test_cancel_refuses_a_stale_job_id_and_keeps_legacy_contract(tmp_path, monkeypatch):
    def render(job, _root):
        job.cancel_requested.wait(4)
        job.check_cancelled()
        return {}

    client, manager = studio_client(tmp_path, monkeypatch, render)
    response = client.post("/api/jobs", json={"source": "test.mp4", "backend": "dry"})
    assert response.status_code == 200
    assert client.post("/api/jobs/cancel", params={"job_id": "stale"}).json() == {"ok": False}
    assert client.get("/api/jobs/latest").json()["cancel_requested"] is False
    assert client.post("/api/jobs/cancel").json() == {"ok": True}
    manager._thread.join(timeout=3)
    result = client.get("/api/jobs/latest").json()
    assert (result["status"], result["cancelled"], result["error"]) == ("failed", True, "cancelled")


def test_speaker_exports_and_compare_takes_keep_kaggle_output_shape(tmp_path):
    manager = jobs.JobManager(SettingsStore(tmp_path / "settings.json"), tmp_path / "jobs")
    job = jobs.Job("test", "clip.mp4", {**default_settings(), "tts_engine": "all"})
    job.backend = "kaggle"
    final = tmp_path / "final"
    final.mkdir()
    worker_final = tmp_path / "remote"
    worker_final.mkdir()
    sample = tmp_path / "reference.wav"
    sample.write_bytes(b"reference")
    asr = {"language": "ja", "refs": {"a": str(sample)}, "segments": [
        {"id": 0, "speaker": "a", "start": 3, "end": 4, "text": "\u65e5\u672c\u8a9e"},
        {"id": 1, "speaker": "b", "start": 1.2, "end": 1.7, "text": "\u65e5\u672c\u8a9e"},
        {"id": 2, "speaker": "a", "start": 4, "end": 5, "text": "\u65e5\u672c\u8a9e"},
    ]}
    write_speakers(worker_final, asr)
    write_subtitles(worker_final, asr, {"lines": [
        {"id": 0, "english": "Keep going."}, {"id": 1, "english": "Wait \u2014 here."}]})
    for name in ("chatterbox", "voxcpm2", "omnivoice"):
        (worker_final / (name + "_final_hi.mp4")).write_bytes(name.encode("ascii"))
    result = manager._collect(job, worker_final, final)
    assert result["outputs"] == [{"engine": "all", "video": job.file_url("all.mp4")}]
    assert [take["engine"] for take in job.takes] == ["chatterbox", "voxcpm2", "omnivoice"]
    assert [speaker["segment_count"] for speaker in job.speakers] == [2, 1]
    assert job.speakers[0]["sample_url"].endswith("speaker-001.wav")
    assert "sample_url" not in job.speakers[1]
    srt = (final / "english.srt").read_text(encoding="ascii")
    assert srt.startswith("1\n00:00:01,200 --> 00:00:01,700\nWait here.\n")
    assert (final / "all.mp4").read_bytes() == b"chatterbox"


def test_lightning_keeps_t4_open_until_artifacts_are_downloaded(tmp_path, monkeypatch):
    received = []
    monkeypatch.setattr(jobs, "local_video", lambda _path: {
        "has_audio": True, "has_video": True, "duration_seconds": 12,
        "video_codec": "h264", "audio_codec": "aac"})
    monkeypatch.setattr(lightning_runner, "load_keys", lambda *a: [{"api_key": "fixture"}])
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"local fixture")

    class Studio:
        status = "Stopped"

        def __init__(self):
            self.machine = None

        def start(self, machine):
            self.status = "Running"
            self.machine = machine
            received.append(("start", machine))

        def stop(self):
            received.append(("stop", self.machine))
            self.status = "Stopped"

        def run(self, _command, timeout):
            assert self.status == "Running" and timeout > 0
            return "ANIDUB_SETUP_OK ANIDUB_VERIFY_OK\n[anidub:stage4 00:00:00] start\nANIDUB_RUN_EXIT=0"

        def upload_folder(self, _local, _remote):
            assert self.machine == "cpu" and self.status == "Running"

        def upload_file(self, local, remote):
            assert self.machine == "cpu" and self.status == "Running"
            if remote.endswith("job_config.json"):
                config = json.loads(Path(local).read_text())
                assert config["source_lang"] == "ja" and config["max_segments"] == 4
                assert config["duck_db"] == -24 and config["studio_exports"] is True
                received.append(("upload", "config"))

        def download_file(self, remote, local):
            assert self.machine == "t4" and self.status == "Running"
            if remote.endswith("final_hi.mp4"):
                Path(local).write_bytes(b"file from lightning")
                received.append(("download", "video"))
            else:
                raise FileNotFoundError()

    studio = Studio()

    def session_factory(secret, **kwargs):
        # kwargs now carries teamspace_id, so the fake studio factory has to
        # swallow keywords exactly like the real one does.
        return lightning_runner.LightningSession(secret, studio_factory=lambda *a, **k: studio,
                                                 machine_factory=lambda kind: kind, **kwargs)

    store = SettingsStore(tmp_path / "settings.json")
    manager = jobs.JobManager(store, tmp_path / "jobs", session_factory=session_factory,
                              env_path=tmp_path / ".env", upload_root=tmp_path)
    job = manager.create(str(source), {"source_lang": "ja", "max_segments": 4, "bgm_duck_db": -24})
    manager._thread.join(timeout=6)
    assert job.status == "done", job.error
    assert received == [("start", "cpu"), ("upload", "config"), ("stop", "cpu"),
                        ("start", "t4"), ("download", "video"), ("stop", "t4")]
    assert any("stage4" in row for row in job.logs)
    assert not (manager.work_root / job.id / "worker_config.json").exists()


def test_kaggle_cancel_targets_known_version_and_session(monkeypatch):
    called = []

    def rpc(method, payload, _key):
        called.append((method, payload))
        return {"status": "CANCEL_REQUESTED", "kernelSessionId": 123}

    monkeypatch.setattr(kaggle_runner, "_kernel_rpc", rpc)
    key = KaggleKey("dev", "fixture", "test")
    run = kaggle_runner.KernelRun.from_receipt({
        "owner": "owner", "kernel": "worker",
        "kernel_push": "Kernel version 7 successfully pushed."})
    status = kaggle_runner.web_run_status(run, key)
    assert status == {"state": "cancelrequested", "session_id": 123}
    kaggle_runner.cancel_run(run, key, status["session_id"])
    assert called == [("GetKernelSessionStatus", {"userName": "owner", "kernelSlug": "worker",
                                                  "versionLabel": "v7"}),
                      ("CancelKernelSession", {"kernelSessionId": 123})]
    with pytest.raises(kaggle_runner.KaggleError):
        kaggle_runner.cancel_run(kaggle_runner.KernelRun("owner", "worker"), key, 123)
    assert len(called) == 2
