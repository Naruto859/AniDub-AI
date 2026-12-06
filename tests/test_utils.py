"""Utility helpers: URL handling, job ids, hashing, ascii safety, probing."""

import shutil
from pathlib import Path

import pytest

from anidub import utils


def test_is_url_accepts_http_and_https_only():
    assert utils.is_url("https://a.b/c.mp4")
    assert utils.is_url("HTTP://A.B/C.MP4")
    assert not utils.is_url("ftp://a/b")
    assert not utils.is_url("/root/movie.mp4")
    assert not utils.is_url("")


def test_sanitize_name_strips_unicode_and_paths():
    assert utils.sanitize_name("Episode 01 - Japan title [1080p].mkv") == "Episode-01-Japan-title-1080p"
    assert utils.sanitize_name("") == "clip"
    assert utils.sanitize_name("a" * 200).__len__() == 60


def test_new_job_id_is_filesystem_safe_and_sorted_by_prefix():
    job = utils.new_job_id("My Anime Episode!.mp4", now=1767225600.0)
    assert job.startswith("20260101-")
    assert job.endswith("My-Anime-Episode")
    assert " " not in job and "!" not in job


def test_ascii_safe_replaces_non_ascii():
    out = utils.ascii_safe("hello \u0939\u093f \x00\x01 world")
    assert out.isascii()
    assert "hello" in out and "world" in out


def test_human_bytes_units():
    assert utils.human_bytes(999) == "999.0 B"
    assert utils.human_bytes(1024) == "1.0 KB"
    assert utils.human_bytes(5 * 1024 ** 2) == "5.0 MB"


def test_sha256_file_matches_hashlib(tmp_path):
    import hashlib

    target = tmp_path / "x.bin"
    target.write_bytes(b"anidub")
    assert utils.sha256_file(target) == hashlib.sha256(b"anidub").hexdigest()


def test_write_and_read_json_roundtrip(tmp_path):
    path = tmp_path / "nested" / "state.json"
    utils.write_json(path, {"a": 1, "b": [1, 2]})
    assert utils.read_json(path)["b"] == [1, 2]
    assert utils.read_json(tmp_path / "missing.json", {"ok": True}) == {"ok": True}


def test_download_url_rejects_non_http(tmp_path):
    with pytest.raises(utils.NetworkError):
        utils.download_url("file:///etc/passwd", tmp_path / "x.bin")


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_ffprobe_meta_on_generated_wav(tmp_path):
    wav = tmp_path / "tone.wav"
    utils.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
               "sine=frequency=440:duration=1.5", "-ac", "2", "-ar", "44100", str(wav)])
    meta = utils.ffprobe_meta(wav)
    assert meta["has_audio"] is True
    assert meta["has_video"] is False
    assert 1.0 < meta["duration"] < 2.0


def test_ffprobe_missing_file_raises(tmp_path):
    with pytest.raises(utils.MediaError):
        utils.ffprobe_meta(tmp_path / "absent.mp4")
