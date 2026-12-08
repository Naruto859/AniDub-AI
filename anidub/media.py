"""Bounded video inspection and local artifacts for the web studio."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests


YOUTUBE_ID = re.compile(r"[A-Za-z0-9_-]{11}\Z")
WATCH_DURATION = re.compile(
    rb"""<meta\b[^>]*\bitemprop=["']duration["'][^>]*>""", re.IGNORECASE)
DURATION_CONTENT = re.compile(rb"""(?:\s)content=["']P(?:T(?=\d)(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)["']""")
VIDEO_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
               ".webm": "video/webm", ".mkv": "video/x-matroska", ".avi": "video/x-msvideo",
               ".mpeg": "video/mpeg", ".mpg": "video/mpeg", ".ogv": "video/ogg"}
VIDEO_DEMUXERS = "mov,mp4,m4v,matroska,webm,avi,mpeg,mpegts,ogg"


def youtube_id(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https"):
        return ""
    path = parts.path.split("/")
    if parts.netloc.lower() == "youtu.be":
        key = path[1] if len(path) > 1 else ""
    elif parts.netloc.lower() in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        if parts.path == "/watch":
            key = parse_qs(parts.query).get("v", [""])[0]
        else:
            key = path[2] if len(path) > 2 and path[1] in ("shorts", "live", "embed") else ""
    else:
        return ""
    return key if YOUTUBE_ID.fullmatch(key) else ""


def _youtube_command(key: str) -> list[str]:
    if not YOUTUBE_ID.fullmatch(key):
        raise ValueError("expected one YouTube video ID")
    return ["yt-dlp", "--ignore-config", "--quiet", "--no-warnings", "--no-playlist", "--js-runtimes", "node"]


def duration_value(raw) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return round(value, 3) if math.isfinite(value) and value > 0 else None


def youtube_duration(key: str) -> float | None:
    try:
        return _youtube_duration(key)
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


@lru_cache(maxsize=128)
def _youtube_duration(key: str) -> float:
    command = _youtube_command(key)
    url = "https://www.youtube.com/watch?v=" + key
    try:
        with requests.get(url, stream=True, allow_redirects=False, timeout=(3, 3)) as response:
            if response.status_code == 200:
                page = bytearray()
                deadline = time.monotonic() + 4
                for chunk in response.iter_content(16 * 1024):
                    offset = max(0, len(page) - 512)
                    page.extend(chunk)
                    marker = WATCH_DURATION.search(page, offset)
                    if marker:
                        duration = DURATION_CONTENT.search(marker[0])
                        if duration:
                            h, m, s = (int(part or b"0") for part in duration.groups())
                            value = duration_value(h * 3600 + m * 60 + s)
                            if value is not None:
                                return value
                        break
                    if len(page) >= 2 * 1024 * 1024 or time.monotonic() >= deadline:
                        break
    except requests.RequestException:
        pass
    # Capture the one numeric field. Titles, extractor errors and transcripts are discarded.
    command += [
        "--simulate", "--socket-timeout", "4", "--retries", "0", "--print", "%(duration)s",
        url,
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            timeout=7, check=True)
    value = duration_value(result.stdout.strip())
    if value is None:
        raise ValueError("video duration unavailable")
    return value


def download_youtube(key: str, target: Path) -> Path:
    command = _youtube_command(key) + [
        "--socket-timeout", "20", "--retries", "1", "--max-filesize", "8G",
        "--no-progress", "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]",
        "--merge-output-format", "mp4", "--postprocessor-args", "ffmpeg:-loglevel error", "-o", str(target),
        "https://www.youtube.com/watch?v=" + key,
    ]
    try:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=1200, check=True)
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError("YouTube could not deliver this video. Try a direct link or upload a file.") from None
    if not target.is_file() or not target.stat().st_size:
        raise RuntimeError("YouTube did not provide a usable MP4. Try a direct link or upload a file.")
    return target


def local_video(path: Path) -> dict:
    """Read stream types and duration without logging metadata from the file."""
    command = ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", VIDEO_DEMUXERS, "-of", "json",
               "-show_entries", "stream=codec_type,codec_name:format=duration", str(path)]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=8, check=True)
        data = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    streams = {stream.get("codec_type"): stream.get("codec_name") for stream in data.get("streams", [])}
    return {"duration_seconds": duration_value(data.get("format", {}).get("duration")),
            "has_video": "video" in streams, "has_audio": "audio" in streams,
            "video_codec": re.sub(r'[^\x00-\x7F]+', ' ', str(streams.get("video") or "")),
            "audio_codec": re.sub(r'[^\x00-\x7F]+', ' ', str(streams.get("audio") or ""))}


def thumbnail(path: Path, target: Path, duration: float | None) -> bool:
    command = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-protocol_whitelist", "file",
               "-format_whitelist", VIDEO_DEMUXERS,
               "-ss", str(min(1, (duration or 0) * .1)), "-i", str(path),
               "-map", "0:v:0", "-vf", "scale=320:-2", "-frames:v", "1", str(target)]
    try:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=8, check=True)
        return target.is_file() and target.stat().st_size > 0
    except (OSError, subprocess.SubprocessError):
        target.unlink(missing_ok=True)
        return False


def put_file(source: Path, target: Path) -> None:
    """Keep a private job artifact, with a copy fallback across filesystems."""
    if source.resolve() == target.resolve():
        return
    try:
        target.hardlink_to(source)
    except OSError:
        shutil.copyfile(source, target)


def original_preview(source: Path, final: Path, info: dict) -> Path:
    """Make common legacy containers playable while keeping the video stream intact."""
    suffix = source.suffix.lower()
    if info.get("video_codec") in ("h264", "hevc", "av1", "vp9") and (
            suffix not in (".mp4", ".m4v", ".webm") or
            (suffix in (".mp4", ".m4v") and info.get("audio_codec") != "aac")):
        target = final / "original.mp4"
        command = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-protocol_whitelist", "file",
                   "-format_whitelist", VIDEO_DEMUXERS, "-i", str(source), "-map", "0:v:0",
                   "-map", "0:a:0", "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart", str(target)]
        try:
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=90, check=True)
            if target.is_file() and target.stat().st_size:
                return target
        except (OSError, subprocess.SubprocessError):
            pass
        target.unlink(missing_ok=True)
    target = final / ("original" + suffix)
    put_file(source, target)
    return target


def file_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".wav":
        return "audio/wav"
    if suffix == ".srt":
        return "application/x-subrip"
    return VIDEO_TYPES.get(suffix) or "audio/wav"
